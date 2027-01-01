"""Freeze validation allocations and replay records before evaluating a held-out set.

The freeze step reads score pools, provenance and validation decisions only.
Scoring is an explicit, separate operation. Retries use the same locked inputs.
"""

import argparse
import fcntl
import itertools
import json
import subprocess
from pathlib import Path

import fit
import h5py
import numpy as np
import pandas as pd
import replay
from air_allocation import oracle
from droid_results import da
from prepare import TASKS, R, W, freeze, plan, sha
from threadpoolctl import threadpool_limits

V = Path("store/camera")
ROOT = Path("store/controls")
P = ROOT / "heldout/plan"
OUT = ROOT / "heldout/reports"
WORK = ROOT / "heldout/cache"
SPEC = P / "validation_orders.json"
SEAL = P / "final_freeze.json"
CAND = Path("store/derived/reserve_audit/candidate.csv")
DVER = ("raw", "clean", "random", "wrist_off")
BONUS = 0.005
EPS = 1e-10


def read(p):
    return json.loads(p.read_bytes())


def verify_files(files, required=()):
    assert files
    checked = set()
    for name, digest in files.items():
        p = Path(name)
        assert p.is_file() and sha(p) == digest, name
        checked.add(p.resolve())
    for p in required:
        assert p.resolve() in checked, p
    return len(checked)


def assignment(dataset, mu, ref):
    if dataset == "robo":
        return sorted(oracle(mu, set(ref))[0])
    return sorted(
        "".join(e)
        for e in da({tuple(e): v for e, v in mu.items()}, set(map(tuple, ref)))[0]
    )


def source_info(name):
    path = Path("reports") / (name + ".json")
    rec = read(path)
    video = Path("store/raw/robomimic") / (name + ".hdf5")
    met = read(R / "features" / (name + ".json"))
    assert (
        rec["bytes"] == video.stat().st_size and rec["sha256"] == met["source_sha256"]
    )
    assert met["features_sha256"] == sha(R / "features" / (name + ".npz"))
    assert met["split_sha256"] == sha(R / "plan" / (name + ".json"))
    assert met["weights"] == sha(W) and met["sealed"] == 20 and met["used"] == 180
    return path, rec, video, met


def validation_orders():
    """Read validation pools, metadata and provenance only. No held-out media or scores."""
    from score_pools import load_wrist

    paths = [
        W,
        CAND,
        V / "pools/wrist.jsonl",
        V / "reports/wrist/summary.json",
        V / "plan/wrist.json",
        R / "plan/droid_protocol.json",
        R / "plan/droid_batches.json",
        R / "plan/droid_features.json",
        R / "plan/droid_fits.json",
    ]
    for folder in ["scripts", "controls", "prep"]:
        paths.extend(sorted(Path(folder).glob("*.py")))
    paths.extend([ROOT / dataset / "paths.csv" for dataset in ("droid", "robo")])
    held = pd.read_csv(CAND).query("role=='sealed'")
    assert len(held) == 80 and held.id.is_unique
    paths.extend(Path("store/derived/media_checks") / (i + ".json") for i in held.id)
    # These are existing per-episode checksums, not the evaluated media.
    paths.extend(sorted((R / "raw/droid").glob("*.jsonl")))
    verify_files(read(V / "plan/wrist.json")["original_pools"])
    assert sha(W) == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    for t, name in enumerate(TASKS):
        manifest = R / "plan" / (name + ".json")
        assert read(manifest) == plan(t)
        paths.extend(
            [manifest, source_info(name)[0], R / "features" / (name + ".json")]
        )
        paths.append(R / "raw" / (name + ".jsonl"))
    assert (
        sha(V / "pools/wrist.jsonl") == read(V / "reports/wrist/summary.json")["sha256"]
    )
    droid, maps, _, _ = replay.inputs("droid", 41000)
    wrist = load_wrist()
    pools = {}
    cases = []

    def add_market(dataset, split, pool, changes):
        edges = sorted(e for e, v in pool if v == "raw")
        assert len(edges) == (23 if dataset == "droid" else 9)
        base = {e: pools[dataset, split, e, "raw"] for e in edges}
        mu0 = {e: float(np.mean(x)) for e, x in base.items()}
        initial = assignment(dataset, mu0, [])
        for source, ver in [("", "initial"), ("", "renewal"), *changes]:
            which = {e: ver if e[1] == source else "raw" for e in edges}
            mu = {e: float(np.mean(pool[e, v])) for e, v in which.items()}
            ref = [] if ver == "initial" else initial
            cases.append(
                dict(
                    dataset=dataset,
                    split=split,
                    source=source,
                    version=ver,
                    which=which,
                    validation=mu,
                    reference=ref,
                    orders=assignment(dataset, mu, ref),
                )
            )

    d = {(e, DVER[v]): [s for s, _ in values] for (e, v), values in droid.items()}
    for (e, v), values in wrist.items():
        if v == 0:
            np.testing.assert_allclose(
                d[e, "raw"], [s for s, _ in values], rtol=0, atol=EPS
            )
        else:
            assert v == 1
            d[e, "wrist_off"] = [s for s, _ in values]
    assert len(d) == 92
    pools.update({("droid", 41000, e, v): x for (e, v), x in d.items()})
    add_market(
        "droid", 41000, d, [(j, v) for j in sorted(maps[1].values()) for v in DVER[1:]]
    )
    # Prove that the retimed baseline and the original one give identical wrist decisions.
    raww = {
        e: float(np.mean([s for s, _ in x])) for (e, v), x in wrist.items() if v == 0
    }
    for c in cases:
        if c["version"] in ["initial", "renewal", "wrist_off"]:
            alt = {
                e: raww[e] if v == "raw" else c["validation"][e]
                for e, v in c["which"].items()
            }
            assert c["orders"] == assignment("droid", alt, c["reference"])
    for split in range(41000, 41010):
        pool, _, _, _ = replay.inputs("robo", split)
        a = {
            (e, "X1" if v else "raw"): [s for s, _ in values]
            for (e, v), values in pool.items()
        }
        assert len(a) == 12
        pools.update({("robo", split, e, v): x for (e, v), x in a.items()})
        add_market("robo", split, a, [("X", "X1")])
    assert (
        len(cases) == 68
        and len(pools) == 212
        and all(len(x) == 30 for x in pools.values())
    )
    cfg = dict(
        inputs={str(p): sha(p) for p in paths},
        maps=list(maps),
        cases=cases,
        method="Validation finite-pool DA at capacity two, default priorities and bonus 0.005. "
        "Hold fixed the initial validation orders when recomputing all renewal and update cases. "
        "Compare edge positivity, all within-buyer raw pair ranks, "
        "strict comparisons on jointly eligible pairs after bonus, and negative held-out mean "
        "among validation orders. One sealed set per task shared across splits. No tuning.",
        estimator="Single-source ridge penalty .001. Unfiltered target dual views. "
        "Per-episode MSE on stride 5. Mean of 30 matched gains, denominator epsilon 1e-8.",
        epsilon=EPS,
        kappa=BONUS,
        counts=dict(droid=2760, robo=3600),
    )
    return cfg, pools


def check_orders(cfg):
    """Cross-check new validation-only single-provider branches against point DA."""
    cases = {
        (r["dataset"], r["split"], r["source"], r["version"]): r for r in cfg["cases"]
    }
    for dataset in ("droid", "robo"):
        paths = pd.read_csv(ROOT / dataset / "paths.csv", keep_default_na=False)
        table = paths[paths.changed == 1]
        expected = set()
        for workload in ("frame", "wrist") if dataset == "droid" else ("robo",):
            if dataset == "droid":
                splits, seeds, providers = [41000], range(3, 10), "abcdefghijkl"
            else:
                splits, seeds, providers = range(41000, 41010), range(3), "X"
            selectors = ["batch", "overlap", "all", "reset"]
            if workload == "frame":
                selectors.append("booked")
            expected.update(
                itertools.product([workload], splits, seeds, providers, selectors)
            )
        if dataset == "robo":
            # Held-out scoring uses the original X intervention only.
            table = table[table["mask"] == "X"]
        keys = ["workload", "split", "seed", "mask", "selector"]
        assert len(table) == len(expected)
        assert set(table[keys].itertuples(index=False, name=None)) == expected
        for row in table.itertuples():
            ver = {"robo": "X1", "frame": "clean", "wrist": "wrist_off"}[row.workload]
            case = cases[dataset, row.split, row.mask, ver]
            assert row.reference.split() == case["reference"]
            assert row.goal.split() == case["orders"]
            if row.correct:
                assert sorted(row.answer.split()) == case["orders"]


def make_encoder():
    import torch
    import torchvision
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(W, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.cuda().eval()
    norm = ResNet18_Weights.IMAGENET1K_V1.transforms()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]

    @torch.inference_mode()
    def embed(images, kind):
        parts = []
        for first in range(0, len(images), 64):
            x = (
                torch.from_numpy(images[first : first + 64])
                .cuda()
                .permute(0, 3, 1, 2)
                .contiguous()
            )
            z = (x.float() / 255 - mean) / std if kind == "droid" else norm(x)
            parts.append(torch.nn.functional.normalize(model(z), dim=1).cpu().numpy())
        y = np.vstack(parts)
        assert y.shape == (len(images), 512) and np.allclose(
            np.linalg.norm(y, axis=1), 1, atol=1e-5
        )
        return y

    freeze(
        WORK / "encoder.json",
        dict(
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            gpu=torch.cuda.get_device_name(),
            weights=sha(W),
        ),
    )
    return embed


def droid_test(rows, embed):
    assert len(rows) == 20 and set(rows.role) == {"sealed"}
    for r in rows.itertuples():
        src = Path("store/raw/media") / r.id
        chk = read(Path("store/derived/media_checks") / (r.id + ".json"))
        assert all(
            sha(src / f) == chk[f + "_sha256"]
            for f in ("traj.h5", "wrist.mp4", "ext1.mp4")
        )
        grid = np.arange(0, r.n, 5)
        assert len(grid) == r.ngrid
        with h5py.File(src / "traj.h5", "r") as h:
            y = np.column_stack(
                [h["action/cartesian_velocity"][:], h["action/gripper_position"][:]]
            )
            assert y.shape == (r.n + 1, 7)
        images = []
        for view in ("ext1", "wrist"):
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-xerror",
                "-threads",
                "1",
                "-i",
                str(src / (view + ".mp4")),
                "-filter_threads",
                "1",
                "-vf",
                r"select=not(mod(n\,5)),scale=455:256:flags=area,crop=224:224:116:16",
                "-vsync",
                "0",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            img = np.frombuffer(
                subprocess.check_output(cmd, timeout=150), dtype=np.uint8
            ).reshape(-1, 224, 224, 3)
            assert len(img) == r.ngrid
            images.append(img)
        x = np.hstack(np.split(embed(np.concatenate(images), "droid"), 2))
        yield x.astype(float), y[grid].astype(float)


def robo_test(name, ids, embed):
    assert len(set(ids)) == len(ids) == 20 and set(ids) == set(
        plan(TASKS.index(name))["sealed"]
    )
    _, rec, video, _ = source_info(name)
    assert sha(video) == rec["sha256"]
    outside = "image_side" if name == "tool_hang_real" else "image"
    with h5py.File(video, "r") as h:
        for i in ids:
            g = h["data"]["demo_" + str(i)]
            y = g["actions"][::5]
            x = np.hstack(
                [
                    embed(g["obs"][view][::5], "robo")
                    for view in (outside, "image_wrist")
                ]
            )
            yield x.astype(float), y.astype(float)


def get_test(name, source):
    """One immutable cache per held-out task for retry after a system interruption."""
    dst = WORK / (name + ".npz")
    checksum = WORK / (name + ".sha256.json")
    if not dst.exists():
        rows = list(source())
        assert len(rows) == 20
        x = np.vstack([a for a, b in rows])
        y = np.vstack([b for a, b in rows])
        sizes = np.asarray([len(a) for a, b in rows])
        assert all(len(a) == len(b) > 0 for a, b in rows)
        tmp = dst.with_suffix(".pending.npz")
        np.savez(tmp, x=x, y=y, sizes=sizes)
        freeze(checksum, dict(sha=sha(tmp)))
        tmp.replace(dst)
    assert read(checksum)["sha"] == sha(dst)
    with np.load(dst, allow_pickle=False) as a:
        x, y, sizes = a["x"], a["y"], a["sizes"].tolist()
    assert len(sizes) == 20 and min(sizes) > 0 and sum(sizes) == len(x) == len(y)
    assert (
        x.shape[1] == 1024
        and y.shape[1] == 7
        and np.isfinite(x).all()
        and np.isfinite(y).all()
    )
    return x, y, sizes


def stack(items):
    return tuple(np.vstack([item[k] for item in items]) for k in [0, 1])


def loss(theta, test):
    x, y, sizes = test
    error = np.square(x @ theta - y).mean(1)
    return float(
        np.mean(np.add.reduceat(error, np.cumsum([0] + sizes[:-1])) / np.asarray(sizes))
    )


def gain(base, aug):
    return (base - aug) / (base + aug + 1e-8)


def score_task(dataset, task, split, ref, val, test, jobs, pools):
    """Use the same fixed model for both checks. Never optimize on the test."""
    x0, y0 = stack(ref)
    val = (*stack(val), [len(a) for a, b in val])
    assert len(ref) == 25 and len(val[2]) == 20
    theta0 = fit.ridge(x0, y0)
    baseval, base = loss(theta0, val), loss(theta0, test)
    rows = []
    for edge, ver, k, xb, yb in jobs:
        theta = fit.ridge(np.vstack((x0, xb)), np.vstack((y0, yb)))
        score = pools[dataset, split, edge, ver][k]
        err = abs(gain(baseval, loss(theta, val)) - score)
        assert err < EPS, (dataset, task, split, edge, ver, k, err)
        aug = loss(theta, test)
        out = gain(base, aug)
        assert -1 <= out <= 1
        rows.append(
            dict(
                dataset=dataset,
                task=task,
                split=split,
                edge=edge,
                version=ver,
                batch=k,
                validation=score,
                validation_abs_error=err,
                L0=base,
                L=aug,
                test=out,
            )
        )
    print("locked evaluation", dataset, task, split, len(rows), flush=True)
    return rows


def evaluate_droid(embed, pools, maps):
    df = pd.read_csv(CAND).sort_values("id")
    digs = read(R / "plan/droid_features.json")
    assert set(digs) == set(df[df.role != "sealed"].id) and len(digs) == 1215
    batches = read(R / "plan/droid_batches.json")

    def feature(i):
        assert i in digs
        p = R / "features/droid" / (i + ".npz")
        assert sha(p) == digs[i]
        with np.load(p, allow_pickle=False) as a:
            return a["x"].astype(float), a["y"].astype(float), a["clean"], a["random"]

    for task, group in df.groupby("task"):
        ref = [feature(i)[:2] for i in group[group.role == "reference"].id]
        val = [feature(i)[:2] for i in group[group.role == "validation"].id]
        test = get_test(task, lambda: droid_test(group[group.role == "sealed"], embed))

        def jobs():
            for lab, h in group[group.role == "provider"].groupby("lab"):
                edge = maps[0][task] + maps[1][lab]
                data = {i: feature(i) for i in h.id}
                for k, ids in enumerate(batches[task + "__" + lab]):
                    assert len(ids) == len(set(ids)) == 20 and set(ids) <= set(data)
                    for ver in DVER:
                        if ver in ("raw", "wrist_off"):
                            x, y = stack([data[i] for i in ids])
                            if ver == "wrist_off":
                                x[:, 512:] = 0
                        else:
                            m = 2 if ver == "clean" else 3
                            x, y = stack(
                                [
                                    (data[i][0][data[i][m]], data[i][1][data[i][m]])
                                    for i in ids
                                ]
                            )
                        yield edge, ver, k, x, y

        name = WORK / ("scores_" + task + ".json")
        if not name.exists():
            freeze(
                name, score_task("droid", task, 41000, ref, val, test, jobs(), pools)
            )
        yield from read(name)


def evaluate_robo(embed, pools):
    for idx, task in enumerate(TASKS):
        cfg = plan(idx)
        with np.load(R / "features" / (task + ".npz"), allow_pickle=False) as a:
            data = {
                i: (a["x" + str(i)].astype(float), a["y" + str(i)].astype(float))
                for i in range(200)
                if i not in cfg["sealed"]
            }
        test = get_test(task, lambda: robo_test(task, cfg["sealed"], embed))
        for label, entry in cfg["splits"].items():
            ref = [data[i] for i in entry["ref"]]
            val = [data[i] for i in entry["val"]]

            def jobs():
                for provider in ("X", "Y", "Z", "X1"):
                    edge = "ABC"[idx] + provider[0]
                    for k, ids in enumerate(entry["batch"][provider[0]]):
                        x, y = stack([data[i] for i in ids])
                        if provider == "X1":
                            x[:, 512:] = 0
                        elif provider == "Y":
                            x[:, :512] = 0
                        yield edge, "X1" if provider == "X1" else "raw", k, x, y

            name = WORK / ("scores_" + task + "_" + label + ".json")
            if not name.exists():
                freeze(
                    name,
                    score_task("robo", task, int(label), ref, val, test, jobs(), pools),
                )
            yield from read(name)


def rankings(a, b, ref):
    result = {}
    for restricted, tag in [(False, "raw"), (True, "eligible")]:
        agree = total = ties = 0
        for e, f in itertools.combinations(sorted(a), 2):
            if e[0] != f[0] or (restricted and min(a[e], a[f], b[e], b[f]) <= 0):
                continue
            bonus = BONUS if restricted else 0.0

            def cmp(d):
                return np.sign(
                    (d[e] + bonus * (e in ref)) - (d[f] + bonus * (f in ref))
                )

            x, y = cmp(a), cmp(b)
            if x == 0 or y == 0:
                ties += 1
            else:
                total += 1
                agree += int(x == y)
        result.update(
            {tag + "_pair_agree": agree, tag + "_pairs": total, tag + "_ties": ties}
        )
    return result


def report(rows, cfg, pools):
    rows = pd.DataFrame(rows)
    keys = ["dataset", "split", "edge", "version"]
    assert len(rows) == 6360 and not rows.duplicated(keys + ["batch"]).any()
    assert rows.groupby("dataset").size().to_dict() == cfg["counts"]
    cells = []
    means = {}
    for key, x in rows.groupby(keys):
        x = x.sort_values("batch")
        assert list(x.batch) == list(range(30))
        np.testing.assert_array_equal(x.validation.to_numpy(), pools[key])
        a, b = (
            float(np.mean(x.validation.to_numpy())),
            float(np.mean(x.test.to_numpy())),
        )
        means[key] = b
        cells.append(
            dict(
                **dict(zip(keys, key)),
                validation=a,
                test=b,
                sign_agree=int((a > 0) == (b > 0)),
                positive_validation=int(a > 0),
                positive_test=int(b > 0),
            )
        )
    assert set(means) == set(pools)
    cases = []
    for case in cfg["cases"]:
        d, s, ref = case["dataset"], case["split"], case["reference"]
        m = case["orders"]
        a = case["validation"]
        b = {e: means[d, s, e, v] for e, v in case["which"].items()}
        assert m == assignment(d, a, ref)
        x = assignment(d, b, ref)
        cases.append(
            dict(
                dataset=d,
                split=s,
                source=case["source"],
                version=case["version"],
                reference=" ".join(ref),
                validation=" ".join(m),
                test=" ".join(x),
                orders=len(m),
                negative=sum(b[e] < 0 for e in m),
                nonpositive=sum(b[e] <= 0 for e in m),
                changed=int(m != x),
                edits=len(set(m) ^ set(x)),
                eligible_agree=sum((a[e] > 0) == (b[e] > 0) for e in b),
                edges=len(b),
                **rankings(a, b, ref),
            )
        )
    cells = pd.DataFrame(cells)
    cases = pd.DataFrame(cases)
    rows.to_csv(OUT / "batches.csv", index=False)
    cells.to_csv(OUT / "edges.csv", index=False)
    cells.groupby(["dataset", "version"]).agg(
        edges=("edge", "size"),
        sign_agree=("sign_agree", "sum"),
        val_positive=("positive_validation", "sum"),
        test_positive=("positive_test", "sum"),
    ).to_csv(OUT / "signs.csv")
    cases.to_csv(OUT / "orders.csv", index=False)
    metrics = [
        "orders",
        "negative",
        "nonpositive",
        "changed",
        "edits",
        "eligible_agree",
        "edges",
        "raw_pair_agree",
        "raw_pairs",
        "raw_ties",
        "eligible_pair_agree",
        "eligible_pairs",
        "eligible_ties",
    ]
    summary = cases.groupby(["dataset", "version"])[metrics].sum()
    summary["cases"] = cases.groupby(["dataset", "version"]).size()
    summary.to_csv(OUT / "summary.csv")
    print(summary.to_string())


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "score"))
    args = parser.parse_args()
    P.mkdir(parents=True, exist_ok=True)
    if args.stage == "freeze":
        cfg, _ = validation_orders()
        check_orders(cfg)
        freeze(SPEC, cfg)
        freeze(SEAL, dict(files={**cfg["inputs"], str(SPEC): sha(SPEC)}))
        print("Frozen validation orders:", len(cfg["cases"]), sha(SPEC))
        return
    if not SEAL.is_file():
        parser.error("Run the freeze stage before score.")
    manifest = read(SEAL)
    n = verify_files(
        manifest["files"],
        [
            SPEC,
            Path(__file__),
            V / "pools/wrist.jsonl",
            ROOT / "droid/paths.csv",
            ROOT / "robo/paths.csv",
        ],
    )
    cfg, pools = validation_orders()
    assert cfg == read(SPEC)
    assert manifest["files"] == {**cfg["inputs"], str(SPEC): sha(SPEC)}
    check_orders(cfg)
    print("verified final manifest", n, sha(SEAL), flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with (WORK / "evaluation.lock").open("a") as lock, threadpool_limits(limits=1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = dict(freeze=sha(SEAL), orders=sha(SPEC), script=sha(Path(__file__)))
        freeze(WORK / "started.json", start)
        if (WORK / "done.json").exists():
            done = read(WORK / "done.json")
            assert all(done[k] == v for k, v in start.items())
            verify_files(done["reports"])
            freeze(OUT / "done.json", done)
            print("Already completed under identical freeze. No further evaluation.")
            return
        embed = make_encoder()
        rows = list(evaluate_droid(embed, pools, cfg["maps"]))
        rows.extend(evaluate_robo(embed, pools))
        report(rows, cfg, pools)
        assert sha(SEAL) == start["freeze"]
        verify_files(manifest["files"])
        done = dict(
            **start,
            reports={str(p): sha(p) for p in OUT.glob("*.csv")},
            cached={
                str(p): sha(p) for p in WORK.iterdir() if p.suffix in (".npz", ".json")
            },
        )
        freeze(WORK / "done.json", done)
        freeze(OUT / "done.json", done)
        print("held-out verification PASS", len(rows), flush=True)


if __name__ == "__main__":
    main()
