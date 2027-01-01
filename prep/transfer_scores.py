"""Regenerate the sealed and moving evaluation means from verified DROID media."""

import argparse
import subprocess
from pathlib import Path

import fit
import h5py
import numpy as np
import pandas as pd
from prepare import R, W, freeze, sha
from score_pools import read, setup
from threadpoolctl import threadpool_limits

WORK = Path("store/evaluation")
CAND = Path("store/derived/reserve_audit/candidate.csv")
DVER = ("raw", "clean", "random", "wrist_off")
EPS = 1e-10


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


def droid_test(rows, embed, extra=False):
    assert (
        len(rows) == 10 if extra else len(rows) == 20 and set(rows.role) == {"sealed"}
    )
    for r in rows.itertuples():
        src = Path("store/evaluation/media" if extra else "store/raw/media") / r.id
        chk = read(
            Path("store/evaluation/checks" if extra else "store/derived/media_checks")
            / (r.id + ".json")
        )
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


def panel_selection():
    d = pd.read_csv("store/derived/droid_episodes.csv")
    old = pd.read_csv(CAND)
    ids = set(old.id) | set(pd.read_csv("store/derived/metadata_manifest.csv").id)
    ids |= {p.name for p in Path("store/raw/media").iterdir()}
    ids |= {p.stem for p in Path("store/derived/media_checks").glob("*.json")}
    hist = d[d.id.isin(ids)]
    site = old[(old.task == "pick_place") & (old.role == "validation")].site
    eligible = d[
        (d.task == "pick_place")
        & (d.lab == "TRI")
        & (d.filter_label == "valid_metadata")
        & (~d.raw_scene_id.isin(hist.raw_scene_id))
        & (~d.scene.isin(hist.scene))
    ]
    same = (
        eligible[eligible.site.isin(site)]
        .sort_values("id")
        .drop_duplicates("scene")
        .head(10)
    )
    new = eligible[~eligible.site.isin(hist.site)].sort_values(["site", "id"])
    assert len(same) == len(new) == 10 and new.site.nunique() == 2
    selection = pd.concat([same.assign(panel="same"), new.assign(panel="new")])
    freeze(WORK / "panels.json", dict(same=list(same.id), new=list(new.id)))
    return selection


def validate(selection):
    import media_probe
    import validate_media as vm

    media_probe.D = vm.D = WORK / "media"
    vm.out = WORK / "checks"
    for folder in (vm.D, vm.out):
        folder.mkdir(exist_ok=True)
    vm.work.update({vm.digest((r[1], r[2])): r for r in vm.rows})
    keys = ["wrist_decoded_sha256", "ext1_decoded_sha256", "traj.h5_sha256"]
    seen = {k: set() for k in keys}
    for i in pd.read_csv(CAND).id:
        prior = read(Path("store/derived/media_checks") / (i + ".json"))
        for key in keys:
            seen[key].add(prior[key])
    for item in selection.itertuples():
        c = vm.validate(item.id)
        assert c["status"] == "ok" and c["task"] == "pick_place" and c["lab"] == "TRI"
        assert c["n"] == item.n + 1 and c["ngrid"] == item.ngrid
        for key in keys:
            assert c[key] not in seen[key]
            seen[key].add(c[key])


def moving(selection, embed, pools, maps):
    df = pd.read_csv(CAND).sort_values("id")
    df = df[df.task == "pick_place"]
    digs = read(R / "plan/droid_features.json")
    batches = read(R / "plan/droid_batches.json")

    def feature(i):
        p = R / "features/droid" / (i + ".npz")
        assert sha(p) == digs[i]
        with np.load(p, allow_pickle=False) as z:
            return z["x"].astype(float), z["y"].astype(float)

    def evalset(items):
        return (*stack(items), [len(x) for x, _ in items])

    val = evalset([feature(i) for i in df[df.role == "validation"].id])
    x0, y0 = stack([feature(i) for i in df[df.role == "reference"].id])
    t0 = fit.ridge(x0, y0)
    models = []
    for lab, group in df[df.role == "provider"].groupby("lab"):
        edge = "B" + maps[1][lab]
        by_id = {i: feature(i) for i in group.id}
        for k, ids in enumerate(batches["pick_place__" + lab]):
            x, y = stack([by_id[i] for i in ids])
            for v in ("raw", "wrist_off"):
                if v == "wrist_off":
                    x[:, 512:] = 0
                t = fit.ridge(np.vstack((x0, x)), np.vstack((y0, y)))
                assert (
                    abs(
                        gain(loss(t0, val), loss(t, val))
                        - pools["droid", 41000, edge, v][k]
                    )
                    < EPS
                )
                models.append((edge, v, k, t))
    assert len(models) == 720
    output = []
    for panel in ("validation", "same", "new"):
        z = (
            val
            if panel == "validation"
            else evalset(
                list(droid_test(selection[selection.panel == panel], embed, True))
            )
        )
        base = loss(t0, z)
        for edge, v, k, t in models:
            output.append(
                dict(
                    edge=edge,
                    version=v,
                    panel=panel,
                    batch=k,
                    score=gain(base, loss(t, z)),
                )
            )
    df = pd.DataFrame(output)
    df.groupby(["panel", "edge", "version"]).score.mean().rename("mean").to_csv(
        WORK / "moving_scores.csv"
    )


def compare():
    """Hold the original validation reference fixed across all panels."""
    from priority_audit import solve

    fixed = pd.read_csv(
        WORK / "panel_scores.csv", float_precision="round_trip"
    ).set_index(["edge", "version"], verify_integrity=True)
    changes = pd.read_csv(
        WORK / "moving_scores.csv", float_precision="round_trip"
    ).set_index(["panel", "edge", "version"], verify_integrity=True)["mean"]
    sources = sorted({e[1] for e, v in fixed.index})
    edges = sorted({e for e, v in fixed.index})
    assert len(sources) == 12 and len(edges) == 23 and len(fixed) == 46
    assert (
        len(changes) == 72
        and np.isfinite(changes.to_numpy()).all()
        and np.isfinite(fixed.to_numpy()).all()
    )
    common = dict.fromkeys(sources, "ABCD")
    original = {e: fixed.loc[(e, "raw"), "validation"] for e in edges}
    ref = solve(original, common)[0]
    rows = []
    for source in sources:
        versions = {e: ("wrist_off" if e[1] == source else "raw") for e in edges}
        val = {e: fixed.loc[(e, v), "validation"] for e, v in versions.items()}
        test = {e: fixed.loc[(e, v), "test"] for e, v in versions.items()}
        base = solve(val, common, ref)[0]
        for panel in ("test", "same", "new"):
            scores = test if panel == "test" else val.copy()
            if panel != "test":
                for e, v in versions.items():
                    if e[0] == "B":
                        assert abs(val[e] - changes.loc[("validation", e, v)]) < EPS
                        scores[e] = changes.loc[(panel, e, v)]
            matched = solve(scores, common, ref)[0]
            rows.append(
                dict(
                    source=source,
                    panel=panel,
                    reference=" ".join(sorted(ref)),
                    validation=" ".join(sorted(base)),
                    reallocated=" ".join(sorted(matched)),
                    orders=len(base),
                    retained=len(base & matched),
                    nonpositive=sum(scores[e] <= 0 for e in base),
                    agree=int(base == matched),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(WORK / "allocations.csv", index=False)
    print(
        df.groupby("panel")[["orders", "retained", "nonpositive", "agree"]]
        .sum()
        .to_string()
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["sealed", "prepare-moving", "moving", "compare"])
    args = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    if args.stage == "compare":
        compare()
        return
    if args.stage == "prepare-moving":
        validate(panel_selection())
        return
    assert sha(W) == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    frame, maps = setup("frame", 41000)
    wrist, _ = setup("wrist", 41000)
    pools = {
        ("droid", 41000, e, DVER[v]): [s for s, _ in pairs]
        for (e, v), pairs in frame.items()
    }
    for (e, v), pairs in wrist.items():
        if v:
            pools["droid", 41000, e, "wrist_off"] = [s for s, _ in pairs]
    freeze(
        WORK / "inputs.json",
        dict(
            cohort=sha(CAND),
            batches=sha(R / "plan/droid_batches.json"),
            features=sha(R / "plan/droid_features.json"),
            scores=sorted(pools.items()),
        ),
    )
    with threadpool_limits(1):
        embed = make_encoder()
        if args.stage == "sealed":
            rows = pd.DataFrame(evaluate_droid(embed, pools, maps))
            rows = rows[rows.version.isin(["raw", "wrist_off"])]
            rows.groupby(["edge", "version"])[["validation", "test"]].mean().to_csv(
                WORK / "panel_scores.csv"
            )
        else:
            assert (WORK / "panels.json").exists()
            moving(panel_selection(), embed, pools, maps)


if __name__ == "__main__":
    main()
