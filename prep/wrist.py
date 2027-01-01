"""Paired DROID refits. Never reads sealed media or features."""

import argparse
import fcntl
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_info, threadpool_limits

import fit
from prepare import R, freeze, sha

CAMERA_DIR = Path("store/camera")
PLAN = CAMERA_DIR / "plan"
REPORT = CAMERA_DIR / "reports/wrist"
POOL = CAMERA_DIR / "pools/wrist.jsonl"
CAND = Path("store/derived/reserve_audit/candidate.csv")
ENC = sha(Path(__file__).with_name("droid_encode.py"))
BASE = sha(Path(fit.__file__))


def read(p):
    return json.loads(p.read_bytes())


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def provider_layout(cohort):
    """Map eligible task/lab pairs to the same sparse edge IDs as graph.droid."""
    providers = cohort[cohort.role == "provider"]
    tasks = sorted(set(providers.task))
    labs = sorted(set(providers.lab))
    assert len(tasks) == 4 and len(labs) == 12
    buyers = dict(zip(tasks, "ABCD"))
    sellers = dict(zip(labs, "abcdefghijkl"))
    edges = sorted({buyers[t] + sellers[l] for t, l in zip(providers.task, providers.lab)})
    assert len(edges) == 23
    return [buyers, sellers], edges


def audit():
    """Cross-check the encoder, ridge solver, raw pools, role manifest and frame grids."""
    pp = R / "plan"
    protocol = read(pp / "droid_protocol.json")
    all_rows = pd.read_csv(CAND).sort_values("id")
    maps, edges = provider_layout(all_rows)
    pools = sorted((R / "raw/droid").glob("*.jsonl"))
    assert len(pools) == len(edges)
    core = dict(
        maps=maps,
        edges=edges,
        input_sha={str(path): sha(path) for path in pools},
    )
    old = read(pp / "droid_fits.json")
    assert (
        sha(CAND)
        == protocol["manifest"]
        == old["manifest"]
        == "a969a88768bc7171c1c525e227dc0d7d5617746c6b9c38315bed7ac9d37fbd6c"
    )
    assert protocol["script"] == ENC
    assert (
        "ext1 then wrist" in protocol["video"] and "L2 normalized" in protocol["video"]
    )
    assert sha(Path(fit.__file__)) == old["fit"] == BASE
    assert old["batches"] == sha(pp / "droid_batches.json")
    assert old["script"] == sha(Path(__file__).with_name("droid_fit.py"))
    batches = read(pp / "droid_batches.json")
    digs = read(pp / "droid_features.json")
    assert len(all_rows) == all_rows.id.nunique() == 1295
    assert all(
        all_rows.groupby(k).role.nunique().max() == 1
        for k in ("site", "scene", "raw_scene_id")
    )
    df = all_rows[all_rows.role != "sealed"]
    assert len(df) == 1215 and set(df.id) == set(digs)
    paths = [
        CAND,
        Path(__file__),
        Path(fit.__file__),
        Path(__file__).with_name("prepare.py"),
        Path(__file__).with_name("droid_encode.py"),
        *(
            pp / ("droid_" + name + ".json")
            for name in ("protocol", "batches", "fits", "features")
        ),
    ]
    registry = dict(
        inputs={p.name: sha(p) for p in paths},
        original_pools=core["input_sha"],
        versions=["raw_retimed", "supplier_wrist_off"],
        maps=core["maps"],
        design="30 batches per edge x 2. Original IDs and stride-5 frames. TRI always dual view. "
        "Provider external 0:512 intact, version 1 wrist 512:1024 zero. "
        "Batch permutation RNG [41002, first 64 SHA256 bits of task__lab]. "
        "Alternate first condition by position. No score cache.",
        timer="fit_eval twice, reference and augmented. ns, no IO or assembly. delay=(ns-1)//1000000",
        raw_abs_tolerance=1e-10,
        independent_svd_tolerance=1e-8,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pd.__version__,
        threads=[
            {k: p.get(k) for k in ("internal_api", "num_threads", "version")}
            for p in threadpool_info()
        ],
    )
    assert all(
        p["num_threads"] == 1
        for p in registry["threads"]
        if p["internal_api"] in ("openblas", "mkl", "blis")
    )
    freeze(PLAN / "wrist.json", registry)
    stats = dict(
        episodes=len(df),
        sealed_opened=0,
        grid_frames=0,
        max_norm_error=[0.0, 0.0],
        encoder_sha256=ENC,
        feature_manifest_sha256=sha(pp / "droid_features.json"),
        channel_order=protocol["video"],
    )
    for r in df.itertuples():
        p = R / "features/droid" / (r.id + ".npz")
        assert sha(p) == digs[r.id], r.id
        with np.load(p, allow_pickle=False) as a:
            x, y = a["x"], a["y"]
            assert x.shape == (r.ngrid, 1024) and y.shape == (r.ngrid, 7)
            assert np.array_equal(a["idx"], np.arange(0, r.n, 5))
            assert np.isfinite(x).all() and np.isfinite(y).all()
            for i, z in enumerate(np.split(x, 2, axis=1)):
                err = float(np.max(np.abs(np.linalg.norm(z, axis=1) - 1)))
                assert err < 2e-5
                stats["max_norm_error"][i] = max(stats["max_norm_error"][i], err)
            stats["grid_frames"] += len(x)
    ref = {}
    for (task, lab), group in df[df.role == "provider"].groupby(["task", "lab"]):
        key = task + "__" + lab
        assert len(group) == 45 and len(batches[key]) == 30
        p = R / "raw/droid" / (key + ".jsonl")
        assert str(p) in core["input_sha"]
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        raw = sorted(
            (r for r in rows if r["version"] == "raw"), key=lambda r: r["batch"]
        )
        assert len(rows) == 90 and len(raw) == 30
        for k, (ids, r) in enumerate(zip(batches[key], raw)):
            assert r["task"] == task and r["lab"] == lab and r["batch"] == k
            assert len(ids) == len(set(ids)) == 20 and set(ids) <= set(group.id)
            assert r["member_sha256"] == digest(ids)
        ref[key] = raw
    assert set(ref) == set(batches) and len(ref) == 23
    stats["matched_batches"] = len(ref) * 30
    freeze(REPORT / "features.json", stats)
    print("archive PASS", stats, flush=True)
    return df, core, batches, digs, ref


def features(ids, digs):
    out = {}
    for i in ids:
        assert i in digs
        p = R / "features/droid" / (i + ".npz")
        assert sha(p) == digs[i]
        with np.load(p, allow_pickle=False) as a:
            out[i] = (a["x"].astype(float), a["y"].astype(float))
    return out


def stack(data, ids):
    return tuple(np.vstack([data[i][k] for i in ids]) for k in [0, 1])


def paired(df, core, batches, digs, ref):
    part = CAMERA_DIR / "pools/wrist_parts"
    part.mkdir(exist_ok=True)
    start = time.perf_counter()
    for task, group in df.groupby("task"):
        refids = group[group.role == "reference"].id.tolist()
        valids = group[group.role == "validation"].id.tolist()
        assert len(refids) == 25 and len(valids) == 20
        fixed = features(refids + valids, digs)
        x0, y0 = stack(fixed, refids)
        v, w = stack(fixed, valids)
        sizes = [len(fixed[i][0]) for i in valids]
        warm = fit.fit_eval(x0, y0, v, w, sizes)[0]
        refcheck = float(abs(warm - fit.independent(x0, y0, v, w, sizes)))
        assert refcheck < 1e-8
        for lab, h in group[group.role == "provider"].groupby("lab"):
            key = task + "__" + lab
            e = core["maps"][0][task] + core["maps"][1][lab]
            path = part / (e + ".jsonl")
            if path.exists():
                assert len(path.read_text().splitlines()) == 60
                continue
            data = features(h.id, digs)
            rng = np.random.default_rng(
                [41002, int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)]
            )
            tmp = path.with_suffix(".work." + str(time.time_ns()))
            with tmp.open("x") as f:
                for pos, k in enumerate(rng.permutation(30).tolist()):
                    old = ref[key][k]
                    ids = batches[key][k]
                    xb, yb = stack(data, ids)
                    assert (len(x0), len(v), len(xb)) == tuple(
                        old[c] for c in ["nref", "nval", "nbatch"]
                    )
                    y = np.vstack((y0, yb))
                    for order, version in enumerate((pos % 2, 1 - pos % 2)):
                        x = np.vstack((x0, xb))
                        if version:
                            x[len(x0) :, 512:] = 0
                            assert np.array_equal(x[len(x0) :, :512], xb[:, :512])
                            assert np.count_nonzero(x[len(x0) :, 512:]) == 0
                        l0, f0, e0 = fit.fit_eval(x0, y0, v, w, sizes)
                        l, f1, e1 = fit.fit_eval(x, y, v, w, sizes)
                        duration = f0 + e0 + f1 + e1
                        score = (l0 - l) / (l0 + l + 1e-8)
                        assert (
                            duration > 0 and -1 <= score <= 1 and abs(l0 - warm) < 1e-10
                        )
                        assert abs(l0 - old["L0"]) < 1e-10
                        if version == 0:
                            assert (
                                abs(l - old["L"]) < 1e-10
                                and abs(score - old["score"]) < 1e-10
                            )
                        row = dict(
                            task=task,
                            lab=lab,
                            edge=e,
                            version=version,
                            batch=k,
                            pair=pos,
                            within_pair=order,
                            member_sha256=digest(ids),
                            nref=len(x0),
                            nval=len(v),
                            nbatch=len(xb),
                            L0=l0,
                            L=l,
                            score=score,
                            ref_fit_ns=f0,
                            aug_fit_ns=f1,
                            ref_eval_ns=e0,
                            aug_eval_ns=e1,
                            duration_ns=duration,
                            wall_s=duration / 1e9,
                            delay=(duration - 1) // 1000000,
                            raw_score_abs_error=None
                            if version
                            else abs(score - old["score"]),
                            ref_svd_abs_error=refcheck,
                        )
                        f.write(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
            print(
                "refit",
                key,
                e,
                "60 trials",
                round(time.perf_counter() - start, 1),
                "s",
                flush=True,
            )
            # Keep independent checks outside the timing pairs.
    rows = []
    for e in core["edges"]:
        path = part / (e + ".jsonl")
        a = [json.loads(x) for x in path.read_text().splitlines()]
        assert len(a) == 60 and {(r["version"], r["batch"]) for r in a} == {
            (v, k) for v in (0, 1) for k in range(30)
        }
        for i, r in enumerate(a):
            key = r["task"] + "__" + r["lab"]
            old = ref[key][r["batch"]]
            assert (
                e == r["edge"] == core["maps"][0][r["task"]] + core["maps"][1][r["lab"]]
            )
            assert (
                r["pair"] == i // 2
                and r["within_pair"] == i % 2
                and r["version"] == (i // 2 + i % 2) % 2
            )
            assert (
                a[i ^ 1]["batch"] == r["batch"]
                and r["member_sha256"] == old["member_sha256"]
            )
            assert r["duration_ns"] == sum(
                r[z + "_ns"] for z in ["ref_fit", "aug_fit", "ref_eval", "aug_eval"]
            )
            assert (
                r["wall_s"] == r["duration_ns"] / 1e9
                and r["delay"] == (r["duration_ns"] - 1) // 1000000
            )
            assert r["score"] == (r["L0"] - r["L"]) / (r["L0"] + r["L"] + 1e-8)
            assert abs(r["L0"] - old["L0"]) < 1e-10
            if not r["version"]:
                assert (
                    abs(r["score"] - old["score"]) < 1e-10
                    and abs(r["L"] - old["L"]) < 1e-10
                )
            rows.append(r)
    assert len(rows) == 1380
    return rows


def svd_checks(df, core, batches, digs, rows):
    targets = {(r["edge"], r["version"]): r for r in rows if r["batch"] == 0}
    checks = []
    for task, group in df.groupby("task"):
        ids = group[group.role == "reference"].id.tolist()
        vs = group[group.role == "validation"].id.tolist()
        fixed = features(ids + vs, digs)
        x0, y0 = stack(fixed, ids)
        v, w = stack(fixed, vs)
        sizes = [len(fixed[i][0]) for i in vs]
        for lab in sorted(set(group[group.role == "provider"].lab)):
            edge = core["maps"][0][task] + core["maps"][1][lab]
            members = batches[task + "__" + lab][0]
            xb, yb = stack(features(members, digs), members)
            x, y = np.vstack((x0, xb)), np.vstack((y0, yb))
            for version in (0, 1):
                if version:
                    x[len(x0) :, 512:] = 0.0
                check = fit.independent(x, y, v, w, sizes)
                err = float(abs(check - targets[edge, version]["L"]))
                assert err < 1e-8
                checks.append(dict(edge=edge, version=version, batch=0, abs_error=err))
    assert len(checks) == 46
    freeze(REPORT / "svd.json", checks)
    return max(c["abs_error"] for c in checks)


def report(rows, svd):
    data = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows)
    if POOL.exists():
        assert POOL.read_text() == data
    else:
        tmp = POOL.with_suffix(".pending")
        tmp.write_text(data)
        tmp.replace(POOL)
    t = pd.DataFrame(rows)
    agg = []
    for (e, task, lab), g in t.groupby(["edge", "task", "lab"]):
        a = g[g.version == 0].sort_values("batch")
        b = g[g.version == 1].sort_values("batch")
        d = b.score.to_numpy() - a.score.to_numpy()
        agg.append(
            dict(
                edge=e,
                task=task,
                lab=lab,
                pairs=len(d),
                raw=a.score.mean(),
                wrist_off=b.score.mean(),
                delta=d.mean(),
                raw_positive=int(a.score.mean() > 0),
                wrist_off_positive=int(b.score.mean() > 0),
                raw_ms=a.wall_s.mean() * 1000,
                wrist_off_ms=b.wall_s.mean() * 1000,
            )
        )
    out = pd.DataFrame(agg)
    out.to_csv(REPORT / "edges.csv", index=False)
    result = dict(
        sha256=sha(POOL),
        rows=len(t),
        pairs=len(t) // 2,
        positives_raw=int(out.raw_positive.sum()),
        positives_wrist_off=int(out.wrist_off_positive.sum()),
        sign_changes=int((out.raw_positive != out.wrist_off_positive).sum()),
        max_score_abs_error=float(t.raw_score_abs_error.max()),
        max_aug_svd_error=svd,
        max_ref_svd_error=float(t.ref_svd_abs_error.max()),
        zero_delays=int((t.delay == 0).sum()),
        old_delays_reused=False,
        sealed_opened=0,
    )
    freeze(REPORT / "summary.json", result)
    print("wrist PASS", result, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O")
    for p in (PLAN, REPORT, POOL.parent):
        p.mkdir(exist_ok=True, parents=True)
    with (POOL.parent / "wrist.lock").open("a") as lock, threadpool_limits(limits=1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        df, core, batches, digs, ref = audit()
        if args.audit_only:
            return
        rows = paired(df, core, batches, digs, ref)
        svd = svd_checks(df, core, batches, digs, rows)
        report(rows, svd)


if __name__ == "__main__":
    main()
