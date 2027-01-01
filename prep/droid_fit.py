"""Matched real trials in DROID. No sealed episodes. CI or DA are not part of the training."""

from fit import (
    R,
    sha,
    freeze,
    fit_eval,
    independent,
    threadpool_info,
    threadpool_limits,
)
import hashlib, json, fcntl, time, sys
import numpy as np, pandas as pd
from pathlib import Path

cand = Path("store/derived/reserve_audit/candidate.csv")
assert sha(cand) == "a969a88768bc7171c1c525e227dc0d7d5617746c6b9c38315bed7ac9d37fbd6c"
df = pd.read_csv(cand).sort_values("id")
df = df[df.role != "sealed"]
out = R / "raw/droid"
out.mkdir(exist_ok=True, parents=True)


def setup():
    cfg = {}
    for (task, lab), rows in df[df.role == "provider"].groupby(["task", "lab"]):
        assert len(rows) == 45
        key = task + "__" + lab
        rng = np.random.default_rng(
            [41000, int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)]
        )
        cfg[key] = [
            sorted(rng.choice(rows.id.values, 20, replace=False).tolist())
            for _ in range(30)
        ]
    assert len(cfg) == 23
    freeze(R / "plan/droid_batches.json", cfg)
    freeze(
        R / "plan/droid_fits.json",
        dict(
            fit=sha(Path(__file__).with_name("fit.py")),
            script=sha(Path(__file__)),
            manifest=sha(cand),
            batches=sha(R / "plan/droid_batches.json"),
            pools=threadpool_info(),
            rows_per_edge=90,
            versions=["raw", "clean", "random"],
            n_edges=23,
            reference_and_validation="fixed unfiltered TRI; no sealed episodes",
            primary="change one provider per independent fork; clean vs raw and equal-size random vs clean",
            provider_priority="A priori request order fold,pick_place,press_button,wipe",
            penalty=0.001,
        ),
    )
    return cfg


def read(idx, dig):
    path = R / "features/droid" / (idx + ".npz")
    assert sha(path) == dig[idx]
    with np.load(path) as a:
        return {
            k: a[k].astype(float) if k in ["x", "y"] else a[k]
            for k in ["x", "y", "clean", "random"]
        }


def stack(data, ids, version):
    return tuple(
        np.vstack(
            [
                data[i][k] if version == "raw" else data[i][k][data[i][version]]
                for i in ids
            ]
        )
        for k in ["x", "y"]
    )


def main():
    lock = (out / "run.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cfg = setup()
    if "--plan" in sys.argv:
        return
    dig = json.loads((R / "plan/droid_features.json").read_bytes())
    assert set(dig) == set(df.id)
    start = time.perf_counter()
    for task, group in df.groupby("task"):
        ref = group[group.role == "reference"].id.tolist()
        val = group[group.role == "validation"].id.tolist()
        assert len(ref) == 25 and len(val) == 20 and not set(ref) & set(val)
        fixed = {i: read(i, dig) for i in ref + val}
        x0, y0 = stack(fixed, ref, "raw")
        v, w = stack(fixed, val, "raw")
        sizes = [len(fixed[i]["x"]) for i in val]
        warm = fit_eval(x0, y0, v, w, sizes)
        err = abs(warm[0] - independent(x0, y0, v, w, sizes))
        print(task, "warmup_ns", warm[1:], "ref check", err)
        assert err < 1e-8
        for lab, h in group[group.role == "provider"].groupby("lab"):
            key = task + "__" + lab
            path = out / (key + ".jsonl")
            if path.exists():
                assert len(path.read_text().splitlines()) == 90
                continue
            data = {i: read(i, dig) for i in h.id}
            jobs = [(j, k) for j in ("raw", "clean", "random") for k in range(30)]
            np.random.default_rng(
                [41001, int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)]
            ).shuffle(jobs)
            tmp = path.with_suffix(".running")
            if tmp.exists():
                tmp.rename(tmp.with_suffix(".interrupted." + str(time.time_ns())))
            with tmp.open("x") as f:
                for ver, k in jobs:
                    ids = cfg[key][k]
                    assert len(set(ids)) == 20 and set(ids) <= set(data)
                    xb, yb = stack(data, ids, ver)
                    x = np.vstack((x0, xb))
                    y = np.vstack((y0, yb))
                    l0, f0, e0 = fit_eval(x0, y0, v, w, sizes)
                    l, f1, e1 = fit_eval(x, y, v, w, sizes)
                    assert abs(l0 - warm[0]) < 1e-10
                    gain = (l0 - l) / (l0 + l + 1e-8)
                    duration = f0 + f1 + e0 + e1
                    assert -1 <= gain <= 1 and duration > 0
                    check = None
                    if k == 0:
                        check = float(abs(l - independent(x, y, v, w, sizes)))
                        assert check < 1e-8
                    row = dict(
                        task=task,
                        lab=lab,
                        version=ver,
                        batch=k,
                        member_sha256=hashlib.sha256(
                            json.dumps(ids).encode()
                        ).hexdigest(),
                        nref=len(x0),
                        nval=len(v),
                        nbatch=len(xb),
                        L0=l0,
                        L=l,
                        score=gain,
                        ref_fit_ns=f0,
                        aug_fit_ns=f1,
                        ref_eval_ns=e0,
                        aug_eval_ns=e1,
                        duration_ns=duration,
                        delay=(duration - 1) // 1000000,
                        svd_error=check,
                    )
                    f.write(json.dumps(row, allow_nan=False) + "\n")
            tmp.replace(path)
            print(
                time.strftime("%FT%T"),
                key,
                "90 trials",
                round(time.perf_counter() - start, 1),
            )
    print("complete", len(list(out.glob("*.jsonl"))))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
