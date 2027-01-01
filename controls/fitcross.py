"""Fit and time revised robomimic providers Y and Z from frozen features."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fit
import numpy as np
import prepare
from prepare import TASKS, R, freeze, plan, sha
from threadpoolctl import threadpool_limits

C = Path("store/controls/versions")


def protocol():
    paths = [
        Path(__file__),
        Path(fit.__file__),
        R / "plan/protocol.json",
        Path(prepare.__file__),
    ]
    for name in TASKS:
        paths.extend(
            [
                R / "features" / (name + ".npz"),
                R / "features" / (name + ".json"),
                R / "raw" / (name + ".jsonl"),
                R / "plan" / (name + ".json"),
            ]
        )
    reg = dict(
        versions={
            "X": "both -> external (X1)",
            "Y": "wrist -> both",
            "Z": "both -> external",
        },
        tasks=TASKS,
        inputs={str(p): sha(p) for p in paths},
        setting="Frozen ResNet18 episodes, 20 sealed, split reference/validation/provider 25/20/45*3. Same 30 batches of 20 episodes per offer, no new splits or new data. Both fits and validations measured per pool entry. Physical draws with replacement in replay.",
        revisions=["X", "Y", "Z", "XY", "XZ", "YZ", "XYZ"],
        arms=["batch", "overlap", "all", "reset"],
        seeds=[0, 1, 2],
        splits=list(range(41000, 41010)),
        cap=300000,
        trials="no launch cap, budget per branch in rounds",
        policy="RLR-P",
        initial="Shared drained Batch checkpoint. Reset discards all evidence but retains orders and physical indices for unchanged offers.",
        aggregation="average across seeds within split and notice, notices within update size before splits. Include unresolved paths, cap missing correct times. No inference across independent markets.",
    )
    freeze(C / "plan/protocol.json", reg)


def work(name):
    target = C / "raw" / (name + ".jsonl")
    if target.exists():
        assert len(target.read_text().splitlines()) == 600
        assert (
            sha(target)
            == json.loads((C / "plan" / (name + ".json")).read_text())["sha256"]
        )
        return
    cfg = plan(TASKS.index(name))
    assert cfg == json.loads((R / "plan" / (name + ".json")).read_text())
    met = json.loads((R / "features" / (name + ".json")).read_text())
    file = R / "features" / (name + ".npz")
    assert met["features_sha256"] == sha(file) and met["split_sha256"] == sha(
        R / "plan" / (name + ".json")
    )
    assert (
        met["source_sha256"]
        == json.loads(Path("reports", name + ".json").read_text())["sha256"]
    )
    with np.load(file) as f:
        data = {k: f[k].astype(np.float64) for k in f}
    assert len(data) == 360 and all(int(k[1:]) not in cfg["sealed"] for k in data)

    def pair(ids):
        return tuple(np.vstack([data[k + str(i)] for i in ids]) for k in "xy")

    archive = [
        json.loads(line)
        for line in (R / "raw" / (name + ".jsonl")).read_text().splitlines()
    ]
    old = {(w["split"], w["provider"], w["batch"]): w for w in archive}
    assert len(old) == 1200 and {p for _, p, _ in old} == {"X", "X1", "Y", "Z"}
    records = []
    err = []
    svd = []
    with threadpool_limits(1):
        for split, d in cfg["splits"].items():
            x0, y0 = pair(d["ref"])
            v, w = pair(d["val"])
            sizes = [len(data["y" + str(i)]) for i in d["val"]]
            jobs = list(itertools.product(["Y", "Z"], range(30)))
            np.random.default_rng([int(split), TASKS.index(name), 123]).shuffle(jobs)
            for j, b in jobs:
                ids = d["batch"][j][b]
                prev = old[int(split), j, b]
                assert (
                    len(set(ids)) == 20
                    and set(ids) <= set(d[j])
                    and ids == prev["members"]
                )
                xb, yb = pair(ids)
                if not b:
                    base = xb.copy()
                    if j == "Y":
                        base[:, :512] = 0.0
                    l, *_ = fit.fit_eval(
                        np.vstack((x0, base)), np.vstack((y0, yb)), v, w, sizes
                    )
                    err.append(abs(l - prev["L"]))
                if j == "Z":
                    xb[:, 512:] = 0.0
                x, y = np.vstack((x0, xb)), np.vstack((y0, yb))
                l0, f0, e0 = fit.fit_eval(x0, y0, v, w, sizes)
                l, f1, e1 = fit.fit_eval(x, y, v, w, sizes)
                err.append(abs(l0 - prev["L0"]))
                if split == "41000" and not b:
                    svd.append(float(abs(l - fit.independent(x, y, v, w, sizes))))
                dur = f0 + e0 + f1 + e1
                gain = (l0 - l) / (l0 + l + 1e-8)
                assert dur > 0 and -1 <= gain <= 1
                records.append(
                    dict(
                        task=name,
                        split=int(split),
                        provider=j + "1",
                        batch=b,
                        members=ids,
                        L0=l0,
                        L=l,
                        score=gain,
                        ref_fit_ns=f0,
                        ref_eval_ns=e0,
                        aug_fit_ns=f1,
                        aug_eval_ns=e1,
                        duration_ns=dur,
                        delay=(dur - 1) // 1000000,
                    )
                )
            print(name, split, len(records), flush=True)
    assert max(err) < 1e-10 and max(svd) < 1e-8 and len(records) == 600
    tmp = target.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, allow_nan=False) + "\n" for r in records))
    tmp.replace(target)
    freeze(
        C / "plan" / (name + ".json"),
        dict(
            archive_comparisons=len(err),
            max_abs_loss_error=max(err),
            svd_error=svd,
            sha256=sha(target),
            n=len(records),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", default=3, type=int)
    args = parser.parse_args()
    for child in ["raw", "plan"]:
        (C / child).mkdir(parents=True, exist_ok=True)
    protocol()
    with ProcessPoolExecutor(args.workers) as ex:
        list(ex.map(work, TASKS))
    print("PASS 1800 fitted and timed pool entries")
