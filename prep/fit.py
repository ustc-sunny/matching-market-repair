"""One CPU thread. No model or score cache; each row is two fits and two validations."""

from prepare import R, sha, freeze, plan, TASKS
import sys, time, hashlib, json, fcntl
import numpy as np, scipy, scipy.linalg as la
from threadpoolctl import threadpool_info, threadpool_limits
from pathlib import Path


def ridge(x, y):
    dual = len(x) < x.shape[1]
    a = x @ x.T if dual else x.T @ x
    a.flat[:: len(a) + 1] += 0.001
    b = y if dual else x.T @ y
    u = la.solve(a, b, assume_a="pos", check_finite=False, overwrite_a=True)
    return x.T @ u if dual else u


def fit_eval(x, y, v, w, sizes):
    tic = time.perf_counter_ns()
    theta = ridge(x, y)
    mid = time.perf_counter_ns()
    loss = np.square(v @ theta - w).mean(1)
    val = float(
        np.mean(np.add.reduceat(loss, np.cumsum([0] + sizes[:-1])) / np.array(sizes))
    )
    end = time.perf_counter_ns()
    return val, mid - tic, end - mid


def independent(x, y, v, w, sizes):
    u, s, h = la.svd(x, full_matrices=False, check_finite=False)
    theta = h.T @ ((s / (s * s + 0.001))[:, None] * (u.T @ y))
    return np.mean(
        [np.mean(z**2) for z in np.split(v @ theta - w, np.cumsum(sizes)[:-1])]
    )


def run(name):
    base = R / "features" / name
    file = base.with_suffix(".npz")
    met = json.loads(base.with_suffix(".json").read_text())
    assert sha(file) == met["features_sha256"]
    manifest = R / "plan" / (name + ".json")
    assert sha(manifest) == met["split_sha256"]
    cfg = json.loads(manifest.read_text())
    assert cfg == plan(TASKS.index(name))
    with np.load(file) as f:
        data = {k: f[k].astype(np.float64) for k in f}
    assert all(int(k[1:]) not in cfg["sealed"] for k in data)

    def pair(ids):
        return tuple(np.vstack([data[k + str(i)] for i in ids]) for k in "xy")

    target = R / "raw" / (name + ".jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    lock = target.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if target.exists():
        assert len(target.read_text().splitlines()) == 1200
        return
    tmp = target.with_suffix(".work")
    assert not tmp.exists(), tmp
    freeze(
        R / "plan" / (name + "_fit.json"),
        dict(
            script=sha(Path(__file__)),
            feature=met,
            split=sha(manifest),
            numpy=np.__version__,
            scipy=scipy.__version__,
            pools=threadpool_info(),
        ),
    )
    checks = []
    start = time.perf_counter()
    with tmp.open("x") as f:
        for split, entry in cfg["splits"].items():
            x0, y0 = pair(entry["ref"])
            v, w = pair(entry["val"])
            sizes = [len(data["y" + str(i)]) for i in entry["val"]]
            if split == "41000":
                warm = fit_eval(x0, y0, v, w, sizes)
                print(name, "warm", warm[1:])
                err = abs(warm[0] - independent(x0, y0, v, w, sizes))
                assert err < 1e-8
                checks.append(["ref", float(err)])
            jobs = [(j, b) for j in ("X", "X1", "Y", "Z") for b in range(30)]
            np.random.default_rng([int(split), TASKS.index(name), 3]).shuffle(jobs)
            for j, b in jobs:
                ids = entry["batch"][j[0]][b]
                assert len(set(ids)) == 20 and set(ids) <= set(entry[j[0]])
                xb, yb = pair(ids)
                if j == "X1":
                    xb[:, 512:] = 0
                if j == "Y":
                    xb[:, :512] = 0
                x = np.vstack((x0, xb))
                y = np.vstack((y0, yb))
                l0, f0, e0 = fit_eval(x0, y0, v, w, sizes)
                l, f1, e1 = fit_eval(x, y, v, w, sizes)
                gain = (l0 - l) / (l0 + l + 1e-8)
                dur = f0 + e0 + f1 + e1
                assert -1 <= gain <= 1 and dur > 0
                if split == "41000" and b == 0:
                    err = abs(l - independent(x, y, v, w, sizes))
                    assert err < 1e-8
                    checks.append([j, float(err)])
                row = dict(
                    task=name,
                    split=int(split),
                    provider=j,
                    batch=b,
                    members=ids,
                    member_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                    nref=len(x0),
                    nval=len(v),
                    nbatch=len(xb),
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
                f.write(json.dumps(row, allow_nan=False) + "\n")
            f.flush()
            print(
                name,
                split,
                "trials",
                120,
                "elapsed",
                round(time.perf_counter() - start, 1),
            )
    freeze(
        R / "reports" / (name + "_fit_check.json"),
        dict(
            checks=checks,
            rows=1200,
            elapsed=time.perf_counter() - start,
            sha256=sha(tmp),
        ),
    )
    tmp.replace(target)


if __name__ == "__main__":
    with threadpool_limits(1):
        for task in sys.argv[1:]:
            run(task)
