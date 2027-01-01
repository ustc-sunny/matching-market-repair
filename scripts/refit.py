"""Each actual issue calls fit_eval twice, even on repeated inputs."""

import os, sys, time, heapq, hashlib, json, collections, itertools
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
import multiprocessing as mp
from threadpoolctl import threadpool_info, threadpool_limits
import fit, alternate, frontier, adaptive as a, replay
from replay import ctrl, g, sha, freeze
from prepare import R
from checkpoint import loadcp
from score_pools import read
from wrist import CAND, features, stack, BASE, digest
from stability_radius import scan
from run_market import configure, BASE as RUNS
from launch_budget import empirical_da
import argparse

CP = None
REG = None
BUD = 1024
FRESH = 81227
METH = ["batch", "overlap"]


def frame():
    assert (
        sha(CAND) == "a969a88768bc7171c1c525e227dc0d7d5617746c6b9c38315bed7ac9d37fbd6c"
    )
    assert sha(Path(fit.__file__)) == BASE
    buyers, labs = g.droid()
    a.configure()
    df = pd.read_csv(CAND).sort_values("id")
    df = df[df.role != "sealed"]
    info, who = {}, {}
    for task, b in buyers.items():
        group = df[df.task == task]
        info[b] = [[*group[group.role == k].id] for k in ["reference", "validation"]]
        assert [len(u) for u in info[b]] == [25, 20]
        for lab, d in group[group.role == "provider"].groupby("lab"):
            who[b + labs[lab]] = (task + "__" + lab, d.id.tolist())
    assert sorted(who) == list(g.E) and all(len(v[1]) == 45 for v in who.values())
    return info, who


def init():
    global ref, src, old, arr, raw, orders
    info, src = frame()
    batch = read(R / "plan/droid_batches.json")
    old = {e: batch[s[0]] for e, s in src.items()}
    assert all(
        len(old[e]) == 30
        and all(
            len(set(b)) == len(b) == 20 and set(b) <= set(src[e][1]) for b in old[e]
        )
        for e in g.E
    )
    ds = read(R / "plan/droid_features.json")
    ids = [i for rr in info.values() for group in rr for i in group] + [
        i for _, group in src.values() for i in group
    ]
    assert set(ids) == set(ds) and len(ids) == len(ds) == 1215
    arr = features(ids, ds)
    ref = {
        b: (*stack(arr, u), *stack(arr, v), [len(arr[k][0]) for k in v])
        for b, (u, v) in info.items()
    }
    raw = read(CP)
    orders = frozenset(raw["run"]["orders"])
    assert raw["run"]["ready"] != None and raw["run"]["resets"] == 0


def members(j, e, v, k, audit=False):
    assert v == int(e[1] == j)
    rng = np.random.default_rng(
        [FRESH, 91 if audit else 19, ord(j), ord(e[0]), ord(e[1]), v, k]
    )
    if v:
        idx = sorted(rng.choice(45, 20, replace=False).tolist())
        return -1, [src[e][1][m] for m in idx]
    bid = int(rng.integers(30))
    return bid, old[e][bid]


def actual(j, e, v, k, audit=False):
    bid, ids = members(j, e, v, k, audit)
    x0, y0, V, W, sizes = ref[e[0]]
    xb, yb = stack(arr, ids)
    if v:
        xb[:, 512:] = 0.0
    x, y = np.vstack((x0, xb)), np.vstack((y0, yb))
    tic = time.process_time_ns()
    l0, f0, t0 = fit.fit_eval(x0, y0, V, W, sizes)
    l, f, t = fit.fit_eval(x, y, V, W, sizes)
    cpu = time.process_time_ns() - tic
    gain = (l0 - l) / (l0 + l + 1e-8)
    d = f0 + f + t0 + t
    assert d > 0 and -1 <= gain <= 1 and cpu > 0
    return dict(
        e=e,
        v=v,
        k=k,
        bid=bid,
        members=digest(ids),
        loss0=l0,
        loss=l,
        score=gain,
        ns=[f0, t0, f, t],
        cpu_ns=cpu,
        lag=(d - 1) // 1000000,
    )


def run(j, method, get, budget=BUD, *, keep="all", observer=None):
    cp = replay.fork(loadcp(raw), orders, j, 1, keep=keep)
    if observer is not None:
        observer("start", replay.save(cp))
    st, offset = cp
    ctrl.choice.cache_clear()
    pending = []
    buf = {e: {} for e in st}
    tick = 0
    log = []
    phases = []
    verdict = None
    z = 1
    idx = a.Index(orders, 0.0, True, True)

    def check(which, edge=None):
        nonlocal verdict
        if verdict:
            return
        b = {e: getattr(x, which) for e, x in st.items()}
        answer, test = idx.solve(b, edge) if which == "mon" else g.certify(b, orders)
        if answer is not None:
            assert scan(b, orders, answer)
            verdict = dict(
                pub=tick,
                at=len(log),
                channel=which,
                test=test,
                answer=sorted(answer),
                box=b,
            )

    check("plan")
    check("mon")
    while not verdict and len(log) < budget:
        box = {e: x.plan for e, x in st.items()}
        if method == "batch":
            active = frontier.frontier(box, orders)
            slots, left, z = frontier.planned(orders)(st, "RLR", z)
        else:
            active, slots, left, z = alternate.pack(
                st, "RLR", z, box, orders, "overlap"
            )
        assert left > 0 and active
        phases.append(
            dict(start=tick, expected=left, active=sorted(active), used=len(log))
        )
        touched = set()
        while (left and not verdict and len(log) < budget) or pending:
            tick += 1
            if left and not verdict and len(log) < budget:
                group = tuple(next(slots))
                left -= 1
                assert (
                    len(group) == len(set(group))
                    and max(collections.Counter("".join(group)).values(), default=0)
                    <= 2
                )
                if len(group) > budget - len(log):
                    group = group[: budget - len(log)]
                    left += 1
                for e in group:
                    st[e].issued += 1
                    touched.add(e)
                for e in group:
                    s = st[e]
                    k = s.issued
                    row = get(j, e, s.version, k + offset[e])
                    assert (
                        row["e"] == e
                        and row["k"] == k + offset[e]
                        and row["v"] == s.version
                    )
                    due = tick + row["lag"]
                    log.append(dict(row, t=tick, due=due))
                    heapq.heappush(pending, (due, e, k, row["score"]))
            while pending and pending[0][0] == tick:
                _, e, k, score = heapq.heappop(pending)
                s = st[e]
                buf[e][k] = score
                while s.pre + 1 in buf[e]:
                    s.observe(s.pre + 1, buf[e].pop(s.pre + 1))
                    check("mon", e)
        assert not any(buf.values()) and all(x.issued == x.pre for x in st.values())
        if not left or verdict:
            for e in touched:
                st[e].commit()
            check("plan")
        phases[-1].update(end=tick, remaining=left)
        assert tick <= 300000 and all(not x.resets for x in st.values())
    assert verdict or len(log) == budget
    assert tick == max([r["due"] for r in log] + [0]) and (
        not verdict or verdict["at"] == len(log)
    )
    if observer is not None:
        observer("end", replay.save(cp))
    return dict(
        lab=j,
        method=method,
        verdict=verdict,
        issued=len(log),
        drain=tick,
        ready=tick if verdict else None,
        phases=phases,
        draws=log,
        init_sha=sha(CP),
        registration=sha(REG),
        full=idx.full,
        checks=idx.calls,
    )


def measure(job):
    lab, method = job
    result = run(lab, method, actual)
    # A second pass must give the same decisions without repeating model fits.
    trace = {(w["e"], w["v"], w["k"]): w for w in result["draws"]}

    def fetch(j, e, v, k):
        return {
            key: value
            for key, value in trace[e, v, k].items()
            if key not in ("t", "due")
        }

    assert run(lab, method, fetch) == result
    assert result["issued"] == len(trace)
    freeze(REG.parent / f"{lab}_{method}.json", result)
    print(lab, method, result["issued"], result["ready"], flush=True)


def diagnostic(lab):
    global FRESH
    FRESH = 81227
    return {
        e: float(np.mean([actual(lab, e, 1, k, True)["score"] for k in range(1, 65)]))
        for e in g.sell[lab]
    }


def main():
    global CP, REG, FRESH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="common", choices=["common", "count"])
    parser.add_argument("--seed", type=int, choices=[3, 4, 5], default=3)
    parser.add_argument("--workers", type=int, default=1, choices=range(1, 33))
    parser.add_argument(
        "--labs",
        nargs="+",
        choices=list("abcdefghijkl"),
        help="Optional subset for a smoke test",
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Also draw 64 independent batches on each changed pair",
    )
    args = parser.parse_args()
    FRESH = 81224 + args.seed
    parent = RUNS / "wrist" / args.profile / str(args.seed) / "shared"
    CP = parent / "initial_batch_RLR-P.json"
    settings = read(parent / "settings.json")
    assert settings["profile"] == args.profile and settings["seed"] == args.seed
    out = Path("store/refit") / args.profile / str(args.seed)
    labs = sorted(args.labs or list("abcdefghijkl"))
    if args.labs:
        out = out / ("subset_" + "".join(labs))
    assert len(labs) == len(set(labs))
    REG = out / "settings.json"
    with threadpool_limits(1):
        init()
        # Restore the requested ranking after loading the common feature layout.
        pool, ranks = configure("wrist", args.profile)
        assert ranks == settings["ranks"]
        assert (
            hashlib.sha256(
                json.dumps(sorted(pool.items()), allow_nan=False).encode()
            ).hexdigest()
            == settings["pool"]
        )
        baseline = {e: float(np.mean([x for x, _ in pool[e, 0]])) for e in g.E}
        assert orders == empirical_da(baseline, frozenset())
        out.mkdir(exist_ok=False, parents=True)
        freeze(
            REG,
            dict(
                checkpoint=sha(CP),
                seed=FRESH,
                ceiling=BUD,
                options=vars(args),
                ranks=ranks,
                features=sha(R / "plan/droid_features.json"),
                batches=sha(R / "plan/droid_batches.json"),
            ),
        )
        jobs = [
            (lab, METH[(i + t) % 2]) for t in range(2) for i, lab in enumerate(labs)
        ]
        with ProcessPoolExecutor(args.workers, mp_context=mp.get_context("fork")) as ex:
            list(ex.map(measure, jobs))
            diagnostics = (
                list(ex.map(diagnostic, labs))
                if args.diagnostic
                else [{} for j in labs]
            )
    rows = []
    for lab, obs in zip(labs, diagnostics):
        goal = empirical_da(baseline | obs, orders) if obs else None
        if obs:
            freeze(out / (lab + "_diagnostic.json"), obs)
        paired = {}
        for method in METH:
            result = read(out / f"{lab}_{method}.json")
            v = result["verdict"]
            for w in result["draws"]:
                key = w["e"], w["v"], w["k"]
                data = w["members"], w["score"]
                assert data == paired.setdefault(key, data)
            rows.append(
                dict(
                    lab=lab,
                    method=method,
                    done=int(result["ready"] is not None),
                    trials=result["issued"],
                    seconds=sum(sum(x["ns"]) for x in result["draws"]) / 1e9,
                    pub=v["pub"] if v else None,
                    ready=result["ready"],
                    answer=" ".join(v["answer"]) if v else None,
                    diagnostic_agreement=int(set(v["answer"]) == goal)
                    if v and obs
                    else None,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(out / "paths.csv", index=False)
    print(
        df.groupby("method").agg(
            done=("done", "sum"),
            attempts=("done", "size"),
            trials=("trials", "mean"),
            seconds=("seconds", "mean"),
        )
    )


if __name__ == "__main__":
    main()
