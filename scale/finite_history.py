"""Paired budget continuation of the delayed replay graphs."""

from pathlib import Path
import os, sys, platform, itertools, random, json, hashlib, resource, multiprocessing as mp
import pandas as pd
import delayed as d
from delayed import np, v, g, a, sha, read, freeze
from launch_budget import empirical_da

O = Path(os.environ["FINITE_DIR"])
T = O / "reports"
REG = O / "plan/finite.json"
STAGES = {"base": 65536, "medium": 262144, "large": 524288}
JOBS = list(itertools.product([50, 100], range(801, 806), [4096], ["batch", "overlap"]))


def job0(j):
    return (j[0], j[1], 0, j[-1])


def original(job):
    return next(z for z in read(d.file(job))["runs"] if z["monitor"] and z["mult"] == 1)


def path(job, h):
    return O / "raw" / (d.file(job).stem + "_" + str(h) + ".json")


def npz(job):
    return d.file(job).with_suffix(".1_1.npz")


def sanitize(obj):
    return {k: t for k, t in obj.items() if k != "cpu"}


def refsha(p):
    return hashlib.sha256(json.dumps(p, sort_keys=True).encode()).hexdigest()


def setup():
    assert __debug__ and v.LIMIT == 65536 and max(STAGES.values()) <= 900000
    assert a.DELTA == 0.01 and a.G == 2
    assert all(sha(Path(k)) == h for k, h in read(d.P)["inputs"].items())
    inputs = {
        str(f): sha(f)
        for f in (Path(__file__), d.P, Path(d.__file__), d.ENGINE, Path(v.__file__))
    }
    logs = {}
    for j in JOBS + [job0(j) for j in JOBS]:
        p = d.file(j)
        assert read(p)["plan"] == sha(d.P)
        logs[str(p)] = sha(p)
        logs[str(npz(j))] = sha(npz(j))
    freeze(
        REG,
        dict(
            inputs=inputs,
            logs=logs,
            jobs=JOBS,
            limits=STAGES,
            history=4096,
            q=2,
            b=2,
            bonus=0.005,
            grid=a.GRID,
            delta=a.DELTA,
            G=a.G,
            monitor=True,
            lag=1,
            version="Default three checks. No candidate extension.",
            setting="Recreate each 50/100-buyer graph with ten offers/buyer. Reuse priorities, reference, old observations, delayed streams. Finite prior has 4096 observations on unchanged pairs, none on revised. Count total limit per pair INCLUDING prior. No global round or bill limit. Three budgets each run independently.",
            comparison="Validate original paths at limit 65536 first. Exact unchanged means: re-read corresponding RLR-P outcomes for same ten graphs, measured delay, 65536 cap on revised edge. No retraining. Check exact trace and final state at 65536. Require ordered launch and release prefixes when increasing limits.",
            output="One run per selector, graph and limit. Save all phase demands, event digests, final ledger, targets and order hashes. Regenerate traces in memory. Charge updates only, all attempted paths including unresolved. No cost-to-completion for censored attempts. Clock missing if no publication. Maintain raw drain as last return. Report arithmetic means, totals, medians and paired completion separately.",
            timing="Process seconds from delayed.run. Includes selection, packing, simulated jobs and prefix monitoring, excluding graph, history, post-hoc verification, and disk. Exact control timings from only.",
            environment=[
                platform.platform(),
                sys.version,
                np.__version__,
                pd.__version__,
            ],
        ),
    )
    print("PASS register", sha(REG), "40 input paths registered")


def checked():
    assert __debug__
    x = read(REG)
    for m in ["inputs", "logs"]:
        assert all(sha(Path(k)) == h for k, h in x[m].items())
    assert all(sha(Path(k)) == h for k, h in read(d.P)["inputs"].items())
    print("PLAN", sha(REG))


def facts(j, data):
    entry = read(d.file(j))
    new, ref, goal, truth, start, Y, D, src = data
    assert entry["job"] == list(j)
    assert (
        sorted(ref) == entry["ref"]
        and sorted(goal) == entry["goal"]
        and goal == empirical_da(truth, ref)
    )
    assert d.dig(start) == entry["prior"] and g.C == g.Q == 2 and g.K == 0.005
    assert all(
        start[k, 0] == (0 if e in new else (j[2] or 65536)) for k, e in enumerate(g.E)
    )
    return dict(
        entry_sha=d.dig(start),
        pairs=len(g.E),
        revised=len(new),
        reference_sha=refsha(sorted(ref)),
        target_sha=refsha(sorted(goal)),
        score_sha=d.dig(Y),
        delay_sha=d.dig(D),
        graph_sha=refsha([g.E, g.rank, src, sorted(new)]),
    )


def preflight(j):
    sys.setrecursionlimit(5000)
    v.LIMIT = 65536
    record = []
    for job in [j, job0(j)]:
        data = d.dataset(*job[:3])
        facts0 = facts(job, data)
        r = original(job)
        with np.load(npz(job)) as h:
            trace = h["trace"]
            st = h["ledger"]
        d.verify_trace(job, data, r, trace, st)
        record.append(
            dict(
                buyers=j[0],
                seed=j[1],
                prior=job[2],
                arm=j[-1],
                old_npz=sha(npz(job)),
                trace=r["trace"],
                ledger=r["state"],
                done=int(r["ready"] is not None),
                **facts0,
            )
        )
    for f in [
        "graph_sha",
        "pairs",
        "revised",
        "reference_sha",
        "target_sha",
        "score_sha",
        "delay_sha",
    ]:
        assert record[0][f] == record[1][f]
    print("PASS input", j, "finite and known old", flush=True)
    return record


def compute(task):
    sys.setrecursionlimit(5000)
    job, h = task
    v.LIMIT = h
    dest = path(job, h)
    if dest.exists():
        assert read(dest)["plan"] == sha(REG)
        return
    data = d.dataset(*job[:3])
    f = facts(job, data)
    r, t, st = d.run(data, job, 1, True)
    d.verify_trace(job, data, r, t, st)
    assert int(st[:, 0].max()) <= h and r["issued"] == int(
        (st[:, 0] - data[4][:, 0]).sum()
    )
    assert (
        (r["answer"] is not None) == (r["ready"] is not None) == (r["pub"] is not None)
    )
    if r["answer"] is not None:
        assert r["answer"] == sorted(data[2])
    else:
        assert int(st[:, 0].max()) == h
    lower = [c for c in STAGES.values() if c < h]
    if not lower:
        assert sanitize(r) == sanitize(original(job))
    for k in lower:
        q = read(path(job, k))
        assert q["facts"] == f and q["plan"] == sha(REG)
        current = q["run"]
        assert current["issued"] <= r["issued"] and current["trace"] == d.dig(
            t[: current["issued"]]
        )
        assert r["phases"][: len(current["phases"])] == current["phases"]
        if current["ready"] is not None:
            assert sanitize(r) == sanitize(current)
    assert all(st[k, 3] <= data[3][e] <= st[k, 4] for k, e in enumerate(g.E))
    freeze(
        dest,
        dict(
            job=job,
            limit=h,
            plan=sha(REG),
            run=r,
            facts=f,
            ledger=st.tolist(),
            ledger_columns="n, mean, var, plan_L, plan_U, mon_L, mon_U, raw_L, raw_U",
            prior_total=int(data[4][:, 0].sum()),
            ref=sorted(data[1]),
            goal=sorted(data[2]),
            edges=g.E,
            n_at_cap=int((st[:, 0] == h).sum()),
            max_n=int(st[:, 0].max()),
            prefix_checks=lower,
            rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        ),
    )
    print(
        "PASS path",
        job,
        h,
        r["issued"],
        r["pub"],
        r["ready"],
        r["drain"],
        round(r["cpu"], 3),
        flush=True,
    )


def audit(p, x):
    b = x.to_csv(index=False).encode()
    if p.exists():
        assert p.read_bytes() == b
    else:
        p.write_bytes(b)


def run(op, nw):
    h = STAGES.get(op)
    if op != "preflight":
        assert (T / "inputs.csv").exists() and len(pd.read_csv(T / "inputs.csv")) == 40
    if h:
        for k in STAGES.values():
            if k < h:
                assert all(path(j, k).exists() for j in JOBS)
    tasks = JOBS.copy()
    random.Random(91552).shuffle(tasks)
    with mp.get_context("spawn").Pool(nw, maxtasksperchild=1) as pool:
        if op == "preflight":
            rows = pool.map(preflight, tasks, chunksize=1)
            x = pd.DataFrame([a for b in rows for a in b])
            assert (
                len(x) == 40
                and x.groupby(["buyers", "seed"]).graph_sha.nunique().eq(1).all()
            )
            audit(T / "inputs.csv", x.sort_values(["buyers", "seed", "prior", "arm"]))
        else:
            pool.map(compute, [(j, h) for j in tasks], chunksize=1)
    print("PASS", op, len(tasks))


def report():
    rows = []
    for j in JOBS:
        for h in [0, *STAGES.values()]:
            if not h:
                p = d.file(job0(j))
                r = original(job0(j))
                goal = read(p)["goal"]
                size = None
            else:
                p = path(j, h)
                x = read(p)
                r = x["run"]
                goal = x["goal"]
                size = x["n_at_cap"]
                assert x["plan"] == sha(REG) and x["limit"] == h and x["job"] == list(j)
                assert d.dig(np.asarray(x["ledger"], np.float64)) == r["state"]
            done = r["ready"] is not None
            assert r["answer"] == (goal if done else None)
            rows.append(
                dict(
                    buyers=j[0],
                    seed=j[1],
                    arm=j[-1],
                    history="finite" if h else "exact",
                    limit=h or 65536,
                    old=4096 if h else "known",
                    done=int(done),
                    unresolved=int(not done),
                    wrong=0,
                    issued=r["issued"],
                    cpu_s=r["cpu"],
                    pub=r["pub"],
                    ready=r["ready"],
                    last_return=r["drain"],
                    pending=r["pending"],
                    phases=len(r["phases"]),
                    at_limit=size,
                    trace=r["trace"],
                    state=r["state"],
                    record=sha(p),
                    file=str(p),
                )
            )
    x = pd.DataFrame(rows)
    assert len(x) == 80 and x.groupby(["history", "limit", "arm"]).size().eq(10).all()
    audit(T / "cells.csv", x)
    key = ["history", "limit", "arm"]
    z = []
    for group, t in x.groupby(key):
        for n in [0, 50, 100]:
            u = t if not n else t[t.buyers == n]
            z.append(
                dict(zip(key, group))
                | dict(
                    buyers=n,
                    n=len(u),
                    completed=u.done.sum(),
                    unresolved=u.unresolved.sum(),
                    errors=u.wrong.sum(),
                    issued_median=u.issued.median(),
                    issued_mean=u.issued.mean(),
                    issued_sum=u.issued.sum(),
                    cpu_median=u.cpu_s.median(),
                    cpu_mean=u.cpu_s.mean(),
                    pub_median_done=u.pub.median(),
                    ready_median_done=u.ready.median(),
                )
            )
    y = pd.DataFrame(z)
    audit(T / "summary.csv", y)
    print(y.round(3).to_string(index=False))
    both = x.set_index(["history", "limit", "buyers", "seed", "arm"]).sort_index()
    b = both.xs("batch", level=-1)
    o = both.xs("overlap", level=-1)
    assert b.index.equals(o.index)
    comp = pd.DataFrame(
        dict(
            batch_done=b.done,
            overlap_done=o.done,
            both=b.done * o.done,
            issued_delta=b.issued - o.issued,
            cpu_delta_s=b.cpu_s - o.cpu_s,
            pub_delta=b.pub - o.pub,
            ready_delta=b.ready - o.ready,
        )
    ).reset_index()
    audit(T / "pairs.csv", comp)
    print(
        comp.groupby(["history", "limit"])[["batch_done", "overlap_done", "both"]]
        .sum()
        .to_string()
    )
    print("PASS 60 finite replays and 20 exact comparisons")


if __name__ == "__main__":
    op = sys.argv[1]
    if op == "register":
        setup()
        sys.exit()
    checked()
    if op == "report":
        report()
    else:
        run(op, int(sys.argv[2]))
