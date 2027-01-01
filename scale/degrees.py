"""Nested market graph degrees using unchanged prefix engine, quotas, clocks and exact historical means."""

import os, sys, random, json, hashlib, resource, itertools, multiprocessing as mp
from pathlib import Path
import numpy as np
import delayed as p, connected as v, quota_pack, score_pools
from connected import g, a, sha, read
from types import SimpleNamespace

S = Path(os.environ["DEGREE_DIR"])
P = S / "plan/degree.json"
N = 50
K = [5, 10, 20, 50, 100]
SEEDS = [1201, 1202, 1203, 1204, 1205]
M = ["batch", "overlap", "all"]


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def atomic(path, z):
    st = path.with_suffix(".part")
    st.write_text(
        json.dumps(z, sort_keys=True, ensure_ascii=True, allow_nan=False, indent=1)
        + "\n"
    )
    st.rename(path)


def plan():
    assert __debug__ and v.LIMIT == 65536 and a.DELTA == 0.01 and a.G == 2
    v.check_pool()
    inputs = [
        Path(t.__file__)
        for t in [p, v, g, a, v.alternate, v.frontier, score_pools, quota_pack]
    ]
    inputs += [
        Path(__file__),
        v.W,
        p.ENGINE,
        p.CODE / "event_engine.cpp",
        p.CODE / "certificate.h",
    ]
    obj = dict(
        n=N,
        suppliers=2 * N,
        k=K,
        seeds=SEEDS,
        methods=M,
        quota=2,
        bonus=0.005,
        limit=v.LIMIT,
        graph="One connected ring plus a full shuffled list of remaining providers per buyer. For each seed hold graph prefixes, column changes, rankings, per-edge DROID score vectors with common perturbation in [-.002,.002], lags and random streams fixed across degrees. Old and revised DA recomputed for each degree.",
        access="Synthetic degree stress test using DROID score-lag pairs. 10% of columns uniformly revised. All unchanged means externally known. One repair, common old orders, independent draws with replacement. RLR-P, 1x measured delay, default three tests. Power-of-two levels. 65536 per revised pair including all issued jobs, no total cap. Unresolved is retained with last return and no publication or ready.",
        measures="All attempts: issued, distinct revised pairs and providers touched, pairs issued at least 512 and 2048 trials, max depth, elapsed CPU from delayed.run (process seconds, generation excluded). Pub and ready only when completed. Relative trial change vs Overlap computed from sums, pointwise wins, paired medians, no independent-market inference. Rotate method order per seed. Never truncate a path based on performance.",
        evidence="JSON raw phases, per-edge counts, final ledger, and SHA-256 of event traces. Verify each in RAM using delayed.verify_trace and compare DA orders. Exact deterministic regeneration in repeat mode except CPU and RSS.",
        inputs={str(t): sha(t) for t in inputs},
    )
    if P.exists():
        assert read(P) == obj
    else:
        atomic(P, obj)
    print("PLAN", sha(P))


def dataset(seed, k):
    r = random.Random(12_000_000 + seed)
    labs = [chr(0x7000 + j) for j in range(2 * N)]
    buyers = [chr(0x4000 + i) for i in range(N)]
    r.shuffle(labs)
    pairs = []
    for i, b in enumerate(buyers):
        ring = [labs[h % (2 * N)] for h in (2 * i, 2 * i + 1, 2 * i + 2)]
        rest = [u for u in labs if u not in ring]
        r.shuffle(rest)
        pairs.extend(b + j for j in sorted((ring + rest)[:k]))
    pi = {j: "".join(r.sample(buyers, N)) for j in sorted(labs)}
    revised = sorted(r.sample(sorted(labs), N // 5))
    g.setup(pairs, pi, cap=2, q=2, bonus=0.005)
    a.configure()
    assert sorted(g.B) == buyers and sorted(g.S) == sorted(labs)
    assert len(g.E) == N * k and all(len(g.buy[b]) == k for b in buyers)
    new = {e for e in g.E if e[1] in revised}
    d = score_pools.load_wrist()
    tags = sorted({e for e, w in d})
    old = {}
    truth = {}
    y = []
    lag = []
    src = []
    st = np.zeros((len(g.E), 9))
    vals = np.array([[[x for x, t in d[e, w]] for w in (0, 1)] for e in tags])
    # Full Cartesian enumeration gives a common edge-to-pool assignment across k.
    attr = {
        b + j: (r.randrange(len(tags)), r.uniform(-0.002, 0.002))
        for b in buyers
        for j in sorted(labs)
    }
    for i, e in enumerate(g.E):
        t, u = attr[e]
        ver = int(e in new)
        src.append((tags[t], u))
        yy = np.clip(vals[t] + u, -1.0, 1.0)
        old[e] = float(yy[0].mean())
        truth[e] = float(yy[ver].mean())
        y.append(yy[ver])
        lag.append([dd for score, dd in d[tags[t], ver]])
        if ver:
            st[i] = [0, 0, 0, -1, 1, -1, 1, -1, 1]
        else:
            st[i] = [v.LIMIT, old[e], 0] + [old[e]] * 6
    ref = v.target(old, set())
    goal = v.target(truth, ref)
    meta = dict(
        priorities=pi,
        revised=revised,
        edges=list(g.E),
        source=src,
        ref=sorted(ref),
        goal=sorted(goal),
        prior=p.dig(st),
    )
    return (new, ref, goal, truth, st, p.B(y), p.A(lag), src), meta


def suffix(seed, k, m):
    return S / "raw" / f"{seed}_{k}_{m}.json"


def verify(job, data, z, T, st):
    p.verify_trace(job, data, z, T, st)
    new, ref, goal, truth, base, Y, L, src = data
    assert not z["answer"] or z["answer"] == sorted(goal)
    assert z["pub"] is None or z["pub"] <= z["ready"]
    assert set(g.E[h] for h in np.flatnonzero(st[:, 0] > base[:, 0])) <= new
    ids = {e: h for h, e in enumerate(g.E)}
    counts = base[:, 0].astype(int)
    clock = issued = 0
    for j, f in enumerate(z["phases"]):
        first, end, n, *_ = f["stats"]
        assert f["start"] == clock and f["length"] == g.T(f["dem"])
        assert sum(f["dem"].values()) == f["planned"]
        assert max(f["dem"].values()) <= f["level"] <= v.LIMIT
        planned = np.zeros(len(g.E), int)
        for e, h in f["dem"].items():
            assert e in new and counts[ids[e]] + h == f["level"]
            planned[ids[e]] = h
        t = T[issued : issued + n]
        spent = np.bincount(t[:, 0], minlength=len(g.E))
        if first < 0:
            assert np.array_equal(spent, planned)
        else:
            assert (
                j + 1 == len(z["phases"])
                and first + clock == z["pub"]
                and (spent <= planned).all()
            )
        assert t[0, 1] == clock + 1 and t[:, 4].max() == clock + end
        clock += end
        issued += n
        counts += spent
    assert clock == z["drain"] and issued == len(T) and np.array_equal(counts, st[:, 0])
    assert (
        counts.max() <= v.LIMIT
        and np.all(st[:, 5] >= st[:, 3])
        and np.all(st[:, 6] <= st[:, 4])
    )
    assert all(st[h, 3] <= truth[e] <= st[h, 4] for h, e in enumerate(g.E))
    if z["pub"] is None:
        box = {e: tuple(st[i, 3:5]) for i, e in enumerate(g.E)}
        monitor = {e: tuple(st[i, 5:7]) for i, e in enumerate(g.E)}
        assert v.certify(box, ref)[0] is None and v.certify(monitor, ref)[0] is None
        act = v.choose(
            job[-1],
            box,
            ref,
            {e: SimpleNamespace(mean=st[i, 1]) for i, e in enumerate(g.E)},
        )
        assert min(counts[ids[e]] for e in act) >= v.LIMIT


def cell(task):
    seed, k, mode = task
    sys.setrecursionlimit(10000)
    data, meta = dataset(seed, k)
    h = digest(meta)
    mpath = S / "raw" / f"{seed}_{k}_graph.json"
    if mpath.exists():
        assert digest(read(mpath)) == h
    else:
        assert mode == "run"
        atomic(mpath, meta)
    s = p.Server(data[1])
    why, ans = s.solve([(data[3][e],) * 2 for e in g.E])
    assert why and ans == sorted(data[2])
    s.close()
    rot = (seed + K.index(k)) % 3
    for m in M[rot:] + M[:rot]:
        fp = suffix(seed, k, m)
        if mode == "run" and fp.exists():
            saved = read(fp)
            assert (
                saved["plan"] == sha(P) and saved["graph"] == h and saved["method"] == m
            )
            continue
        job = (N, seed, 0, m)
        z, t, st = p.run(data, job, 1, True)
        verify(job, data, z, t, st)
        record = dict(
            plan=sha(P),
            seed=seed,
            k=k,
            method=m,
            graph=h,
            run=z,
            counts=(st[:, 0] - data[4][:, 0]).astype(int).tolist(),
            ledger=st.tolist(),
        )
        if mode == "repeat":
            prev = read(fp)
            for x in [prev, record]:
                x["run"].pop("cpu")
            assert prev == record
        else:
            atomic(fp, record)
        print(mode, seed, k, m, z["issued"], z["pub"], z["ready"], flush=True)
        del t, st, z


if __name__ == "__main__":
    mode = sys.argv[1]
    n = int(sys.argv[2])
    assert mode in ["run", "repeat"] and 1 <= n <= 8
    plan()
    tasks = [(s, k, mode) for k in K for s in SEEDS]
    with mp.get_context("spawn").Pool(n, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(cell, tasks, chunksize=1):
            pass
    print("PASS", mode, len(tasks) * 3)
