"""Single connected market test. RLR at complete phase drains, zero delay."""

import os, sys, time, math, json, resource, random, heapq, hashlib, collections, itertools, multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import adaptive as a, graph as g, alternate, frontier
from prepare import sha, freeze
from score_pools import read, load_wrist

S = Path(os.environ["SCALE_DIR"])
D = S / "raw/scale"
P = S / "plan/scale.json"
W = Path(os.environ["CAMERA_DIR"]) / "pools/wrist.jsonl"
N = [10, 25, 50, 100, 250, 500]
SEEDS = [801, 802, 803, 804, 805]
LIMIT = 65536
METHODS = ["batch", "overlap", "all"]


def check_pool():
    # Timings are machine dependent. Bind each run to its own input and
    # check the complete paired layout before using scores or durations.
    catalog = load_wrist()
    keys = {e for e, version in catalog}
    assert len(keys) == 23
    assert set(catalog) == set(itertools.product(keys, (0, 1)))
    for records in catalog.values():
        assert len(records) == 30
        assert all(
            -1 <= y <= 1 and isinstance(d, int) and 0 <= d <= (2**31 - 1) // 5
            for y, d in records
        )


def register():
    check_pool()
    import score_pools

    paths = [Path(x.__file__) for x in (a, g, alternate, frontier, score_pools)] + [
        W,
        Path(__file__),
    ]
    D.mkdir(exist_ok=True, parents=True)
    freeze(
        P,
        dict(
            sizes=N,
            seeds=SEEDS,
            methods=METHODS,
            source={str(p): sha(p) for p in paths},
            market="One connected graph per seed and size, 2B suppliers. Permuted ring plus uniform remaining edges, 10 distinct suppliers per buyer. Independent priority permutations, order and launch quota 2. 10% columns chosen uniformly. Each edge resamples one DROID pair of raw/revised 30-score vectors. Add a common U[-.002,.002] offset per edge to both versions to avoid ties. Clip support.",
            access="Idealized externally known old means. Reset all revised columns. Original R from exact old means, bonus .005. Unmonitored screened or full RLR at drains. Zero delay. Per revised edge and stage reveal next independent draws with replacement. Grid CS with G=2 and delta=.01. Last level 65536 per revised pair, not fixed total. No model fits.",
            counts="Analytic optimal launch rounds per complete level at quota 2. CPU and wall include state, actual draws, CS, locks and selectors and load, not building a packing or graph. RSS entire new Linux child per market for all methods. One untimed entry and point test and selectors before rotating methods. Measure median of 5 extra runs per operator on entry box.",
            timing="One market per fresh worker. No wall-clock speedup claim. Retain failed and censored cells. No prefix monitoring.",
        ),
    )


def dataset(n, seed):
    rng = random.Random(n * 100000 + seed)
    catalog = load_wrist()
    tags = sorted({e for e, v in catalog})
    arr = np.array([[[p for p, d in catalog[e, v]] for v in (0, 1)] for e in tags])
    buyers = [chr(0x4000 + i) for i in range(n)]
    providers = [chr(0x7000 + i) for i in range(2 * n)]
    rng.shuffle(providers)
    pairs = []
    for i, b in enumerate(buyers):
        selected = {providers[k % (2 * n)] for k in (2 * i, 2 * i + 1, 2 * i + 2)}
        selected.update(rng.sample([j for j in providers if j not in selected], 7))
        pairs.extend(b + j for j in sorted(selected))
    rng.shuffle(buyers)
    pi = {j: "".join(rng.sample(buyers, n)) for j in sorted(providers)}
    g.setup(pairs, pi, cap=2, q=2, bonus=0.005)
    a.configure()
    changed = set(rng.sample(sorted(g.S), n // 5))
    new = {e for e in g.E if e[1] in changed}
    assert len(g.S) == 2 * n and len(g.B) == n and len(g.E) == 10 * n
    seen = {g.B[0]}
    queue = list(seen)
    for v in queue:
        for e in g.incident[v]:
            for w in e:
                if w not in seen:
                    queue.append(w)
                    seen.add(w)
    assert seen == set(g.V) and all(len(g.buy[i]) == 10 for i in g.B)
    values = {
        e: np.clip(
            arr[rng.randrange(len(tags))] + rng.uniform(-0.002, 0.002), -1.0, 1.0
        )
        for e in g.E
    }
    old = {e: float(v[0].mean()) for e, v in values.items()}
    truth = {e: float(v[int(e in new)].mean()) for e, v in values.items()}
    R = target(old, set())
    goal = target(truth, R)
    base = {e: (-1.0, 1.0) if e in new else (old[e], old[e]) for e in g.E}
    return new, values, R, goal, base, truth


def target(mu, R):
    # Independent asynchronous DA with displaced buyers requeued.
    pref = {
        i: sorted(
            (e for e in g.buy[i] if mu[e] > 0),
            key=lambda e: (mu[e] + g.K * (e in R), -ord(e[1])),
        )
        for i in g.B
    }
    held = {j: [] for j in g.S}
    num = collections.Counter()
    todo = collections.deque(g.B)
    while todo:
        i = todo.popleft()
        while num[i] < g.C and pref[i]:
            e = pref[i].pop()
            j = e[1]
            held[j].append(e)
            num[i] += 1
            if len(held[j]) > g.C:
                x = max(held[j], key=g.rank.get)
                held[j].remove(x)
                num[x[0]] -= 1
                if x != e:
                    todo.append(x[0])
    return frozenset(e for edges in held.values() for e in edges)


def lock_index(box, L, U):
    # Fixed box, same ID-first lock rule as graph.locks. Re-test incident edges after removal.
    rem = set(g.E)
    cap = dict.fromkeys(g.V, g.C)
    fixed = set()
    ready = []

    def valid(e):
        if e not in rem or box[e][0] <= 0:
            return False
        i, j = e
        return (
            sum(h in rem and g.rank[h] < g.rank[e] for h in g.sell[j]) < cap[j]
            and sum(h in rem and h != e and U[h] >= L[e] for h in g.buy[i]) < cap[i]
        )

    def exitbuyer(i):
        if not any(e in rem and box[e][1] > 0 for e in g.buy[i]):
            return {e for e in g.buy[i] if e in rem}
        return set()

    for i in g.B:
        rem.difference_update(exitbuyer(i))
    for e in g.E:
        if valid(e):
            heapq.heappush(ready, e)
    while ready:
        e = heapq.heappop(ready)
        if not valid(e):
            continue
        fixed.add(e)
        gone = {e}
        for v in e:
            cap[v] -= 1
            if cap[v] == 0:
                gone.update(h for h in g.incident[v] if h in rem)
        rem.difference_update(gone)
        for i in {h[0] for h in gone}:
            extra = exitbuyer(i)
            rem.difference_update(extra)
            gone.update(extra)
        for w in {v for h in gone for v in h}:
            for h in g.incident[w]:
                if h in rem and box[h][0] > 0:
                    heapq.heappush(ready, h)
    return None if rem else frozenset(fixed)


def certify(box, R):
    L = {e: lo + g.K * (e in R) for e, (lo, hi) in box.items()}
    U = {e: hi + g.K * (e in R) for e, (lo, hi) in box.items()}
    for test, fn in [
        ("renew", lambda: g.renewal(box, R, L, U)),
        ("lock", lambda: lock_index(box, L, U)),
        ("propose", lambda: g.proposals(box, L, U)),
    ]:
        m = fn()
        if m is not None:
            return m, test
    return None, None


def choose(m, box, R, st):
    if m == "batch":
        return frontier.frontier(box, R)
    if m == "overlap":
        return alternate.empirical(st, box, R)
    return set(g.E)


def clock():
    return time.process_time_ns(), time.perf_counter_ns()


def spent(t):
    u, v = clock()
    return (u - t[0]) * 1e-6, (v - t[1]) * 1e-6


def phase_run(data, n, seed, m):
    new, values, R, goal, base, truth = data
    start = clock()
    box = base.copy()
    st = {
        e: SimpleNamespace(
            mean=lo if e not in new else 0.0,
            cnt=0 if e in new else LIMIT,
            s=0.0,
            var=0.0,
        )
        for e, (lo, hi) in box.items()
    }
    draws = {
        e: np.random.default_rng([832, n, seed, ord(e[0]), ord(e[1])])
        for e in sorted(new)
    }
    lines = a.lines
    phases = []
    launches = rounds = 0
    bad = False
    outside = False
    while True:
        tc = clock()
        answer, how = certify(box, R)
        cert_ms = spent(tc)[0]
        if answer is not None:
            break
        tc = clock()
        active = choose(m, box, R, st)
        select_ms = spent(tc)[0]
        assert active
        current = min(st[e].cnt for e in active)
        if current >= LIMIT:
            break
        level = 1 << current.bit_length()
        demand = {e: level - st[e].cnt for e in sorted(active) if st[e].cnt < level}
        assert demand and set(demand) <= new
        duration = g.T(demand)
        cost = sum(demand.values())
        launches += cost
        rounds += duration
        phases.append(
            dict(
                level=level,
                active=len(active),
                charges=cost,
                rounds=duration,
                cert_ms=cert_ms,
                select_ms=select_ms,
                edges=sorted(demand.items()),
            )
        )
        for e, k in demand.items():
            s = st[e]
            # Default int64 draws give a common stream at all partitions.
            ids = draws[e].integers(0, 30, size=k, dtype=np.int64)
            y = values[e][1][ids]
            sums = np.cumsum(np.r_[s.s, y])
            prev = np.arange(s.cnt, level)
            prev[0] = max(1, prev[0])
            s.var += float(np.sum((y - sums[:-1] / prev) ** 2) * 0.25)
            s.s = float(sums[-1])
            s.cnt = level
            s.mean = s.s / level
            r = 2 * min(u + v * s.var for u, v in lines) / level
            l, h = box[e]
            lo = max(l, s.mean - r)
            hi = min(h, s.mean + r)
            if lo > hi:
                bad = True
                lo = max(-1, s.mean - r)
                hi = min(1, s.mean + r)
            box[e] = (lo, hi)
        # A buyer rejection can bring a low-count edge back. Only each edge has 17 levels.
        assert len(phases) <= LIMIT.bit_length() * len(new)
        if not all(box[e][0] <= truth[e] <= box[e][1] for e in demand):
            outside = True
    cpu_ms, wall_ms = spent(start)
    assert not bad and sum(st[e].cnt for e in new) == launches
    return dict(
        method=m,
        done=answer is not None,
        correct=answer == goal if answer is not None else None,
        proof=how,
        cpu_ms=cpu_ms,
        wall_ms=wall_ms,
        rounds=rounds,
        trials=launches,
        phases=phases,
        coverage_violation=outside,
        answer=None if answer is None else sorted(answer),
        final_box=box,
        last_test_ms=cert_ms,
    )


def unit():
    rng = random.Random(139)
    for i in range(1500):
        b = "ABCD"[: rng.randrange(1, 5)]
        p = "abcde"[: rng.randrange(1, 6)]
        g.setup(
            [u + v for u in b for v in p if rng.random() < 0.85] or ["Aa"],
            {j: "".join(rng.sample(b, len(b))) for j in p},
            cap=rng.choice([1, 2, 3]),
        )
        xs = [-0.5, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4]
        box = {e: tuple(sorted(rng.choices(xs, k=2))) for e in g.E}
        R = target({e: rng.choice(xs) for e in g.E}, set())
        assert certify(box, R) == g.certify(box, R)
    print("PASS 1500 lock/controller identity checks", flush=True)


def measure(pair):
    n, seed = pair
    out = D / f"{n}_{seed}.json"
    if out.exists():
        assert read(out)["registry"] == sha(P)
        return
    sys.setrecursionlimit(5000)
    tic = clock()
    data = dataset(n, seed)
    build = spent(tic)
    new, values, R, goal, base, truth = data
    st = {e: SimpleNamespace(mean=(l + h) * 0.5) for e, (l, h) in base.items()}
    point = {e: (v, v) for e, v in truth.items()}
    fns = dict(
        entry=lambda: certify(base, R),
        point=lambda: certify(point, R),
        batch=lambda: choose("batch", base, R, st),
        overlap=lambda: choose("overlap", base, R, st),
    )
    warm = {k: f() for k, f in fns.items()}
    assert warm["point"][0] == goal and warm["entry"][0] in [None, goal]
    if n <= 50:
        for b in (base, point):
            assert certify(b, R) == g.certify(b, R)
    times = collections.defaultdict(list)
    for k in range(5):
        for name in np.roll(list(fns), k):
            tic = clock()
            val = fns[name]()
            times[str(name)].append(spent(tic))
            assert val == warm[name]
    i = seed % 3
    rows = [phase_run(data, n, seed, m) for m in METHODS[i:] + METHODS[:i]]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    assert all(
        z["done"] and z["correct"] or not z["done"] and z["correct"] is None
        for z in rows
    )
    freeze(
        out,
        dict(
            registry=sha(P),
            buyers=n,
            seed=seed,
            sellers=2 * n,
            edges=len(g.E),
            changed=len(new),
            changes=sorted(new),
            reference=sorted(R),
            target=sorted(goal),
            batch=len(warm["batch"]),
            overlap=len(warm["overlap"]),
            times=times,
            build=build,
            rss_mib=rss,
            runs=rows,
        ),
    )
    print(
        n,
        seed,
        [(z["method"], z["done"], z["trials"], round(z["cpu_ms"])) for z in rows],
        flush=True,
    )


if __name__ == "__main__":
    assert __debug__
    register()
    unit()
    with mp.get_context("spawn").Pool(
        int(os.environ["SCALE_WORKERS"]), maxtasksperchild=1
    ) as pool:
        pool.map(measure, [(b, s) for b in N for s in SEEDS], chunksize=1)
    print("SCALE COMPLETE", flush=True)
