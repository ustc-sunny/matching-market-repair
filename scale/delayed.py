"""Same connected graphs and streams as connected. Paired delayed schedules."""

import os, sys, ctypes as ct, time, random, resource, itertools, json, hashlib, collections, multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
import connected as v, quota_pack
from connected import np, g, sha, freeze, read, a
from score_pools import load_wrist

S = Path(os.environ["DELAY_DIR"])
R = S / "raw/delay"
P = S / "plan/delay.json"
CODE = Path(__file__).resolve().parent
ENGINE = S / "code/event_engine.so"
lib = ct.CDLL(str(ENGINE))
ip = ct.c_int
ptr = ct.c_void_p
lib.create_server.restype = ptr
lib.create_server.argtypes = [ip, ip, ip, ptr, ip, ptr]
lib.solve_box.restype = ip
lib.solve_box.argtypes = [ptr, ptr, ptr]
lib.run_phase.restype = None
lib.run_phase.argtypes = [ptr] * 6 + [ip, ip, ptr, ptr, ptr, ip]
lib.free_server.restype = None
lib.free_server.argtypes = [ptr]


def A(x):
    return np.ascontiguousarray(x, dtype=np.int32)


def B(x):
    return np.ascontiguousarray(x, dtype=np.float64)


def address(x):
    assert x.flags.c_contiguous and x.dtype in (np.int32, np.float64)
    return x.ctypes.data


class Server:
    def __init__(self, ref):
        ib = {x: k for k, x in enumerate(g.B)}
        ij = {x: k for k, x in enumerate(g.S)}
        meta = A([[ib[e[0]], ij[e[1]], g.rank[e], int(e in ref)] for e in g.E])
        lines = B(a.lines)
        self.h = lib.create_server(
            len(g.B), len(g.S), len(g.E), address(meta), len(lines), address(lines)
        )
        self.ans = A(np.zeros(len(g.E)))

    def close(self):
        lib.free_server(self.h)

    def solve(self, box):
        x = B(box)
        w = lib.solve_box(self.h, address(x), address(self.ans))
        return int(w), self.out(w)

    def out(self, w):
        return None if not w else [g.E[k] for k in np.flatnonzero(self.ans)]

    def phase(self, st, E, T, Y, L, monitor, shadow=False):
        z = A(np.zeros(12))
        release = A(np.zeros(len(E)))
        lib.run_phase(
            self.h,
            *map(address, (st, E, T, Y, L)),
            len(E),
            int(monitor),
            address(z),
            address(self.ans),
            address(release),
            int(shadow),
        )
        return list(map(int, z)), release, self.out(z[8])


M = ["batch", "overlap"]
F = [0, 1, 5]
N = [50, 100, 250, 500]
SEED = list(range(801, 806))
OLD = [0, 4096]


def cases():
    return list(itertools.product(N, SEED, [0], M)) + list(
        itertools.product(N[:2], SEED, [4096], M)
    )


def register():
    R.mkdir(exist_ok=True, parents=True)
    paths = (
        [ENGINE]
        + [
            CODE / p
            for p in [
                "delayed.py",
                "event_engine.cpp",
                "certificate.h",
                "quota_pack.py",
            ]
        ]
        + [Path(t.__file__) for t in (v, v.alternate, v.frontier, a, g)]
        + [v.W, v.P]
    )
    v.check_pool()
    assert all(sha(Path(p)) == h for p, h in read(v.P)["source"].items())
    freeze(
        P,
        dict(
            primary="measured lag 1x, all four sizes with exact unchanged means. Existing graphs 801:805. Same capped 65536 per pair including finite history. Continuation until first certificate or no active target left. Drain every launched job, no total cutoff.",
            finite="additional n=50,100. Old order book externally supplied as before. Each unaffected edge starts with 4096 iid old draws and a single grid endpoint interval. Use fresh independent stream suffix. Per-edge cap includes prior 4096. No fitting cost charged for initial evidence.",
            delays="Sample joint (DROID gain, recorded lag) for same edge and batch, multiply integer lag by 0,1,5. Zero is an event after all launches of that round. Source ring and same offset as connected.",
            clocks="Controller process CPU for cert, selection, actual schedule construction, vectorized simulator draw/arrival preparation for planned slot sequence and event loop. Excludes graph, prior generation, disk IO and evaluator checks outside run. Canceled suffix not charged. Peak RSS per worker for both schedules and all multipliers of one selector.",
            controls="Run RLR and RLR-P separately, assert exact ordered prefix, cancellation and equal final order when published. Quota 2, kappa .005, G2, delta .01. Planner endpoint only, monitor intersect every returned complete prefix. Ties ordered by edge then index.",
            jobs=cases(),
            multipliers=F,
            inputs={str(p): sha(p) for p in paths},
        ),
    )
    print("PLAN", sha(P))


def dataset(n, seed, old):
    new, vals, ref, goal, base, truth = v.dataset(n, seed)
    rng = random.Random(n * 100000 + seed)
    pr = [chr(0x7000 + j) for j in range(2 * n)]
    rng.shuffle(pr)
    for i in range(n):
        ring = {pr[k % (2 * n)] for k in (2 * i, 2 * i + 1, 2 * i + 2)}
        rng.sample([x for x in pr if x not in ring], 7)
    buyers = list(g.B)
    rng.shuffle(buyers)
    for j in g.S:
        rng.sample(buyers, n)
    assert set(rng.sample(list(g.S), n // 5)) == {e[1] for e in new}
    d = load_wrist()
    tags = sorted({e for e, z in d})
    prior = np.zeros((len(g.E), 9))
    batches = []
    lags = []
    src = []
    for h, e in enumerate(g.E):
        key = tags[rng.randrange(len(tags))]
        off = rng.uniform(-0.002, 0.002)
        ver = int(e in new)
        src.append((key, off))
        gain, lag = zip(*d[key, ver])
        y = np.clip(np.array(gain) + off, -1.0, 1.0)
        assert np.array_equal(y, vals[e][ver])
        batches.append(y)
        lags.append(lag)
        lo, hi = base[e]
        count = 0 if ver else v.LIMIT
        mu = 0.0 if ver else lo
        var = 0.0
        if old and not ver:
            count = old
            x = y[stream(n, seed, e, ver).integers(0, 30, size=count)]
            total = np.cumsum(x)
            mu = float(total[-1] / count)
            var = float(
                np.sum((x - np.r_[0.0, total[:-1] / np.arange(1, count)]) ** 2) * 0.25
            )
            half = 2 * min(u + w * var for u, w in a.lines) / count
            lo, hi = max(-1.0, mu - half), min(1.0, mu + half)
        prior[h] = [count, mu, var, lo, hi, lo, hi, lo, hi]
    return new, ref, goal, truth, prior, B(batches), A(lags), src


def stream(n, s, e, ver):
    return np.random.default_rng([832 if ver else 9741, n, s, ord(e[0]), ord(e[1])])


def sched(demand, ids):
    slots = list(quota_pack.slots(demand))
    assert len(slots) == g.T(demand)
    counts = A([len(t) for t in slots])
    E = np.fromiter(
        (ids[e] for t in slots for e in t), np.int32, count=sum(demand.values())
    )
    T = np.repeat(np.arange(1, len(slots) + 1, dtype=np.int32), counts)
    return E, T


def dig(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def run(data, job, f, mon, shadow=False):
    n, seed, old, m = job
    new, ref, goal, truth, start, Y, D, src = data
    t0 = time.process_time()
    clock = 0
    trial = 0
    idx = {e: h for h, e in enumerate(g.E)}
    st = start.copy()
    s = Server(ref)
    rng = {e: stream(n, seed, e, int(e in new)) for e in g.E if e in new or old}
    if old:
        for e in g.E:
            if e not in new:
                rng[e].integers(0, 30, size=old)
    phases = []
    logs = []
    pub = None
    answer = None
    cancel = pend = checks = full = 0
    why = 0
    while True:
        why, answer = s.solve(st[:, 3:5])
        if why:
            pub = clock
            break
        if not phases and mon:
            why, answer = s.solve(st[:, 5:7])
            if why:
                pub = clock
                break
        box = {e: tuple(st[i, 3:5]) for i, e in enumerate(g.E)}
        active = v.choose(
            m, box, ref, {e: SimpleNamespace(mean=st[i, 1]) for i, e in enumerate(g.E)}
        )
        assert active
        floor = min(int(st[idx[e], 0]) for e in active)
        if floor >= v.LIMIT:
            break
        z = 1 << floor.bit_length()
        dem = {e: z - int(st[idx[e], 0]) for e in sorted(active) if st[idx[e], 0] < z}
        E, T = sched(dem, idx)
        order = E.argsort(kind="stable")
        ids = np.empty(len(E), np.int32)
        at = 0
        for e, k in dem.items():
            ids[order[at : at + k]] = rng[e].integers(0, 30, size=k)
            at += k
        assert at == len(ids)
        vals = Y[E, ids]
        lags = D[E, ids] * f
        # The native event queue uses signed 32-bit round indices.
        if clock + int(T[-1]) + int(lags.max()) > np.iinfo(np.int32).max:
            raise OverflowError("Round count exceeds the trace format")
        result, release, ans = s.phase(st, E, T, vals, lags, mon, shadow)
        first, end, used, pending, ck, ff, back, peak, kind, last, win, backat = result
        checks += ck
        full += ff
        assert end >= last and used <= len(T)
        if first >= 0:
            assert mon and used == np.searchsorted(T, first, "right")
            pub = clock + first
            pend = pending
            cancel = len(T) - used
            answer = ans
            why = kind
        else:
            assert used == len(T)
        phases.append(
            dict(
                start=clock,
                length=int(T[-1]),
                planned=len(E),
                level=z,
                active=len(active),
                dem=dem,
                stats=result,
            )
        )
        logs.append(
            (
                E[:used],
                T[:used] + clock,
                ids[:used],
                lags[:used],
                release[:used] + clock,
            )
        )
        clock += end
        trial += used
        if pub is not None:
            break
        assert len(phases) <= 17 * len(g.E)
    s.close()
    cpu = time.process_time() - t0
    trace = (
        np.vstack([np.column_stack(t) for t in logs])
        if logs
        else np.empty((0, 5), np.int32)
    )
    assert trial == len(trace) == int((st[:, 0] - start[:, 0]).sum())
    assert answer is None or set(answer) == goal
    assert pub is None or 0 <= pub <= clock
    return (
        dict(
            mult=f,
            monitor=mon,
            issued=trial,
            pub=pub,
            ready=clock if answer is not None else None,
            drain=clock,
            cpu=cpu,
            answer=answer,
            why=why,
            cancel=cancel,
            pending=pend,
            checks=checks,
            full=full,
            phases=phases,
            trace=dig(trace),
            state=dig(st),
        ),
        trace,
        st,
    )


def verify_trace(job, data, result, trace, st):
    n, seed, old, m = job
    new, ref, goal, truth, start, Y, D, src = data
    assert result["trace"] == dig(trace) and result["state"] == dig(st)
    e, t, b, d, release = trace.T
    assert (
        len(e) == result["issued"]
        and np.all(t[:-1] <= t[1:])
        and np.array_equal(D[e, b] * result["mult"], d)
    )
    for vec in [[ord(x[k]) for x in g.E] for k in (0, 1)]:
        ids = (t.astype(np.int64) << 16) + np.array(vec)[e]
        assert np.unique(ids, return_counts=True)[1].max(initial=0) <= 2
    assert np.all((t[:-1] != t[1:]) | (e[:-1] < e[1:]))
    order = e.argsort(kind="stable")
    counts = np.bincount(e, minlength=len(g.E))
    assert np.array_equal(counts, st[:, 0] - start[:, 0])
    z = 0
    for k in np.flatnonzero(counts):
        idx = order[z : z + counts[k]]
        z += len(idx)
        assert np.array_equal(np.maximum.accumulate(t[idx] + d[idx]), release[idx])
        pair = g.E[k]
        ini = int(start[k, 0])
        assert ini < v.LIMIT
        a0 = stream(n, seed, pair, int(pair in new)).integers(
            0, 30, size=ini + len(idx)
        )
        assert np.array_equal(a0[ini:], b[idx])
        assert abs(st[k, 1] - Y[k, a0].mean()) < 1e-10
    assert result["drain"] == int((t + d).max(initial=0))
    if result["pub"] is not None:
        assert result["ready"] == result["drain"] and t.max(initial=0) <= result["pub"]
        assert result["pending"] == int(
            sum((t + d > result["pub"]).astype(np.int64))
        ) and result["answer"] == sorted(goal)
    else:
        assert result["ready"] is None
    assert result["cancel"] == sum(
        x["planned"] - x["stats"][2] for x in result["phases"]
    )
    assert all(st[h, 5] <= truth[edge] <= st[h, 6] for h, edge in enumerate(g.E))


def file(job):
    return R / ("_".join(map(str, job)) + ".json")


def subset(log, st, T, co, nom):
    # Same RLR-P launch prefix. Each partial suffix cut at the end of a whole slot.
    assert log["issued"] <= co["issued"] and np.array_equal(T, nom[: len(T)])
    if co["pub"] is not None:
        assert (
            log["pub"] is not None
            and log["pub"] <= co["pub"]
            and log["ready"] <= co["ready"]
        )
    assert log["drain"] <= co["drain"]


def measure(job):
    sys.setrecursionlimit(5000)
    if file(job).exists():
        assert read(file(job))["plan"] == sha(P)
        return
    n, seed, old, m = job
    data = dataset(n, seed, old)
    if old == 0:
        r = read(v.D / f"{n}_{seed}.json")
        assert r["reference"] == sorted(data[1]) and r["target"] == sorted(data[2])
        orig = next(row for row in r["runs"] if row["method"] == m)
    paths = []
    for f in np.roll(F, seed % 3).tolist():
        runs = {}
        seq = [False, True] if (seed + f + (m == "batch")) % 2 else [True, False]
        for mon in seq:
            z, T, st = run(data, job, f, mon)
            verify_trace(job, data, z, T, st)
            runs[mon] = (z, st, T)
            if not old and not mon:
                assert orig["trials"] == z["issued"] and bool(orig["done"]) == (
                    z["pub"] is not None
                )
                if not f:
                    assert orig["rounds"] == z["drain"]
            np.savez_compressed(
                file(job).with_suffix(f".{f}_{int(mon)}.npz"), trace=T, ledger=st
            )
            paths.append(z)
        subset(*runs[True], runs[False][0], runs[False][2])
        print(
            "PAIR",
            job,
            f,
            [(x[0]["issued"], x[0]["pub"], x[0]["ready"]) for x in runs.values()],
            flush=True,
        )
    obj = dict(
        job=job,
        plan=sha(P),
        runs=paths,
        ref=sorted(data[1]),
        goal=sorted(data[2]),
        prior=dig(data[4]),
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
    freeze(file(job), obj)


if __name__ == "__main__":
    assert __debug__
    register()
    tasks = cases()
    random.Random(177).shuffle(tasks)
    with mp.get_context("spawn").Pool(int(sys.argv[1]), maxtasksperchild=1) as ex:
        ex.map(measure, tasks, chunksize=1)
    print("DELAY COMPLETE", len(tasks))
