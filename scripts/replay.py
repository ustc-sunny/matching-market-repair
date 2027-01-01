"""Finite-pool replay. Scores and measured durations stay paired.
Trace columns: round, edge id, physical version number, physical index, batch, due round.
Within-edge issued index and all prefix steps reconstructible from trace + archived start state."""

import graph as g
from graph import ctrl
from prepare import R, TASKS, sha, freeze
import os, sys, time, resource, copy, json, hashlib, fcntl
from pathlib import Path
from collections import Counter
import numpy as np
from dataclasses import asdict

MAX_TRIALS = 900000


def inputs(kind, split):
    if kind == "robo":
        assert 41000 <= split <= 41009
        g.robo()
        files = [(R / "raw" / (task + ".jsonl"), i) for task, i in zip(TASKS, "ABC")]
        maps = dict(zip(TASKS, "ABC")), dict(zip("XYZ", "XYZ"))
        versions = ["X1"]
    else:
        assert kind == "droid" and split == 41000
        maps = g.droid()
        files = [(p, "") for p in sorted((R / "raw/droid").glob("*.jsonl"))]
        assert len(files) == 23
        versions = ["clean", "random"]
    pool = {}
    for f, i in files:
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if kind == "robo":
                if r["split"] != split:
                    continue
                e = i + r["provider"][0]
                v = int(r["provider"] == "X1")
            else:
                e = maps[0][r["task"]] + maps[1][r["lab"]]
                v = ["raw", "clean", "random"].index(r["version"])
            z = pool.setdefault((e, v), [None] * 30)
            assert z[r["batch"]] is None
            z[r["batch"]] = (r["score"], r["delay"])
    assert len(pool) == (12 if kind == "robo" else 69)
    assert all(None not in z for z in pool.values())
    return pool, maps, versions, {str(p): sha(p) for p, _ in files}


def empty():
    return ({e: ctrl.Edge(version=0) for e in g.E}, {e: 0 for e in g.E})


def fork(cp, ref, changed=None, new=0, keep="all"):
    assert keep in ("all", "booked", "none")
    st, offset = copy.deepcopy(cp)
    for e, a in st.items():
        assert a.issued == a.pre == a.can
        if e[1] == changed:
            assert a.version != new
            st[e] = ctrl.Edge(version=new)
            offset[e] = 0
        elif keep == "none" or (keep == "booked" and e not in ref):
            offset[e] += a.issued
            st[e] = ctrl.Edge(version=a.version)
    return st, offset


def save(cp):
    st, offset = cp
    return dict(ledger={e: asdict(a) for e, a in st.items()}, offset=offset.copy())


def stream(split, seed, e, v):
    # Counter-keyed by split, policy seed, edge, version. Lazy fixed blocks of iid pool indices.
    return np.random.default_rng([split, seed, ord(e[0]), ord(e[1]), v])


class Draws:
    def __init__(self, pool, split, seed):
        self.pool = pool
        self.split = split
        self.seed = seed
        self.a = {}

    def __call__(self, e, v, n):
        assert 1 <= n <= MAX_TRIALS
        key = (e, v)
        if key not in self.a:
            self.a[key] = (stream(self.split, self.seed, e, v), [])
        rng, blocks = self.a[key]
        b, j = divmod(n - 1, 4096)
        while len(blocks) <= b:
            blocks.append(rng.integers(0, 30, size=4096, dtype=np.uint8).tolist())
        i = blocks[b][j]
        return i, self.pool[key][i]


def execute(cp, ref, draw, policy, H=300000, mode="all", zero=False, track=True):
    st, offset = cp
    before = save(cp)
    g.ctrl.choice.cache_clear()
    rule = policy.split("-")[0]
    mon = policy.endswith("-P")
    assert rule in ("Width", "RLR")
    idx = {e: i for i, e in enumerate(g.E)}
    start = 0
    trace = np.empty(
        (H * min(len(g.E), g.Q * len(g.B), g.Q * len(g.S)), 6), dtype=np.uint32
    )
    events = []
    trial_ns = 0

    def trial(t, e, v, k):
        nonlocal start, trial_ns
        a = time.process_time_ns()
        pos = offset[e] + k
        i, (val, due) = draw(e, v, pos)
        if zero:
            due = 0
        trace[start] = (t, idx[e], v, pos, i, t + due)
        start += 1
        trial_ns += time.process_time_ns() - a
        return val, due

    def check(box, ref):
        return g.certify(box, ref, mode)

    def emit(*items):
        events.append(items)

    w = time.perf_counter_ns()
    c = time.process_time_ns()
    r = ctrl.run(st, ref, rule, trial, H=H, monitor=mon, check=check, emit=emit)
    cpu = time.process_time_ns() - c
    wall = time.perf_counter_ns() - w
    assert r["launches"] == start and cpu >= trial_ns
    z = trace[:start]
    t = r["pub"]
    if r["ready"] is not None:
        assert all(a.issued == a.can == a.pre for a in st.values())
        assert t is not None and r["ready"] == max(t, int(z[:, 5].max(initial=0)))
    charges = {
        str(b): int(np.searchsorted(z[:, 0], b, side="right"))
        for b in (1000, 10000, 100000, H)
        if b <= H
    }
    by_buyer = {i: 0 for i in g.B}
    by_edge = np.bincount(z[:, 1], minlength=len(g.E))
    for e, j in idx.items():
        assert int(by_edge[j]) == st[e].issued - before["ledger"][e]["issued"]
        by_buyer[e[0]] += int(by_edge[j])
    stats = dict(
        policy=policy,
        mode=mode,
        cap=H,
        zero=zero,
        reference=sorted(ref),
        controller_s=(cpu - trial_ns) / 1e9,
        callback_s=trial_ns / 1e9,
        wall_s=wall / 1e9,
        rss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        by_buyer=by_buyer,
        at_budget=charges,
        pending_end=int((z[:, 5] > H).sum()),
        buffered_end=int(
            sum(s.issued - s.pre for s in st.values()) - np.sum(z[:, 5] > H)
        ),
        pending_pub=None if t is None else int((z[:, 5] > t).sum()),
    )
    return dict(run=r | stats, events=events, before=before, after=save(cp)), z
