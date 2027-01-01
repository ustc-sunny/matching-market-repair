"""Evaluator only. Audit keyed launches, both clocks, blocking, and prefix costs, with no policy feedback."""

import json, itertools, sys, time, os
from pathlib import Path
import numpy as np, pandas as pd
from replay import g, inputs, stream, sha, R
from air_allocation import oracle
from droid_results import da


def exact(kind, pool, changed=None, v=0, ref=()):
    mu = {
        e: float(np.mean([r[0] for r in pool[e, v if e[1] == changed else 0]]))
        for e in g.E
    }
    if kind == "robo":
        return set(oracle(mu, set(ref))[0])
    a = da({tuple(k): v for k, v in mu.items()}, set(map(tuple, ref)))[0]
    return {i + j for i, j in a}


def target(tag, kind, pool, M0):
    if tag in ["initial", "frozen_initial"]:
        return M0
    if tag == "renew_initial":
        return exact(kind, pool, ref=M0)
    _, seller, v, *branch = tag.split("_")
    ans = exact(kind, pool, seller, int(v), M0)
    if branch == ["renew"]:
        ans = exact(kind, pool, seller, int(v), ans)
    return ans


def verify(folder, tag, r, rec, split, seed, pool):
    if r["status"] == "blocked":
        assert r["launches"] == 0 and r["ready"] is None and r["pub"] is None
        return
    p = folder / (tag + ".npy")
    assert sha(p) == rec["trace_sha256"]
    z = np.load(p, mmap_mode="r")
    assert z.shape == (r["launches"], 6)
    t = z[:, 0]
    end = z[:, 5]
    assert (
        np.all(t[1:] >= t[:-1])
        and np.all(t <= r["rounds"])
        and np.all(t >= 1)
        and np.all(end >= t)
    )
    assert int((end > r["rounds"]).sum()) == r["pending_end"]
    for key, n in r["at_budget"].items():
        assert n == np.searchsorted(t, int(key), side="right")
    if r["pub"] is not None:
        assert np.all(t <= r["pub"]) and int((end > r["pub"]).sum()) == r["pending_pub"]
        assert len([x for x in rec["events"] if x[0] == "publish"]) == 1
        ready = max(r["pub"], int(end.max(initial=0)))
        assert (ready if ready <= r["cap"] else None) == r["ready"]
    if r["status"] == "cap":
        assert r["rounds"] == r["cap"] and r["pub"] is None
    if r["status"] == "ready":
        assert (
            r["ready"] == r["rounds"] and not r["buffered_end"] and not r["pending_end"]
        )
    counts = {v: np.zeros(r["rounds"] + 1, np.uint8) for v in g.V}
    buffer = 0
    for idx, e in enumerate(g.E):
        before = rec["before"]["ledger"][e]
        after = rec["after"]["ledger"][e]
        a = z[z[:, 1] == idx]
        assert len(a) == after["issued"] - before["issued"]
        assert after["issued"] >= after["pre"] >= after["can"]
        if r["ready"] is not None:
            assert after["issued"] == after["pre"] == after["can"]
        if not len(a):
            continue
        assert np.all(a[1:, 0] > a[:-1, 0])
        for vertex in e:
            counts[vertex][a[:, 0]] += 1
        v = before["version"]
        assert np.all(a[:, 2] == v)
        begin = before["issued"] + rec["before"]["offset"][e]
        assert np.array_equal(a[:, 3], np.arange(begin + 1, begin + 1 + len(a)))
        rng = stream(split, seed, e, v)
        draws = np.concatenate(
            [
                rng.integers(0, 30, size=4096, dtype=np.uint8)
                for _ in range((begin + len(a) + 4095) // 4096)
            ]
        )
        assert np.array_equal(draws[begin : begin + len(a)], a[:, 4])
        delay = np.array([v[1] for v in pool[e, v]])
        assert np.array_equal(a[:, 0] + delay[a[:, 4]], a[:, 5])
        pend = a[:, 5] > r["rounds"]
        pre = int(np.argmax(pend)) if pend.any() else len(a)
        assert pre + before["pre"] == after["pre"]
        buffer += len(a) - int(pend.sum()) - pre
    assert buffer == r["buffered_end"] and all(k.max() <= 2 for k in counts.values())
