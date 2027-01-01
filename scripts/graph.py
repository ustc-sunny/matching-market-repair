"""Generalize audited 3x3 control loop to a sparse graph. One graph per independent process."""

from pathlib import Path
import sys, math, itertools, hashlib
from collections import Counter
from functools import lru_cache
import networkx as nx
import numpy as np
import repair as ctrl
from prepare import sha

UNIT3 = ctrl.E
uniform_choice = ctrl.choice


def setup(edges, pri, q=2, cap=2, bonus=0.005):
    global E, B, S, V, rank, Q, C, K, buy, sell, incident
    E = tuple(sorted(edges))
    B = tuple(sorted(set(e[0] for e in E)))
    S = tuple(sorted(set(e[1] for e in E)))
    V = B + S
    assert set(B).isdisjoint(S) and len(E) == len(set(E)) and q >= 1 and cap >= 1
    rank = {e: pri[e[1]].index(e[0]) for e in E}
    Q = q
    C = cap
    K = bonus
    buy = {i: tuple(e for e in E if e[0] == i) for i in B}
    sell = {j: tuple(e for e in E if e[1] == j) for j in S}
    incident = buy | sell
    ctrl.B = B
    ctrl.S = S
    ctrl.V = V
    ctrl.E = E
    ctrl.rank = rank
    ctrl.A = math.log(4 * len(E) * 900000**2 / 0.01)
    ctrl.phase = phase
    ctrl.T = T
    ctrl.choice = uniform_choice if E == UNIT3 and Q == 2 else flow
    ctrl.choice.cache_clear()


def robo(**kw):
    setup(UNIT3, dict(X="CBA", Y="BAC", Z="ACB"), **kw)


def droid(**kw):
    import pandas as pd

    p = Path("store/derived/reserve_audit/candidate.csv")
    assert sha(p) == "a969a88768bc7171c1c525e227dc0d7d5617746c6b9c38315bed7ac9d37fbd6c"
    f = pd.read_csv(p)
    f = f[f.role == "provider"]
    buyers = dict(zip(sorted(set(f.task)), "ABCD"))
    sellers = dict(zip(sorted(set(f.lab)), "abcdefghijkl"))
    assert len(buyers) == 4 and len(sellers) == 12
    setup(
        {buyers[t] + sellers[j] for t, j in zip(f.task, f.lab)},
        {v: "ABCD" for v in sellers.values()},
        **kw,
    )
    assert len(E) == 23
    return buyers, sellers


def T(D):
    return max(
        [0, *D.values()]
        + [(sum(D.get(e, 0) for e in incident[v]) + Q - 1) // Q for v in V]
    )


@lru_cache(8192)
def flow(allowed, forced, low, high):
    # Bipartite integral circulation with lower bounds. No certificate or score caching.
    g = nx.DiGraph()
    dem = Counter()

    def arc(u, v, l, h):
        assert 0 <= l <= h
        g.add_edge(u, v, capacity=h - l)
        dem[u] += l
        dem[v] -= l

    for v, l, h in zip(V, low, high):
        assert h <= Q
        if v in B:
            arc("src", v, l, h)
        else:
            arc(v, "dst", l, h)
    for e in allowed:
        arc(e[0], e[1], int(e in forced), 1)
    arc("dst", "src", 0, len(allowed))
    for v in g:
        g.nodes[v]["demand"] = dem[v]
    _, f = nx.network_simplex(g)
    ans = tuple(e for e in allowed if e in forced or f[e[0]][e[1]])
    a = Counter("".join(ans))
    assert all(l <= a[v] <= h for v, l, h in zip(V, low, high))
    return ans


def phase(st, rule, z):
    if rule == "RLR":
        while all(s.can >= z for s in st.values()):
            z *= 2
        D = {e: max(0, z - st[e].can) for e in E}
        return ctrl.pack(D), T(D), 2 * z
    assert rule == "Width"
    w = {e: a.plan[1] - a.plan[0] for e, a in st.items()}
    mx = max(w.values())
    if not mx:
        return iter(()), 0, z
    used = Counter()
    chosen = {}
    for e in sorted(E, key=lambda e: (-w[e], e)):
        if w[e] >= mx / 2 and all(used[v] < Q for v in e):
            chosen[e] = max(1, st[e].can)
            used.update(e)
    n = max(chosen.values())
    return (
        (tuple(sorted(e for e, x in chosen.items() if x > k)) for k in range(n)),
        n,
        z,
    )


def renewal(box, R, L, U):
    if not R or any(box[e][0] <= 0 for e in R):
        return None
    g = {v: [] for v in V}
    held = {i: [] for i in B}
    for e in R:
        g[e[1]].append(e[0])
        held[e[0]].append(e)
    for e in E:
        if e in R or box[e][1] <= 0:
            continue
        i, j = e
        if len(held[i]) == C and U[e] < min(L[h] for h in held[i]):
            continue
        if len(g[j]) < C or any(rank[e] < rank[k + j] for k in g[j]):
            return None
        g[i].append(j)
    color = {}

    def visit(v):
        if v in color:
            return color[v] == 2
        color[v] = 1
        if not all(visit(w) for w in g[v]):
            return False
        color[v] = 2
        return True

    return R if all(visit(v) for v in V) else None


def locks(box, L, U):
    left = list(E)
    cap = dict.fromkeys(V, C)
    fixed = set()
    while left:
        active = {e[0] for e in left if box[e][1] > 0}
        left = [e for e in left if e[0] in active]
        if not left:
            break
        for e in left:
            if box[e][0] <= 0:
                continue
            i, j = e
            if sum(h[1] == j and rank[h] < rank[e] for h in left) >= cap[j]:
                continue
            if sum(h[0] == i and h != e and U[h] >= L[e] for h in left) >= cap[i]:
                continue
            fixed.add(e)
            cap[i] -= 1
            cap[j] -= 1
            left = [h for h in left if h != e and cap[h[0]] and cap[h[1]]]
            break
        else:
            return None
    return frozenset(fixed)


def proposals(box, L, U):
    todo = {i: [e for e in buy[i] if box[e][1] > 0] for i in B}
    held = set()
    while True:
        offered = set()
        for i in B:
            n = C - sum(e[0] == i for e in held)
            if not n or not todo[i]:
                continue
            cand = sorted(
                [e for e in todo[i] if sum(box[e]) > 0], key=lambda e: (-L[e] - U[e], e)
            )[:n]
            if not cand or any(box[e][0] <= 0 for e in cand):
                return None
            rest = [e for e in todo[i] if e not in cand]
            if rest and (
                len(cand) < n or min(L[e] for e in cand) <= max(U[e] for e in rest)
            ):
                return None
            offered.update(cand)
            todo[i] = rest
        if not offered:
            return frozenset(held)
        held.update(offered)
        for j in S:
            ordered = sorted((e for e in held if e[1] == j), key=rank.get)
            held.difference_update(ordered[C:])


def certify(box, R, mode="all"):
    L = {e: box[e][0] + K * (e in R) for e in E}
    U = {e: box[e][1] + K * (e in R) for e in E}
    if mode == "all":
        out = renewal(box, R, L, U)
        if out is not None:
            return out, "renew"
    if mode in ["all", "no_renew"]:
        out = locks(box, L, U)
        if out is not None:
            return out, "lock"
    if mode == "rank":
        if any(l <= 0 < u for l, u in box.values()):
            return None, None
        for i in B:
            cand = sorted([e for e in buy[i] if box[e][0] > 0], key=lambda e: -L[e])
            if any(L[a] <= U[b] for a, b in zip(cand, cand[1:])):
                return None, None
    else:
        assert mode in ["all", "no_renew", "proposal"]
    out = proposals(box, L, U)
    return out, ("rank" if mode == "rank" else "propose") if out is not None else None
