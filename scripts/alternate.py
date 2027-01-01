"""Independent DA-overlap baseline, after PCOS Algorithm 4. Uses no frontier routine."""

from replay import ctrl, g
from collections import Counter


def empirical(st, box, R):
    L = {e: box[e][0] + g.K * (e in R) for e in g.E}
    U = {e: box[e][1] + g.K * (e in R) for e in g.E}
    v = {e: min(u, max(l, st[e].mean)) for e, (l, u) in box.items()}
    avail = {
        i: sorted(
            [e for e in g.buy[i] if v[e] > 0], key=lambda e: (-v[e] - g.K * (e in R), e)
        )
        for i in g.B
    }
    held = set()
    tried = set()
    while True:
        new = set()
        for i in g.B:
            k = g.C - sum(e[0] == i for e in held)
            new.update(avail[i][:k])
            del avail[i][:k]
        if not new:
            break
        held.update(new)
        tried.update(new)
        for j in g.S:
            held.difference_update(
                sorted([e for e in g.sell[j] if e in held], key=g.rank.get)[g.C :]
            )
    ans = {e for e, (l, u) in box.items() if l <= 0 < u}
    for e in tried:
        for h in g.buy[e[0]]:
            if h != e and box[h][1] > 0 and max(L[e], L[h]) <= min(U[e], U[h]):
                ans.update([e, h])
    return ans


def pack(st, rule, z, box, R, method):
    assert method == "overlap"
    active = empirical(st, box, R)
    if not active:
        raise AssertionError(
            "no disputed signs or empirical proposals while full-graph tests fail"
        )
    if rule == "RLR":
        lvl = 1 << min(st[e].can for e in active).bit_length()
        demand = {e: max(0, lvl - st[e].can) for e in active}
        return active, ctrl.pack(demand), g.T(demand), z
    assert rule == "Width"
    w = {e: box[e][1] - box[e][0] for e in active}
    m = max(w.values())
    if m == 0:
        return active, iter(()), 0, z
    used = Counter()
    sel = {}
    for e in sorted(active, key=lambda e: (-w[e], e)):
        if 2 * w[e] >= m and all(used[v] < g.Q for v in e):
            sel[e] = max(1, st[e].can)
            used.update(e)
    n = max(sel.values())
    return active, (tuple(sorted(e for e in sel if sel[e] > r)) for r in range(n)), n, z
