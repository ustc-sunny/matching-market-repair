"""Offer screening at the first unresolved proposal round."""

from collections import Counter
import adaptive as a
from replay import g, ctrl, sha, freeze
import replay


def frontier(box, R):
    L = {e: box[e][0] + g.K * (e in R) for e in g.E}
    U = {e: box[e][1] + g.K * (e in R) for e in g.E}
    todo = {i: [e for e in g.buy[i] if box[e][1] > 0] for i in g.B}
    held = set()
    while True:
        new = set()
        active = set()
        for i in g.B:
            f = g.C - sum(e[0] == i for e in held)
            if not f or not todo[i]:
                continue
            A = todo[i]
            must = {
                e
                for e in A
                if box[e][0] > 0 and sum(U[h] >= L[e] for h in A if h != e) < f
            }
            could = {
                e
                for e in A
                if sum(box[h][0] > 0 and L[h] > U[e] for h in A if h != e) < f
            }
            assert must <= could and len(must) <= min(f, len(A))
            if len(must) < min(f, len(A)):
                assert could - must
                active.update(could - must)
            else:
                new.update(must)
                todo[i] = [e for e in A if e not in must]
        if active:
            return active
        if not new:
            return set()
        held.update(new)
        for j in g.S:
            held.difference_update(
                sorted([e for e in held if e[1] == j], key=g.rank.get)[g.C :]
            )


def planned(R):
    def phase(st, rule, z):
        box = {e: k.plan for e, k in st.items()}
        active = frontier(box, R)
        assert active and g.certify(box, R)[0] is None
        if rule == "RLR":
            level = 1 << min(st[e].can for e in active).bit_length()
            demand = {e: max(0, level - st[e].can) for e in active}
            return ctrl.pack(demand), g.T(demand), z
        assert rule == "Width"
        widths = {e: box[e][1] - box[e][0] for e in active}
        mx = max(widths.values())
        if not mx:
            return iter(()), 0, z
        used = Counter()
        chosen = {}
        for e in sorted(active, key=lambda e: (-widths[e], e)):
            if widths[e] >= mx / 2 and all(used[v] < g.Q for v in e):
                chosen[e] = max(1, st[e].can)
                used.update(e)
        n = max(chosen.values())
        return (
            (tuple(sorted(e for e, x in chosen.items() if x > k)) for k in range(n)),
            n,
            z,
        )

    return phase


base_execute = a.execute


def select(cp, ref, *args, **kwargs):
    ctrl.phase = planned(ref)
    try:
        return base_execute(cp, ref, *args, **kwargs)
    finally:
        ctrl.phase = g.phase
