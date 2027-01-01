"""Serial selection for a common provider ranking."""

from replay import g, ctrl
import frontier


def boundary(box, R):
    """Return (first unresolved buyer's uncertain offers, None), else (empty, serial allocation)."""
    left = dict.fromkeys(g.S, g.C)
    orders = set()
    for i in g.B:
        cand = [e for e in g.buy[i] if left[e[1]] and box[e][1] > 0]
        L = {e: box[e][0] + g.K * (e in R) for e in cand}
        U = {e: box[e][1] + g.K * (e in R) for e in cand}
        must = {
            e
            for e in cand
            if box[e][0] > 0 and sum(U[h] >= L[e] for h in cand if h != e) < g.C
        }
        maybe = {
            e
            for e in cand
            if sum(box[h][0] > 0 and L[h] > U[e] for h in cand if h != e) < g.C
        }
        assert must <= maybe and len(must) <= g.C
        if maybe != must:
            return maybe - must, None
        for e in must:
            left[e[1]] -= 1
        orders.update(must)
    return set(), frozenset(orders)


def exhaustive(box, R):
    """Independent audit: compute best/worst rank by moving each candidate against the rest."""
    order = set()
    for i in g.B:
        avail = [e for e in g.buy[i] if sum(t[1] == e[1] for t in order) < g.C]
        unstable = set()
        certain = set()
        for e in avail:
            wins = []
            for fav in (0, 1):

                def sortkey(h):
                    score = box[h][fav if e == h else 1 - fav]
                    return -(score + g.K * (h in R)), int((e == h) != bool(fav)), h

                valid = [h for h in avail if box[h][fav if e == h else 1 - fav] > 0]
                wins.append(e in sorted(valid, key=sortkey)[: g.C])
            if wins[0]:
                certain.add(e)
            if wins[0] != wins[1]:
                unstable.add(e)
        if unstable:
            return unstable, None
        order.update(certain)
    return set(), frozenset(order)


def point(mu, R):
    cap = dict.fromkeys(g.S, g.C)
    orders = set()
    for i in g.B:
        avail = [e for e in g.buy[i] if cap[e[1]] and mu[e] > 0]
        for e in sorted(avail, key=lambda e: (-mu[e] - g.K * (e in R), e))[: g.C]:
            orders.add(e)
            cap[e[1]] -= 1
    return frozenset(orders)


def make_pack(note):
    def pack(st, rule, z, box, R, method):
        assert method == "priority" and rule == "RLR"
        active, fixed = boundary(box, R)
        if fixed is not None:
            # Does not change the stopping rule if default checks are more conservative.
            active = frontier.frontier(box, R)
            note["fallback"] += 1
        assert active
        level = 1 << min(st[e].can for e in active).bit_length()
        demand = {e: max(0, level - st[e].can) for e in active}
        return active, ctrl.pack(demand), g.T(demand), z

    return pack
