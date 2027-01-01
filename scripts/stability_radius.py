"""Static full-graph sensitivity. Raw intervals always precede the bonus."""

from score_pools import g, a


def wide(box, r):
    return {e: (max(-1.0, l - r), min(1.0, u + r)) for e, (l, u) in box.items()}


def scan(box, R, M):
    # A single extremal vector maximizes all willing deviations.
    x = {e: ab[int(e not in M)] for e, ab in box.items()}
    if any(x[e] <= 0 for e in M):
        return False
    key = lambda e: (-x[e] - g.K * (e in R), e)
    for e in g.E:
        if e in M or x[e] <= 0:
            continue
        i, j = e
        bs = M.intersection(g.buy[i])
        ss = M.intersection(g.sell[j])
        if len(ss) == g.C and all(g.rank[h] < g.rank[e] for h in ss):
            continue
        if len(bs) < g.C or any(key(e) < key(h) for h in bs):
            return False
    return True


def radius(box, R, M):
    if not scan(box, R, M):
        return None
    bound = [2.0, *[box[h][0] for h in M]]
    for e in set(g.E) - M:
        i, j = e
        bs = M.intersection(g.buy[i])
        ss = M.intersection(g.sell[j])
        if len(ss) == g.C and all(g.rank[h] < g.rank[e] for h in ss):
            continue
        u = box[e][1]
        if len(bs) < g.C:
            bound.append(-u)
        else:
            d = min(box[h][0] + g.K * (h in R) for h in bs) - g.K * (e in R)
            bound.append(max(-u, (d - u) / 2, d - 1))
    r = max(0.0, min(bound))
    if r > 1e-10:
        assert scan(wide(box, r - 1e-10), R, M)
    if r < 2 - 1e-10:
        assert not scan(wide(box, r + 1e-10), R, M)
    return r


def check(box, R, eps):
    ans, how = g.certify(box, R)
    if ans is not None or not eps:
        return ans, how
    ans, how = g.certify({e: a.contract(v, eps) for e, v in box.items()}, R)
    if ans is not None and a.gain(box, R, ans) <= eps:
        return ans, "approx_" + how
    return None, None
