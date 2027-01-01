"""Grid empirical-Bernstein CS, exact predicate maintenance, optional robust epsilon output."""

import math
from dataclasses import dataclass
import replay
from replay import g, ctrl

BASE = ctrl.Edge
GRID = (0.999, 0.99, 0.97, 0.9, 0.75) + tuple(2.0**-i for i in range(1, 12))
G = 2
MAX_TRIALS = 900000
DELTA = 0.01


def configure():
    global lines
    h = math.log(2 * len(g.E) * G * len(GRID) / DELTA)
    lines = [(h / l, (-math.log1p(-l) - l) / l) for l in GRID]
    assert all(a < c and b > d for (a, b), (c, d) in zip(lines, lines[1:]))
    ctrl.Edge = GridEdge


@dataclass
class GridEdge(BASE):
    variation: float = 0.0
    ix: int = 0

    def observe(self, n, y):
        assert self.pre + 1 == n and n <= MAX_TRIALS and -1 <= y <= 1
        self.pre = n
        d = y - self.mean
        self.variation += d * d * 0.25
        self.mean += d / n
        self.m2 += d * (y - self.mean)
        v = self.variation
        j = self.ix
        a, b = lines[j]
        val = a + b * v
        while j + 1 < len(lines):
            a, b = lines[j + 1]
            nxt = a + b * v
            if nxt >= val:
                break
            j += 1
            val = nxt
        self.ix = j
        r = 2 * val / n
        self.raw = max(-1.0, self.mean - r), min(1.0, self.mean + r)
        self.mon = self.shrink(self.mon)
        GridEdge.last = self

    def commit(self):
        super().commit()
        GridEdge.last = None


def gain(box, R, M):
    """Worst positive gain of a willing absent pair. Require individually acceptable holdings."""
    if any(box[e][0] <= 0 for e in M):
        return math.inf
    threshold = {}
    for i in g.B:
        held = [e for e in g.buy[i] if e in M]
        assert len(held) <= g.C
        threshold[i] = (
            0 if len(held) < g.C else min(box[e][0] + g.K * (e in R) for e in held)
        )
    cutoff = {}
    for j in g.S:
        held = [e for e in g.sell[j] if e in M]
        assert len(held) <= g.C
        cutoff[j] = math.inf if len(held) < g.C else max(g.rank[e] for e in held)
    return max(
        [0.0]
        + [
            box[e][1] + g.K * (e in R) - threshold[e[0]]
            for e in g.E
            if e not in M and box[e][1] > 0 and g.rank[e] < cutoff[e[1]]
        ]
    )


def contract(ab, eps):
    a, b = ab
    return a, max(a, b - eps)


class Index:
    """At most one changed pair per logical prefix. No caching across sessions or views."""

    def __init__(self, R, eps, fast, shadow):
        self.R = R
        self.eps = eps
        self.fast = fast
        self.shadow = shadow
        self.add = {e: g.K * (e in R) for e in g.E}
        self.prev = None
        self.calls = 0
        self.full = 0

    def changed(self, e, new):
        a, b = self.prev[e]
        c, d = new
        if a == c and b == d:
            return False
        if (a > 0) != (c > 0) or (b > 0) != (d > 0):
            return True
        s = self.add[e]
        a += s
        b += s
        c += s
        d += s
        for h in g.buy[e[0]]:
            if h == e:
                continue
            x, y = self.prev[h]
            t = self.add[h]
            if (b >= x + t) != (d >= x + t) or (y + t >= a) != (y + t >= c):
                return True
        return False

    def solve(self, box, e):
        self.calls += 1
        if not self.fast or e is None or self.prev is None:
            self.prev = (
                box
                if not self.eps
                else {h: contract(ab, self.eps) for h, ab in box.items()}
            )
            dirty = True
        else:
            new = contract(box[e], self.eps) if self.eps else box[e]
            dirty = self.changed(e, new)
            self.prev[e] = new
        if dirty:
            self.result = g.certify(self.prev, self.R)
            self.full += 1
        if self.shadow:
            want = (
                box
                if not self.eps
                else {h: contract(ab, self.eps) for h, ab in box.items()}
            )
            assert self.prev == want
            assert self.result == g.certify(want, self.R), (self.result, want)
        return self.result


class Session:
    def __init__(self, st, R, eps, fast, shadow=False):
        GridEdge.last = None
        self.idmap = {id(a): e for e, a in st.items()}
        self.R = R
        self.eps = eps
        self.base = Index(R, 0.0, fast, shadow)
        self.relax = Index(R, eps, fast, shadow)
        self.bound = None
        self.planbase = Index(R, 0.0, False, False)
        self.planrelax = Index(R, eps, False, False)
        self.entry = True

    def __call__(self, box, R, mode):
        assert R == self.R and mode == "all"
        e = None if GridEdge.last is None else self.idmap[id(GridEdge.last)]
        # Event loop: first check always plan, second at entry is monitor if enabled.
        # After entry, commit clears last; observe sets it. A planner check must not
        # overwrite the incremental monitor, even when the two boxes are equal.
        if self.entry or (e is None and (not self.monitored or self.base.calls > 0)):
            base, relax = self.planbase, self.planrelax
        else:
            base, relax = self.base, self.relax
        self.entry = False
        a, why = base.solve(box, e)
        if a is not None or not self.eps:
            return a, why
        b, how = relax.solve(box, e)
        if b is not None:
            value = gain(box, R, b)
            if value <= self.eps:
                self.bound = value
                return b, "approx_" + how
        return None, None


def execute(cp, ref, draw, policy, eps, fast=True, H=300000, shadow=False):
    # Keep the original event loop and timing boundaries. Pass an adapter only to replay.execute.
    import types

    scope = dict(vars(replay))
    check = Session(cp[0], ref, eps, fast, shadow)
    check.monitored = policy.endswith("-P")

    class Proxy:
        certify = staticmethod(check)

        def __getattr__(self, name):
            return getattr(g, name)

    scope["g"] = Proxy()
    f = replay.execute
    run = types.FunctionType(
        f.__code__, scope, f.__name__, f.__defaults__, f.__closure__
    )
    rec, z = run(cp, ref, draw, policy, H=H)
    r = rec["run"]
    assert r["checks"] == check.base.calls + check.planbase.calls
    r.update(
        epsilon=eps,
        incremental=fast,
        full_calls=check.base.full + check.planbase.full,
        relaxed_calls=check.relax.calls + check.planrelax.calls,
        relaxed_full=check.relax.full + check.planrelax.full,
        upper_block=check.bound,
    )
    return rec, z
