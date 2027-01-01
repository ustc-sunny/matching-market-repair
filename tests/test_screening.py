"""Exhaustive small proposal sets and random shrinking interval checks."""

import itertools, math, random, unittest
from collections import Counter
from frontier import g, frontier
from launch_budget import empirical_da
from priority import boundary, point, exhaustive


def sets(A, f, B, R):
    A = {e for e in A if B[e][1] > 0}
    lo = {e: B[e][0] + g.K * (e in R) for e in A}
    hi = {e: B[e][1] + g.K * (e in R) for e in A}
    D = {e for e in A if B[e][0] > 0 and sum(hi[h] >= lo[e] for h in A - {e}) < f}
    P = {e for e in A if sum(B[h][0] > 0 and lo[h] > hi[e] for h in A - {e}) < f}
    return D, P, A


def true_batch(A, f, v, R):
    return set(
        sorted([e for e in A if v[e] > 0], key=lambda e: (-v[e] - g.K * (e in R), e))[
            :f
        ]
    )


def margin(e, S, Z, v, R):
    w = lambda h: v[h] + g.K * (h in R)
    if v[e] <= 0:
        return -v[e]
    if e in S:
        return min([v[e]] + [(w(e) - w(h) if v[h] > 0 else -v[h]) for h in Z - S])
    return min([min(v[h], w(h) - w(e)) for h in Z & S], default=math.inf)


def inspect_local(A, f, B, R, v, Z0=None):
    S = true_batch(A, f, v, R)
    D, P, A1 = sets(A, f, B, R)
    assert D <= S <= P
    Z = P - D
    assert (len(D) == min(f, len(A1))) == (not Z)
    if Z0 is None:
        Z0 = Z
    assert Z <= Z0
    for e in Z:
        delta = margin(e, S, Z0, v, R)
        assert delta != math.inf
        assert delta <= 0 or 3 * max(B[h][1] - B[h][0] for h in Z) >= delta - 1e-12
    return Z


def check_trace(box0, R, v, boxes):
    todo = {i: set(g.buy[i]) for i in g.B}
    held = set()
    steps = []
    reject = Counter()
    while True:
        new = set()
        state = {}
        for i in g.B:
            f = g.C - sum(e[0] == i for e in held)
            if not f or not todo[i]:
                continue
            A = todo[i].copy()
            S = true_batch(A, f, v, R)
            state[i] = (A, f, inspect_local(A, f, box0, R, v))
            new |= S
            todo[i] -= S
        steps.append((state, reject.copy()))
        if not new:
            break
        held |= new
        for j in g.S:
            for e in sorted([h for h in held if h[1] == j], key=g.rank.get)[g.C :]:
                reject[e[0]] += 1
                held.remove(e)
    last = -1
    prev = set()
    seen = set()
    times = {}
    out = []
    for B in boxes:
        for k, (q, c) in enumerate(steps):
            active = set()
            for i, (A, f, z) in q.items():
                active.update(inspect_local(A, f, B, R, v, z))
            if active:
                break
        assert active == frontier(B, R)
        assert k >= last and (k != last or active <= prev)
        if not active:
            assert g.certify(B, R, "proposal")[0] == held
            break
        for e in active:
            if e in seen - prev:
                assert c[e[0]] > times[e]
            times[e] = c[e[0]]
        out.append((k + 1, " ".join(sorted(active)), sum(c.values())))
        seen.update(active)
        prev = active
        last = k
    return held, out


def unit():
    random.seed(9167)
    vals = [-0.25, -0.0625, 0.0, 0.0625, 0.125, 0.25, 0.375]
    g.setup(["AX", "AY", "AZ"], {j: "A" for j in "XYZ"}, cap=2, bonus=0.125)
    count = 0
    # complete enumeration for three raw values, all intervals over that grid and all endpoint/interior truths
    points = [-0.125, 0.0, 0.125, 0.25]
    trip = [(l, u, x) for l in points for u in points for x in points if l <= x <= u]
    for t in itertools.product(trip, repeat=3):
        b = {e: z[:2] for e, z in zip(g.E, t)}
        v = {e: z[2] for e, z in zip(g.E, t)}
        for R in [set(), {"AX"}, {"AX", "AY"}]:
            for f in [1, 2, 3]:
                inspect_local(set(g.E), f, b, R, v)
                count += 1
    print("finite local batch tests PASS", count)
    for i in range(3200):
        cap = i % 2 + 1
        g.setup(
            [a + b for a in "ABC" for b in "WXYZ"],
            {j: random.sample("ABC", 3) for j in "WXYZ"},
            cap=cap,
            bonus=0.125,
        )
        R = {"AW", "BX", "CY"}
        if cap == 2:
            R.update({"AX", "BY", "CZ"})
        truth = {e: random.choice(vals) for e in g.E}
        B = {e: (-0.25, 0.375) for e in g.E}
        boxes = [B.copy()]
        for e in random.sample(g.E, len(g.E)):
            B[e] = truth[e], truth[e]
            boxes.append(B.copy())
        check_trace(boxes[0], R, truth, boxes)
    print("random nested markets PASS 3200")


def tests():
    tests = 0
    rng = random.Random(51863)
    for size in [1, 2]:
        for cap in [1, 2]:
            Pairs = [i + j for i in "ABC" for j in "ab"[:size]]
            g.setup(Pairs, {j: "ABC" for j in "ab"[:size]}, cap=cap, q=2, bonus=0.005)
            for n in range(300):
                base = {e: rng.choice([-0.01, 0.002, 0.2, 0.3]) for e in g.E}
                R = point(base, frozenset())
                box = {
                    e: tuple(
                        sorted(
                            rng.choices(
                                [-0.02, 0.0, 0.001, 0.006, 0.011, 0.05, 0.2, 0.3], k=2
                            )
                        )
                    )
                    for e in g.E
                }
                A, M = boundary(box, R)
                assert (A, M) == exhaustive(box, R)
                ans = []
                for draws in itertools.product(*(set(v) for v in box.values())):
                    u = dict(zip(g.E, draws))
                    y = empirical_da(u, R)
                    assert y == point(u, R)
                    if M is not None:
                        assert M == y
                    ans.append(y)
                    tests += 1
                if A:
                    buyer = min(e[0] for e in A)
                    assert all(e[0] == buyer for e in A)
                    for i in g.B:
                        q = [set(e for e in x if e[0] == i) for x in ans]
                        if i < buyer:
                            assert all(p == q[0] for p in q)
                        if i == buyer:
                            assert set.union(*q) - set.intersection(*q) <= A
    print(
        "PASS 1200 small common-priority boxes and",
        tests,
        "endpoint assignments incl ties",
    )


class ScreeningTests(unittest.TestCase):
    def test_screen(self):
        unit()

    def test_priority(self):
        tests()
