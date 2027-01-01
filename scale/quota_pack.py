"""Exact two-sided quota packing.

All counts are integers. Each buyer and provider may issue at most two
trials per slot. A pair may issue at most one. Edge IDs are two Unicode
code points, buyer first. Left and right vertex namespaces are distinct.
"""

from collections import Counter
from math import gcd
from operator import index

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow


def _items(demand):
    out = []
    for e, count in sorted(demand.items()):
        n = index(count)
        if not isinstance(e, str) or len(e) != 2 or n < 0:
            raise ValueError("expected a two-character pair and nonnegative count")
        if n:
            out.append((e, n))
    return tuple(out)


def _loads(items):
    left, right = Counter(), Counter()
    for (i, j), n in items:
        left[i] += n
        right[j] += n
    return left, right


def _length(items):
    if not items:
        return 0
    left, right = _loads(items)
    return max(
        max(n for e, n in items),
        (max(left.values()) + 1) // 2,
        (max(right.values()) + 1) // 2,
    )


def length(demand):
    return _length(_items(demand))


def _bisect(items, t):
    """Round a circulation scaled by floor(t/2)/t using integer arithmetic.

    Every arc gets its floor or ceiling, including the arcs measuring
    vertex loads. The complementary block therefore has the same property.
    Both blocks obey the quota inequalities for their respective lengths.
    """
    left, right = _loads(items)
    # 0 = super-source, 1 = source, then buyers, providers, sink, super-sink.
    buyers = {i: k for k, i in enumerate(left, 2)}
    providers = {j: k for k, j in enumerate(right, 2 + len(left))}
    sink = 2 + len(left) + len(right)
    target = sink + 1
    h = t // 2
    balance = [0] * (target + 1)
    rows, cols, caps = [], [], []

    def add(i, j, capacity):
        rows.append(i)
        cols.append(j)
        caps.append(capacity)

    def arc(i, j, n):
        base, rem = divmod(n * h, t)
        balance[i] -= base
        balance[j] += base
        if rem:
            add(i, j, 1)
        return base

    # Keep fractional pair arcs first for extracting the residual flows.
    first, fractional = [], []
    for k, ((i, j), n) in enumerate(items):
        first.append(arc(buyers[i], providers[j], n))
        if len(rows) > len(fractional):
            fractional.append(k)
    for i, n in left.items():
        arc(1, buyers[i], n)
    for j, n in right.items():
        arc(providers[j], sink, n)
    arc(sink, 1, sum(left.values()))

    required = 0
    for v, excess in enumerate(balance):
        if excess > 0:
            add(0, v, excess)
            required += excess
        elif excess < 0:
            add(v, target, -excess)
    if required:
        net = csr_matrix(
            (np.asarray(caps, dtype=np.int32), (rows, cols)),
            shape=(target + 1, target + 1),
        )
        net.sort_indices()
        result = maximum_flow(net, 0, target, method="dinic")
        # Fractional scaled circulation proves feasibility. Integrality of
        # max flow then gives an integer solution of the required value.
        assert result.flow_value == required
        m = len(fractional)
        if m:
            values = np.asarray(result.flow[rows[:m], cols[:m]]).ravel()
            for k, bit in zip(fractional, values, strict=True):
                first[k] += int(bit)
    a, b = [], []
    for (e, n), x in zip(items, first, strict=True):
        assert 0 <= x <= h and 0 <= n - x <= t - h
        if x:
            a.append((e, x))
        if x < n:
            b.append((e, n - x))
    return tuple(a), tuple(b)


def _emit(items, t):
    # The parent duration is tight, so each child duration is tight too.
    if t == 1:
        yield tuple(e for e, n in items)
        return
    factor = t
    for _, n in items:
        factor = gcd(factor, n)
        if factor == 1:
            break
    if factor > 1:
        # Solve one identical block, then stream repeats of immutable slots.
        reduced = tuple((e, n // factor) for e, n in items)
        block = tuple(_emit(reduced, t // factor))
        for _ in range(factor):
            yield from block
        return
    a, b = _bisect(items, t)
    yield from _emit(a, t // 2)
    yield from _emit(b, t - t // 2)


def slots(demand):
    """Yield sorted launch tuples in exactly length(demand) slots."""
    items = _items(demand)
    if items:
        yield from _emit(items, _length(items))


def unit():
    """Independently check all slot loads."""
    from itertools import product
    from random import Random

    rng = Random(57204)
    cases = [
        {},
        {"Aa": 0},
        {"Aa": 1},
        {"Aa": 128},
        {"Aa": 7, "Ab": 5, "Ac": 3, "Ba": 2, "Ca": 6},
        {"Aa": 1024, "Ab": 512, "Ac": 256, "Ad": 512},
        {"甲甲": 3, "甲乙": 2, "乙甲": 4, "甲丙": 2, "乙丙": 1},
    ]
    cases.extend(
        dict(zip(("Aa", "Ab", "Ac", "Ba", "Ca"), counts))
        for counts in product(range(4), repeat=5)
    )
    for _ in range(150):
        b, p = rng.randrange(1, 11), rng.randrange(1, 15)
        cases.append(
            {
                chr(0x4000 + i) + chr(0x7000 + j): rng.randrange(33)
                for i in range(b)
                for j in range(p)
                if rng.random() < 0.4
            }
        )
    for demand in cases:
        q = list(slots(demand))
        assert q == list(slots(dict(reversed(list(demand.items())))))
        assert len(q) == length(demand)
        for group in q:
            assert group and tuple(sorted(set(group))) == group
            for side in (0, 1):
                assert max(Counter(e[side] for e in group).values()) <= 2
        assert Counter(e for group in q for e in group) == +Counter(demand)
        if q:
            limit = len(q) - 1
            assert max(demand.values()) > limit or any(
                sum(n for e, n in demand.items() if e[s] == v) > 2 * limit
                for s in (0, 1)
                for v in {e[s] for e in demand}
            )
    print("PASS shortest quota schedules", len(cases), flush=True)


if __name__ == "__main__":
    unit()
