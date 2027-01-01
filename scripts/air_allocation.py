"""Offline ground truth only. No policies can read this output."""

from itertools import product
from pathlib import Path
import pandas as pd

A = "ABC"
P = "XYZ"
pri = dict(X="CBA", Y="BAC", Z="ACB")


def oracle(mu, old):
    ranks = {
        i: sorted(
            [j for j in P if mu[i + j] > 0],
            key=lambda j: (-mu[i + j] - 0.005 * (i + j in old), j),
        )
        for i in A
    }
    avail = {i: list(js) for i, js in ranks.items()}
    matched = set()
    reject = 0
    conflicts = set()
    while True:
        apply = set()
        for i in A:
            n = min(len(avail[i]), 2 - sum(x[0] == i for x in matched))
            apply.update(i + j for j in avail[i][:n])
            del avail[i][:n]
        if not apply:
            break
        matched.update(apply)
        for j in P:
            q = sorted(
                [x for x in matched if x[1] == j], key=lambda x: pri[j].index(x[0])
            )
            if len(q) > 2:
                conflicts.add(j)
            reject += max(0, len(q) - 2)
            matched.difference_update(q[2:])
    for i, j in product(A, P):
        if i + j in matched:
            assert mu[i + j] > 0
            continue
        if mu[i + j] <= 0:
            continue
        ai = [v for v in ranks[i] if i + v in matched]
        pj = [v for v in pri[j] if v + j in matched]
        assert len(ai) <= 2 and len(pj) <= 2
        willing = len(ai) < 2 or ranks[i].index(j) < ranks[i].index(ai[-1])
        accepts = len(pj) < 2 or pri[j].index(i) < pri[j].index(pj[-1])
        assert not (willing and accepts)
    return matched, reject, len(conflicts)
