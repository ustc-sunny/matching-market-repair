"""Offline checks on the raw monitor box. Never change a run's publication status."""

import random

from market import BONUS, da


def verify_candidate(graph, box, solution):
    """A sufficient certificate for one allocation over the supplied raw box."""
    n, b, edges = graph["buyers"], graph["quota"], graph["edges"]
    ref, chosen = set(graph["reference"]), set(solution)
    count = [0] * n
    counts = [0] * (2 * n)
    lowest = [float("inf")] * n
    worst = [-1] * (2 * n)
    arcs = [[] for _ in range(3 * n)]
    degree = [0] * (3 * n)
    for e in chosen:
        i, j, rank = edges[e][:3]
        if box[e][0] <= 0:
            return "positivity"
        count[i] += 1
        counts[j] += 1
        assert max(count[i], counts[j]) <= b
        lowest[i] = min(lowest[i], box[e][0] + BONUS * (e in ref))
        worst[j] = max(worst[j], rank)
        arcs[n + j].append(i)
        degree[i] += 1
    for e, edge in enumerate(edges):
        i, j, rank = edge[:3]
        if e in chosen or box[e][1] <= 0:
            continue
        if count[i] == b and box[e][1] + BONUS * (e in ref) < lowest[i]:
            continue
        if counts[j] < b or rank < worst[j]:
            return "blocking"
        arcs[i].append(n + j)
        degree[n + j] += 1
    queue = [i for i, d in enumerate(degree) if d == 0]
    for i in queue:
        for j in arcs[i]:
            degree[j] -= 1
            if degree[j] == 0:
                queue.append(j)
    return "accepted" if len(queue) == 3 * n else "cycle"


def compatibility(graph, box, x, y, past, truth):
    """Separate coordinate swaps from compatibility with both historical answers."""
    ref = graph["reference"]
    changed = {e for e, edge in enumerate(graph["edges"]) if edge[5]}

    def inside(v):
        return all(-1 <= lo <= z <= hi <= 1 for (lo, hi), z in zip(box, v, strict=True))

    def splice(u, source):
        return [source[i] if i in changed else v for i, v in enumerate(u)]

    assert inside(x) and inside(y) and da(graph, past, []) == ref
    assert all(past[i] == truth[i] for i in range(len(box)) if i not in changed)
    left, right = da(graph, x, ref), da(graph, y, ref)
    assert left != right
    z, w = da(graph, splice(y, x), ref), da(graph, splice(x, y), ref)
    p, q = splice(x, past), splice(y, past)
    s, t = splice(x, truth), splice(y, truth)
    old_ok = da(graph, p, []) == da(graph, q, []) == ref
    renewal_ok = da(graph, p, ref) == da(graph, q, ref) == da(graph, past, ref)
    in_box = inside(s) and inside(t)
    split = in_box and da(graph, s, ref) != da(graph, t, ref)
    return dict(vary_unchanged=left != z or w != right, vary_changed=left != w or z != right,
                old_ok=old_ok, renewal_ok=renewal_ok, in_box=in_box, split=split,
                strong=old_ok and renewal_ok and split)


def diagnose(graph, box, past, truth):
    """A finite search can establish ambiguity, never uniqueness by exhaustion."""
    ref = graph["reference"]
    mid = [(lo + hi) / 2 for lo, hi in box]
    candidate = da(graph, mid, ref)
    reason = verify_candidate(graph, box, candidate)
    low = [lo for lo, hi in box]
    left = da(graph, low, ref)

    def attempts():
        yield "upper", [hi for lo, hi in box]
        yield "mid", mid
        yield "clipped_means", [min(hi, max(lo, v)) for (lo, hi), v in zip(box, truth)]
        for k in range(8):
            rng = random.Random(981 + k)
            yield f"corner_{k}", [pair[rng.randrange(2)] for pair in box]

    result = dict(midpoint=candidate, candidate_exit=reason,
                  uncertainty_class="candidate" if reason == "accepted" else "unknown")
    for mode, other in attempts():
        right = da(graph, other, ref)
        if left != right:
            assert reason != "accepted"
            return dict(result, uncertainty_class="ambiguous", mode=mode,
                        vectors=[low, other], orders=[left, right],
                        **compatibility(graph, box, low, other, past, truth))
    return result
