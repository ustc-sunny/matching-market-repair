"""Compare fixed top-ups to certification at matched launch ceilings."""

import collections, heapq
from score_pools import H, g, ctrl
from checkpoint import loadcp

LIMITS = (1, 5, 10, 30, 100, 1000)
POLICIES = ("RLR-P", "Width-P")
EMPIRICAL = "empirical"


def empirical_da(mu, ref):
    """Rank observed raw means. DO NOT clip them to confidence intervals."""
    orders = set()
    ls = {
        i: sorted(
            [e for e in g.buy[i] if mu[e] > 0],
            key=lambda e: (-mu[e] - g.K * (e in ref), e),
        )
        for i in g.B
    }
    while True:
        before = len(orders)
        for i in g.B:
            n = g.C - sum(e[0] == i for e in orders)
            orders.update(ls[i][:n])
            del ls[i][:n]
        if len(orders) == before:
            return orders
        for j in g.S:
            held = [e for e in orders if e[1] == j]
            orders.difference_update(sorted(held, key=g.rank.get)[g.C :])


def outcome(answer, pub, ready, cost, mechanism):
    assert (pub is None) == (answer is None)
    assert pub is None or 0 <= pub <= H
    assert ready is None or (pub is not None and pub <= ready <= H)
    return dict(
        answer=None if answer is None else sorted(answer),
        pub=pub,
        drain=ready,
        cost=cost,
        mechanism=mechanism,
    )


def fixed(cp, ref, draw, demand, schedules):
    """Uniform top-up. Pack to quota, then wait for the last issued result."""
    st, offset = cp
    key = tuple(demand[e] for e in g.E)
    if key not in schedules:
        seq = tuple(ctrl.pack(demand))
        assert len(seq) == g.T(demand) <= H
        check = collections.Counter()
        for batch in seq:
            assert len(set(batch)) == len(batch)
            assert max(collections.Counter("".join(batch)).values(), default=0) <= g.Q
            check.update(batch)
        assert all(check[e] == demand[e] for e in g.E)
        schedules[key] = seq
    seq = schedules[key]
    n = {e: st[e].pre for e in g.E}
    mu = {e: st[e].mean for e in g.E}
    end = cost = 0
    for t, batch in enumerate(seq, 1):
        for e in batch:
            n[e] += 1
            _, (score, delay) = draw(e, st[e].version, n[e] + offset[e])
            end = max(end, t + delay)
            mu[e] += (score - mu[e]) / n[e]
            cost += 1
    assert cost == sum(demand.values()) and min(n.values()) > 0
    if end > H:
        return outcome(None, None, None, cost, "fixed_open")
    return outcome(empirical_da(mu, ref), end, end, cost, "fixed_drained")


def truncated(rec, z, ref, limit, draw):
    """Reserve exactly the first limit launches, including part of a tied batch.

    The omitted suffix can first change a return at time t_cut (zero delay).
    Up to t_cut-1 all events are identical to the audited trace. If that trace
    launched beyond the limit, it necessarily had not yet published. Commits of
    earlier full phases affect plan only. At and after t_cut only monitor
    transitions can publish, since no truncated phase may be committed.
    """
    r = rec["run"]
    if len(z) <= limit:
        # Includes administrative caps. Never infer a hit from the final box.
        return outcome(r["orders"], r["pub"], r["ready"], len(z), "audited_full")
    t_cut = int(z[limit, 0])
    assert 1 <= t_cut <= H and (r["pub"] is None or r["pub"] >= t_cut)
    st, offset = loadcp({"after": rec["before"]})
    prefix = z[:limit]
    # Directly restore the observed stream before the first omitted launch.
    # Earlier monitor calls failed on the original audited path. Earlier commits
    # leave GridEdge.mon, variation, ix, mean, pre and m2 unchanged.
    q = []
    end = 0
    for t, idx, ver, pos, bid, due in prefix.tolist():
        e = g.E[idx]
        s = st[e]
        s.issued += 1
        assert pos == offset[e] + s.issued and ver == s.version
        batch, (y, delay) = draw(e, ver, pos)
        assert batch == bid and due == t + delay
        end = max(end, due)
        if due < t_cut and s.issued == s.pre + 1:
            s.observe(s.issued, y)
        else:
            # A later, shorter job can already be in the old reorder buffer.
            # Such an item cannot advance the prefix before the missing gap.
            q.append((due, e, s.issued, y))
    assert g.certify({e: s.mon for e, s in st.items()}, ref)[0] is None
    buffers = {e: {} for e in g.E}
    heapq.heapify(q)
    while q:
        t, e, k, y = heapq.heappop(q)
        if t > H:
            break
        buffers[e][k] = y
        s = st[e]
        while s.pre + 1 in buffers[e]:
            assert t >= t_cut
            n = s.pre + 1
            s.observe(n, buffers[e].pop(n))
            order, proof = g.certify({h: edge.mon for h, edge in st.items()}, ref)
            if order is not None:
                assert end >= t
                return outcome(
                    order, t, end if end <= H else None, limit, "prefix_mon_" + proof
                )
    if end <= H:
        assert all(s.pre == s.issued for s in st.values())
    return outcome(
        None, None, None, limit, "prefix_open" if end > H else "prefix_spent"
    )


def label(out, goal):
    result = out.pop("answer")
    out["answer"] = None if result is None else " ".join(result)
    out["goal"] = " ".join(sorted(goal))
    pub = result is not None
    correct = pub and set(result) == goal
    out.update(
        correct=int(correct),
        wrong=int(pub and not correct),
        unpublished=int(not pub),
        ready=int(correct and out["drain"] is not None),
        blocked=0,
        correct_by=out["pub"] if correct else H,
    )
    return out
