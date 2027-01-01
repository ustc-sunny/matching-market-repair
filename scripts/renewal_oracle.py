import graph as g


def da(mu, R):
    # Independent reference implementation with simultaneous proposals.
    todo = {
        i: sorted(
            (e for e in g.buy[i] if mu[e] > 0),
            key=lambda e: (-mu[e] - g.K * (e in R), e),
        )
        for i in g.B
    }
    held = set()
    while True:
        apps = set()
        for i, ranking in todo.items():
            n = g.C - sum(e[0] == i for e in held)
            apps.update(ranking[:n])
            del ranking[:n]
        if not apps:
            return frozenset(held)
        current = held | apps
        held = {
            e
            for j in g.S
            for e in sorted((k for k in current if k[1] == j), key=g.rank.get)[: g.C]
        }
