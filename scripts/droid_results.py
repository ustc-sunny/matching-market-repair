"""Deferred acceptance with common provider priorities."""


def da(mu, old, cap=2, bonus=0.005):
    buyers = sorted({i for i, j in mu})
    sellers = sorted({j for i, j in mu})
    choices = {
        i: sorted(
            [e for e in mu if e[0] == i and mu[e] > 0],
            key=lambda e: (-mu[e] - bonus * (e in old), e),
        )
        for i in buyers
    }
    m = set()
    reject = 0
    over = set()
    while True:
        new = set()
        for i in buyers:
            space = cap - sum(k == i for k, j in m)
            new.update(choices[i][:space])
            del choices[i][:space]
        if not new:
            break
        m.update(new)
        for j in sellers:
            matches = sorted(e for e in m if e[1] == j)
            if len(matches) > cap:
                over.add(j)
                reject += len(matches) - cap
                m.difference_update(matches[cap:])
    for e in mu:
        if e in m:
            assert mu[e] > 0
        elif mu[e] > 0:
            same_b = [a for a in m if a[0] == e[0]]
            same_s = [a for a in m if a[1] == e[1]]
            key = lambda a: (-mu[a] - bonus * (a in old), a)
            assert (len(same_b) == cap and all(key(a) < key(e) for a in same_b)) or (
                len(same_s) == cap and all(a < e for a in same_s)
            )
    return m, reject, len(over)
