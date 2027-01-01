"""Apply the existing midpoint test to terminal boxes. Diagnostic only."""

from witnesses import *


def refcheck(box, ref):
    a0, k = g.certify(box, ref) if len(g.E) <= 100 else v.certify(box, ref)
    if a0 is not None:
        return [None, "renew", "lock", "propose"].index(k), sorted(a0)
    mu = {e: (l + h) * 0.5 for e, (l, h) in box.items()}
    M = empirical_da(mu, ref)
    L = {e: l + g.K * (e in ref) for e, (l, h) in box.items()}
    U = {e: h + g.K * (e in ref) for e, (l, h) in box.items()}
    if not M:
        assert not any(u > 0 for l, u in box.values()) or any(
            l <= 0 < u for l, u in box.values()
        )
    if g.renewal(box, M, L, U) is not None:
        return 4, sorted(M)
    return 0, None


checked()
y = pd.read_csv(Z / "witnesses.csv")
a0 = []
for rec in y.itertuples():
    j = rec.buyers, rec.seed, 4096, rec.method
    z = read(path(j, rec.cap))
    assert z["run"]["state"] == rec.state
    _, R, target, mu, *_ = d.dataset(*j[:3])
    box = {e: tuple(z["ledger"][k][5:7]) for k, e in enumerate(g.E)}
    kind, ans = refcheck(box, R)
    if ans is not None:
        assert ans == sorted(target)
    if rec.result == "done":
        x = "published"
    elif rec.result == "no_witness":
        x = "candidate" if kind == 4 else "open"
    else:
        assert not kind
        x = "ambiguous"
    a0.append(x)
y["audit"] = a0
print(pd.crosstab([y.cap, y.method], y.audit))
y.to_csv(Z / "finalboxes.csv", index=False)
print("PASS", len(y))
