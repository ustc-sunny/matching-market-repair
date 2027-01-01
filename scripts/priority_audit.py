"""Exhaustive deterministic DA audit. Pool means used only for post hoc scoring."""

import os, itertools as it, random
from pathlib import Path
from collections import Counter
import pandas as pd
from score_pools import setup, g, sha, freeze, np, read, replay

A = Path("store/priority_audit")


def solve(mu, pi, R=(), side=0):
    vals = {e: v + 0.005 * (e in R) for e, v in mu.items() if v > 0}
    left = lambda e: (-vals[e], e)
    right = lambda e: pi[e[1]].index(e[0])
    orders = left, right

    def top(pool, k):
        return {
            e
            for e in pool
            if sum(h[k] == e[k] and orders[k](h) < orders[k](e) for h in pool) < 2
        }

    todo = set(vals)
    retained = set()
    reject = []
    lost = []
    while True:
        add = top(todo | retained, side) - retained
        if not add:
            break
        todo -= add
        new = top(retained | add, 1 - side)
        reject += sorted((retained | add) - new)
        lost += sorted(retained - new)
        retained = new
    assert retained == top(retained, 0) == top(retained, 1)
    for e in vals.keys() - retained:
        assert any(e not in top(retained | {e}, k) for k in range(2))
    return frozenset(retained), reject, lost


def serial(mu, pi, R):
    M = set()
    for i in pi["j"]:
        options = [
            e
            for e, v in mu.items()
            if e[0] == i and v > 0 and sum(f[1] == e[1] for f in M) < 2
        ]
        M.update(sorted(options, key=lambda e: (-mu[e] - 0.005 * (e in R), e))[:2])
    return M


def profile(pi):
    return "/".join("".join(i for i in pi[j] if i + j in g.E) for j in "gij")


def orders():
    for p, q, t in it.product(
        it.permutations("ABD"), it.permutations("ABD"), it.permutations("ABCD")
    ):
        pi = dict.fromkeys(g.S, "ABCD")
        pi.update(g="".join(p) + "C", i="".join(q) + "C", j="".join(t))
        yield pi


def txt(s):
    return " ".join(sorted(s))


def main():
    A.mkdir(exist_ok=True, parents=True)
    _, (buyers, sellers) = setup("frame", 41000)
    assert [j for j in g.S if len(g.sell[j]) > 2] == list("gij")
    src = Path("store/derived/droid_episodes.csv")
    d = pd.read_csv(src)
    n = Counter(
        (sellers[l], buyers[t])
        for l, t in zip(
            d[d.filter_label == "valid_metadata"].lab,
            d[d.filter_label == "valid_metadata"].task,
        )
        if l in sellers and t in buyers
    )
    policies = {
        "count": {j: "".join(sorted(g.B, key=lambda i: (-n[j, i], i))) for j in g.S}
    }
    rng = random.Random(271327)
    for k in range(1, 4):
        policies["random" + str(k)] = {j: "".join(rng.sample(g.B, 4)) for j in g.S}
    pd.DataFrame([dict(edge=e, episodes=n[e[1], e[0]]) for e in g.E]).to_csv(
        A / "counts.csv", index=False
    )
    pr = {k: profile(pi) for k, pi in policies.items()}
    freeze(
        A / "design.json",
        dict(
            metadata=sha(src),
            policies=policies,
            projection=pr,
            rule="Valid metadata count descending then ID, and three successive independent per-lab sample(ABCD,4) with Random(271327) in lab ID order",
            maps=[buyers, sellers],
            edges=g.E,
        ),
    )
    print(pr)
    for w, dir0, version in [
        ("frame", "base", "clean"),
        ("wrist", "wrist", "wrist_off"),
    ]:
        pool, _ = setup(w, 41000)
        means = {}
        for v, name in enumerate(["raw", version]):
            means[v] = {e: np.mean([x for x, t in pool[e, v]]) for e in g.E}
            for e, x in means[v].items():
                assert len(pool[e, v]) == 30
        out = []
        for pi in orders():
            initial = frozenset()
            key = profile(pi)
            com = int(
                key.split("/")[0] == key.split("/")[1] == pi["j"].replace("C", "")
            )
            for j in ["init", *g.S]:
                ref = frozenset() if j == "init" else initial
                mu = {e: means[int(e[1] == j)][e] for e in g.E}
                M, r, l = solve(mu, pi, ref)
                N = solve(mu, pi, ref, 1)[0]
                F = solve(mu, pi, M)[0]
                if j == "init":
                    initial = M
                if com:
                    assert serial(mu, pi, ref) == M == N == F
                out.append(
                    dict(
                        profile=key,
                        common=com,
                        source=j,
                        reference=txt(ref),
                        result=txt(M),
                        provider=txt(N),
                        renewal=txt(F),
                        reject_edges=txt(r),
                        rejected=int(bool(r)),
                        evicted=int(bool(l)),
                        changed=int(M != ref),
                        lost_elsewhere=int(any(e[1] != j for e in ref - M)),
                        multiple=int(M != N),
                        renew_changed=int(F != M),
                    )
                )
        u = pd.DataFrame(out)
        assert (
            len(u) == 864 * 13
            and u.common.sum() == 24 * 13
            and u.profile.nunique() == 864
        )
        u.to_csv(A / (w + ".csv"), index=False)

        def agg(df):
            return df.groupby(["common", df.source == "init"]).agg(
                n=("profile", "size"),
                books=("result", "nunique"),
                rejected=("rejected", "sum"),
                evicted=("evicted", "sum"),
                changed=("changed", "sum"),
                lost_elsewhere=("lost_elsewhere", "sum"),
                multiple=("multiple", "sum"),
                renew_changed=("renew_changed", "sum"),
            )

        print(w, agg(u).to_string())
        agg(u).to_csv(A / (w + "_summary.csv"))
        print(agg(u[u.profile.isin(pr.values())]).to_string())
    print("PASS")


if __name__ == "__main__":
    main()
