"""Retrospective diagnostics on the frozen CSV only. No access to held-out observations."""

import heldout as old
import numpy as np
import pandas as pd
from replay import g

P = old.OUT
O = old.ROOT / "heldout"


def join(s):
    return " ".join(sorted(s))


def gap(mu, R, M):
    # This is a single-slot deviation diagnostic; flag nonpositive holdings separately.
    vs = {k: v + g.K * (k in R) for k, v in mu.items()}
    assert set(mu) == set(g.E) and all(
        len(M.intersection(g.incident[i])) <= g.C for i in g.V
    )
    cand = {"": 0.0}
    for e in sorted(set(mu) - M):
        i, j = e
        if mu[e] <= 0:
            continue
        sv = M.intersection(g.sell[j])
        bv = M.intersection(g.buy[i])
        if len(sv) == g.C and all(g.rank[f] < g.rank[e] for f in sv):
            continue
        cand[e] = vs[e] - (min(vs[f] for f in bv) if len(bv) == g.C else 0.0)
    h = max(cand, key=cand.get)
    return cand[h], h


def summary(rows):
    cols = [
        "val_changes",
        "test_changes",
        "both_change",
        "neither",
        "same_edits",
        "exact_nonempty",
        "val_add",
        "test_add",
        "common_add",
        "val_drop",
        "test_drop",
        "common_drop",
        "val_indirect",
        "test_indirect",
        "common_indirect",
        "orders",
        "retained",
        "nonpositive",
        "gain_positive",
        "ir_and_gain",
    ]
    y = rows.groupby(["dataset", "version"])
    out = y[cols].sum()
    out["n"] = y.size()
    out["max_gain"] = y.gain.max()
    out["median_gain"] = y.gain.median()
    out["mean_gain"] = y.gain.mean()
    return out


def diag(mu, nu, R, j, M, N, A, B):
    # A and B are renewals under validation and evaluation, with the *same* reference R
    add = M - A
    drop = A - M
    add2 = N - B
    drop2 = B - N
    direct = {e[0] for e in mu if e[1] == j}
    x = {e[0] for e in (M ^ A)} - direct
    y = {e[0] for e in (N ^ B)} - direct
    v, h = gap(nu, R, M)
    assert gap(mu, R, M)[0] < 1e-12 and gap(nu, R, N)[0] < 1e-12
    bad = sum(nu[e] <= 0 for e in M)
    return dict(
        validation=join(M),
        test=join(N),
        val_renew=join(A),
        test_renew=join(B),
        added_v=join(add),
        added_t=join(add2),
        removed_v=join(drop),
        removed_t=join(drop2),
        val_changes=int(M != A),
        test_changes=int(N != B),
        both_change=int(M != A and N != B),
        neither=int(M == A and N == B),
        same_edits=int(add == add2 and drop == drop2),
        exact_nonempty=int(M != A and add == add2 and drop == drop2),
        val_add=len(add),
        test_add=len(add2),
        common_add=len(add & add2),
        val_drop=len(drop),
        test_drop=len(drop2),
        common_drop=len(drop & drop2),
        indirect_v=join(x),
        indirect_t=join(y),
        val_indirect=len(x),
        test_indirect=len(y),
        common_indirect=len(x & y),
        orders=len(M),
        retained=len(M & N),
        nonpositive=bad,
        gain_positive=int(v > 0),
        ir_and_gain=int(not bad and v > 0),
        gain=v,
        challenger=h,
        complete_agree=int(M == N),
    )


def inputs():
    done = old.read(old.WORK / "done.json")
    assert done == old.read(P / "done.json")
    old.verify_files(
        done["reports"], [P / f"{n}.csv" for n in ["orders", "edges", "batches"]]
    )
    assert done["orders"] == old.sha(old.SPEC) and done["freeze"] == old.sha(old.SEAL)
    cfg = old.read(old.SPEC)
    orders = pd.read_csv(P / "orders.csv", keep_default_na=False).set_index(
        ["dataset", "split", "source", "version"], verify_integrity=True
    )
    batches = pd.read_csv(P / "batches.csv", float_precision="round_trip")
    assert len(batches) == 6360
    keys = ["dataset", "split", "edge", "version"]
    edges = pd.read_csv(P / "edges.csv", float_precision="round_trip").set_index(
        keys, verify_integrity=True
    )
    by = {}
    for k, z in batches.groupby(keys):
        z = z.sort_values("batch")
        assert list(z.batch) == list(range(30))
        by[k] = [float(np.mean(z[col].to_numpy())) for col in ["validation", "test"]]
        assert by[k] == list(edges.loc[k, ["validation", "test"]])
    assert len(by) == len(edges) == 212 and len(orders) == len(cfg["cases"]) == 68
    return cfg, orders, by


def main():
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    cfg, orders, by = inputs()
    baselines = {}
    rows = []
    for c in cfg["cases"]:
        d, s, j, t, R = map(
            c.get, ["dataset", "split", "source", "version", "reference"]
        )
        (g.droid if d == "droid" else g.robo)()
        mu, nu = (
            {e: by[d, s, e, v][i] for e, v in c["which"].items()} for i in range(2)
        )
        assert mu == c["validation"]
        M, N = (set(old.assignment(d, w, R)) for w in [mu, nu])
        row = orders.loc[d, s, j, t]
        assert (
            row.validation == join(M)
            and row.test == join(N)
            and row.reference == join(R)
        )
        if t == "initial":
            continue
        if t == "renewal":
            baselines[d, s] = (M, N, R)
        A, B, R0 = baselines[d, s]
        assert R == R0
        rows.append(
            dict(
                dataset=d,
                split=s,
                source=j,
                version=t,
                **diag(mu, nu, set(R), j, M, N, A, B),
            )
        )
    df = pd.DataFrame(rows)
    df.to_csv(O / "reports/edits.csv", index=False)
    out = summary(df)
    out.to_csv(O / "reports/edits_summary.csv")
    print(
        "Reproduced all 6360 batch-to-mean inputs and 68 pairs of orders from frozen scores.",
        cfg["maps"],
    )
    print(out.T.to_string())
    print(
        df[
            (df.version == "wrist_off")
            | (df.version == "renewal") & (df.dataset == "droid")
        ][
            [
                "source",
                "added_v",
                "added_t",
                "removed_v",
                "removed_t",
                "indirect_v",
                "indirect_t",
                "challenger",
                "gain",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
