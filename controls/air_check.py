"""External validation and audit. Excludes unobserved periods when reporting fit costs."""

from air_run import D, g, sha
from score_pools import read, ctrl
import numpy as np, pandas as pd
import air_online as air
from air_allocation import oracle


def main():
    plan = read(D / "plan/air.json")
    assert len(plan["cells"]) == 72
    means = pd.read_csv("reports/air_edge_means.csv")
    raw = air.read_data()
    rows = []
    sources = []
    for m, s, pol, method in plan["cells"]:
        root = D / "air" / f"{m}_{s}_{pol}_{method}"
        assert (root / "DONE").exists()
        parts = air.prepare(raw, m)
        v = {
            (r.buyer + r.provider, r.year): r.mean_gain
            for r in means.query("market==@m").itertuples()
        }
        first = oracle(
            {e: v[e, 2013] for e in ctrl.UNIT3}
            if hasattr(ctrl, "UNIT3")
            else {e: v[e, 2013] for e in g.UNIT3},
            set(),
        )[0]
        init = read(root / "initial.json")["run"]
        for tag in ("initial", "X", "Y", "Z"):
            p = root / (tag + ".json")
            rec = read(p)
            r = rec["run"]
            sources.append(
                dict(
                    path=str(p),
                    json_sha=sha(p),
                    fee=rec.get("fee_sha256"),
                    trace=rec.get("trace_sha256"),
                )
            )
            ref = set() if tag == "initial" else first
            ans = oracle(
                {e: v[e, 2014 if tag == e[1] else 2013] for e in g.UNIT3}, ref
            )[0]
            blocked = r["status"] == "blocked"
            assert blocked == (tag != "initial" and init["ready"] is None)
            if not blocked:
                trace = root / (tag + ".npy")
                f = root / (tag + ".csv")
                assert sha(trace) == rec["trace_sha256"] and sha(f) == rec["fee_sha256"]
                z = np.load(trace)
                fees = pd.read_csv(f, float_precision="round_trip")
                assert len(z) == r["launches"] == len(fees)
                assert (
                    r["resets"] == 0
                    and r["ready"] == r["pub"]
                    and r["reference"] == sorted(ref)
                )
                assert (
                    np.all(z[:, 0] == z[:, 5])
                    and np.all(z[:, 2] == fees.year)
                    and np.all(z[:, 3] == fees.k)
                )
                assert np.array_equal(np.array(g.UNIT3)[z[:, 1]], fees.edge)
                assert np.all(fees.ns > 0) and np.allclose(
                    fees.score,
                    (fees.L0 - fees.L) / (fees.L0 + fees.L + 1e-8),
                    rtol=0,
                    atol=1e-14,
                )
                for i, e in enumerate(g.UNIT3):
                    w = z[z[:, 1] == i]
                    prior = rec["before"]["ledger"][e]["issued"]
                    assert np.array_equal(w[:, 3], np.arange(1, len(w) + 1) + prior)
                    assert np.all(w[:, 2] == (2014 if tag == e[1] else 2013))
                if len(fees):
                    for idx in sorted({0, len(fees) // 2, len(fees) - 1}):
                        row = fees.iloc[idx]
                        val, weeks, *_ = air.sample(
                            parts, m, s, row.edge, int(row.year), int(row.k)
                        )
                        assert (
                            tuple(row[["a", "b", "c"]]) == weeks
                            and abs(val - row.score) < 1e-12
                        )
                if r["pub"] is None:
                    assert r["rounds"] == 10000 and r["status"] == "cap"
            correct = r["pub"] is not None and set(r["orders"]) == ans
            rows.append(
                dict(
                    market=m,
                    seed=s,
                    policy=pol,
                    method=method,
                    tag=tag,
                    stage="initial" if tag == "initial" else "update",
                    status=r["status"],
                    blocked=blocked,
                    correct=int(correct),
                    wrong=int(r["pub"] is not None and not correct),
                    capped=r["pub"] if correct else 10000,
                    launches=r["launches"],
                    cost_if_run=None if blocked else r["launches"],
                    wall=r.get("wall_s"),
                    truth=" ".join(sorted(ans)),
                )
            )
    d = pd.DataFrame(rows)
    d.to_csv(D / "reports/air.csv", index=False)
    pd.DataFrame(sources).to_csv(D / "reports/air_sources.csv", index=False)
    y = (
        d.groupby(["stage", "policy", "method"])
        .agg(
            n=("correct", "size"),
            correct=("correct", "sum"),
            wrong=("wrong", "sum"),
            blocked=("blocked", "sum"),
            capped=("capped", "mean"),
            if_run=("cost_if_run", "mean"),
            wall=("wall", "mean"),
        )
        .round(3)
    )
    y.to_csv(D / "reports/air_summary.csv")
    print(y.to_string())
    print(
        "market counts",
        d.query("stage=='initial'")
        .pivot_table(
            index=["market", "policy"],
            columns="method",
            values="correct",
            aggfunc="sum",
        )
        .to_string(),
    )
    print("AIR AUDIT COMPLETE", len(d), d.launches.sum())


if __name__ == "__main__":
    main()
