"""Read stored degree-sweep traces and reconstruct paired summaries, keeping all open cells."""

from degrees import *
import pandas as pd

O = S / "reports"


def report():
    plan()
    rows = []
    pairs = []
    allhash = {}
    for seed in SEEDS:
        prev = {}
        prev_src = {}
        oldpi = None
        for k in K:
            data, meta = dataset(seed, k)
            new, ref, goal, truth, base, Y, L, src = data
            mpath = S / "raw" / f"{seed}_{k}_graph.json"
            assert read(mpath) == meta or digest(read(mpath)) == digest(meta)
            allhash[str(mpath.relative_to(S))] = sha(mpath)
            src = dict(zip(g.E, src))
            assert set(prev) <= set(g.E) and prev_src.items() <= src.items()
            assert oldpi is None or (
                oldpi == meta["priorities"] and revised == meta["revised"]
            )
            prev = g.E.copy() if hasattr(g.E, "copy") else tuple(g.E)
            prev_src = src
            oldpi = meta["priorities"]
            revised = meta["revised"]
            paired = {}
            for m in M:
                fn = suffix(seed, k, m)
                o = read(fn)
                z = o["run"]
                st = np.asarray(o["ledger"])
                n = np.asarray(o["counts"])
                allhash[str(fn.relative_to(S))] = sha(fn)
                assert (o["seed"], o["k"], o["method"], o["graph"], o["plan"]) == (
                    seed,
                    k,
                    m,
                    digest(meta),
                    sha(P),
                )
                assert (
                    n.sum() == z["issued"]
                    and np.array_equal(n, st[:, 0] - base[:, 0])
                    and p.dig(st) == z["state"]
                )
                done = z["pub"] is not None
                assert done == (z["answer"] is not None) == (z["ready"] is not None)
                if done:
                    assert (
                        z["answer"] == meta["goal"]
                        and z["pub"] <= z["ready"] == z["drain"]
                    )
                touched = {g.E[i] for i in np.flatnonzero(n)}
                assert (
                    touched <= new
                    and sum(t["stats"][2] for t in z["phases"]) == z["issued"]
                )
                row = dict(
                    seed=seed,
                    k=k,
                    m=m,
                    edges=len(g.E),
                    revised_edges=len(new),
                    issued=z["issued"],
                    done=int(done),
                    pub=z["pub"],
                    ready=z["ready"],
                    last_return=z["drain"],
                    cpu_s=z["cpu"],
                    edges_touched=len(touched),
                    providers_touched=len(set(e[1] for e in touched)),
                    at512=int((n >= 512).sum()),
                    at2048=int((n >= 2048).sum()),
                    depth_max=int(n.max()),
                    phases=len(z["phases"]),
                    cancel=z["cancel"],
                    pending=z["pending"],
                    checks=z["checks"],
                    full=z["full"],
                    trace=z["trace"],
                    state=z["state"],
                    graph=o["graph"],
                )
                rows.append(row)
                paired[m] = row
            b = paired["batch"]
            for other in M[1:]:
                v = paired[other]
                pairs.append(
                    dict(
                        k=k,
                        seed=seed,
                        vs=other,
                        both=int(b["done"] and v["done"]),
                        batch_only=int(b["done"] > v["done"]),
                        other_only=int(b["done"] < v["done"]),
                        neither=int(not (b["done"] or v["done"])),
                        saving=1 - b["issued"] / v["issued"],
                        **{
                            "delta_" + name: b[name] - v[name]
                            if b[name] != None and v[name] != None
                            else None
                            for name in (
                                "issued",
                                "pub",
                                "ready",
                                "edges_touched",
                                "at512",
                                "at2048",
                                "cpu_s",
                            )
                        },
                    )
                )
    df = pd.DataFrame(rows)
    assert len(df) == 75 and not df.duplicated(["seed", "k", "m"]).any()
    df.to_csv(O / "cells.csv", index=False)
    paired = pd.DataFrame(pairs)
    paired.to_csv(O / "paired.csv", index=False)
    agg = df.groupby(["k", "m"]).agg(
        n=("seed", "size"),
        done=("done", "sum"),
        median_issued=("issued", "median"),
        sum_issued=("issued", "sum"),
        med_pub_done=("pub", "median"),
        med_ready_done=("ready", "median"),
        med_cpu_s=("cpu_s", "median"),
        revised=("revised_edges", "sum"),
        touched=("edges_touched", "sum"),
        providers=("providers_touched", "sum"),
        sum_at512=("at512", "sum"),
        sum_at2048=("at2048", "sum"),
    )
    assert agg.n.eq(5).all()
    agg["share_at512"] = agg.sum_at512 / agg.revised
    agg["share_at2048"] = agg.sum_at2048 / agg.revised
    agg.to_csv(O / "summary.csv")
    print(agg.round(4).to_string())
    out = []
    for (k, m), q in paired.groupby(["k", "vs"]):
        i = agg.loc[(k, "batch")]
        o = agg.loc[(k, m)]
        z = dict(
            k=k,
            vs=m,
            n=len(q),
            both=q.both.sum(),
            batch_only=q.batch_only.sum(),
            other_only=q.other_only.sum(),
            neither=q.neither.sum(),
            save_frac=1 - i.sum_issued / o.sum_issued,
            min_saving=q.saving.min(),
            max_saving=q.saving.max(),
        )
        for t in ["issued", "pub", "ready", "cpu_s"]:
            x = q["delta_" + t].dropna()
            for label, test in [("less", x < 0), ("equal", x == 0), ("more", x > 0)]:
                z[t + "_" + label] = test.sum()
            z[t + "_med_delta"] = x.median()
        out.append(z)
    summary = pd.DataFrame(out)
    summary.to_csv(O / "paired_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))
    with (O / "raw.sha256").open("w") as f:
        for x, h in sorted(allhash.items()):
            print(h, "", x, file=f)
    print("PASS", len(allhash), "files,", len(df), "arms,", len(paired), "pairs")


if __name__ == "__main__":
    report()
