"""Run after python -m sequences check. No policy simulation or imputing missing paths.

One path is a (notice order, policy seed) for a fixed workload, bonus and arm.
All costs are actual charged launches, including open attempts. A blocked period
has no observed clock. Its contribution to cumulative expenditure is zero.
"""

import os
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from sequences import REG, ARM, RET, ORD, SD, H, folder, init_path, jobs, seq, read, sha

S = Path(os.environ["DELAY_DIR"])
O = S / "reports"
T = 12
N = len(ORD) * len(SD)
GROUP = ["data", "kappa", "G", "arm"]
PAIR = ["perm", "seed"]


@lru_cache(None)
def initial(src):
    rec = read(src)
    r = rec["run"]
    assert r["cap"] == H and r["status"] in ("ready", "cap", "published_open")
    assert not r["reference"] and r["resets"] == 0
    assert sha(src.with_suffix(".npy")) == rec["trace_sha256"]
    return r, sha(src)


def unpack(job, registry):
    d, seed, k, p, arm = job
    root = folder(job)
    src = init_path(d, seed, arm)
    base, digest = initial(src)
    idx = root / "path.json"
    m = read(idx)
    assert m["plan"] == registry and m["job"] == list(job)
    assert m["sequence"] == seq(p) and sorted(m["sequence"]) == list("abcdefghijkl")
    assert m["init_sha"] == digest and m["init"] == str(src)
    periods = m["periods"]
    assert len(periods) + m["blocked"] == T and m["blocked"] >= 0
    assert sorted(f.name for f in root.glob("[0-9][0-9].json")) == [
        f"{i:02}.json" for i in range(1, len(periods) + 1)
    ]
    keys = dict(
        data=d,
        kappa=k,
        G=13 if arm in RET else 2,
        arm=arm,
        perm=p,
        seed=seed,
        sequence=seq(p),
    )
    init_ok = int(base["ready"] is not None)
    path = dict(
        **keys,
        init_sha=digest,
        path_sha=sha(idx),
        init_status=base["status"],
        init_ok=init_ok,
        init_n=base["launches"],
        init_cpu_s=base["controller_s"],
        init_pub=base["pub"],
        init_ready=base["ready"],
    )
    prev = base
    cumulative = dict(
        n=0,
        done=0,
        changed=0,
        additions=0,
        removals=0,
        cpu_s=0.0,
        pub_capped=0,
        ready_capped=0,
    )
    rows = []
    for step, notice in enumerate(seq(p), 1):
        attempted = int(step <= len(periods))
        assert attempted == int(prev["ready"] is not None)
        row = dict(
            **keys,
            step=step,
            notice=notice,
            attempted=attempted,
            blocked=1 - attempted,
            unresolved=0,
            published_open=0,
            done=0,
            n=0,
            changed=0,
            additions=0,
            removals=0,
            cpu_s=0.0,
            pub=None,
            ready=None,
            pub_capped=None,
            ready_capped=None,
        )
        if attempted:
            record = periods[step - 1]
            f = root / f"{step:02}.json"
            assert record["sha"] == sha(f) and record["step"] == step
            assert record["notice"] == notice and not record["wrong"]
            r = read(f)["run"]
            assert r["reference"] == sorted(prev["orders"]) and r["cap"] == H
            assert r["resets"] == 0 and r["launches"] == record["n"]
            assert r["pub"] == record["pub"] and r["ready"] == record["ready"]
            assert r["orders"] == record["order"]
            assert (r["pub"] is None) == (r["orders"] is None)
            if r["orders"] is not None:
                assert r["orders"] == record["truth"]
            done = int(r["ready"] is not None)
            unresolved = int(r["pub"] is None)
            status = "ready" if done else ("cap" if unresolved else "published_open")
            assert r["status"] == status
            if done:
                assert 0 <= r["pub"] <= r["ready"] <= H
                new, old = set(r["orders"]), set(prev["orders"])
                row.update(
                    changed=int(new != old),
                    additions=len(new - old),
                    removals=len(old - new),
                )
            row.update(
                done=done,
                unresolved=unresolved,
                published_open=1 - done - unresolved,
                n=r["launches"],
                cpu_s=r["controller_s"],
                pub=r["pub"],
                ready=r["ready"],
                pub_capped=H if unresolved else r["pub"],
                ready_capped=r["ready"] if done else H,
            )
            prev = r
        for field in cumulative:
            if row[field] is not None:
                cumulative[field] += row[field]
            row["cum_" + field] = cumulative[field]
        rows.append(row)
    path.update(
        **cumulative,
        attempted=len(periods),
        blocked=m["blocked"],
        full=int(cumulative["done"] == T),
        final_status=prev["status"],
        unresolved=sum(w["unresolved"] for w in rows),
        published_open=sum(w["published_open"] for w in rows),
        total_n=path["init_n"] + cumulative["n"],
        total_cpu_s=path["init_cpu_s"] + cumulative["cpu_s"],
    )
    path["churn"] = path["additions"] + path["removals"]
    assert (
        path["attempted"] == path["done"] + path["unresolved"] + path["published_open"]
    )
    assert path["full"] + path["unresolved"] + path["published_open"] == path["init_ok"]
    return path, rows


def aggregates(x, y):
    assert len(x) == len(jobs()) and not x.duplicated(GROUP + PAIR).any()
    assert len(y) == T * len(x) and not y.duplicated(GROUP + PAIR + ["step"]).any()
    assert (x.groupby(GROUP).size() == N).all() and (
        y.groupby(GROUP + ["step"]).size() == N
    ).all()
    sums = x.groupby(GROUP).agg(
        paths=("seed", "size"),
        init_ok=("init_ok", "sum"),
        full=("full", "sum"),
        attempted=("attempted", "sum"),
        done=("done", "sum"),
        unresolved=("unresolved", "sum"),
        published_open=("published_open", "sum"),
        blocked=("blocked", "sum"),
        mean_done=("done", "mean"),
        init_n=("init_n", "mean"),
        update_n=("n", "mean"),
        total_n=("total_n", "mean"),
        issued=("n", "sum"),
        update_cpu_s=("cpu_s", "mean"),
        total_cpu_s=("total_cpu_s", "mean"),
        changed=("changed", "mean"),
        additions=("additions", "mean"),
        removals=("removals", "mean"),
        churn=("churn", "mean"),
        update_pub_capped=("pub_capped", "mean"),
        update_ready_capped=("ready_capped", "mean"),
    )
    complete = (
        x[x.full == 1]
        .groupby(GROUP)
        .agg(
            full_update_n=("n", "mean"),
            full_total_n=("total_n", "mean"),
            full_update_pub=("pub_capped", "mean"),
            full_update_ready=("ready_capped", "mean"),
            full_update_cpu_s=("cpu_s", "mean"),
            full_changed=("changed", "mean"),
            full_churn=("churn", "mean"),
        )
    )
    sums = sums.join(complete)
    assert (
        sums.done + sums.unresolved + sums.published_open + sums.blocked == N * T
    ).all()
    per = y.groupby(GROUP + ["step"]).agg(
        paths=("seed", "size"),
        attempted=("attempted", "sum"),
        done=("done", "sum"),
        unresolved=("unresolved", "sum"),
        published_open=("published_open", "sum"),
        blocked=("blocked", "sum"),
        issued=("n", "sum"),
        mean_n=("n", "mean"),
        cum_n=("cum_n", "mean"),
        cum_done=("cum_done", "mean"),
        changed=("changed", "sum"),
        cum_changed=("cum_changed", "mean"),
        cum_additions=("cum_additions", "mean"),
        cum_removals=("cum_removals", "mean"),
        cum_cpu_s=("cum_cpu_s", "mean"),
        cum_pub_capped=("cum_pub_capped", "mean"),
        cum_ready_capped=("cum_ready_capped", "mean"),
        pub_if_published=("pub", "mean"),
        ready_if_done=("ready", "mean"),
    )
    per["mean_n_if_attempted"] = per.issued / per.attempted.replace(0, np.nan)
    assert (per.done + per.unresolved + per.published_open + per.blocked == N).all()
    last = per.xs(T, level="step")
    assert last.done.equals(sums.full) and np.allclose(last.cum_n, sums.update_n)
    assert np.allclose(last.cum_done, sums.mean_done)
    return sums.reset_index(), per.reset_index()


def contrasts(x):
    """Align whole chains. No unmatched cost ratio is presented as a saving."""
    rows = []
    for (d, k, G), subset in x.groupby(["data", "kappa", "G"]):
        first = "keep" if G == 13 else "batch"
        for other in RET[1:] if G == 13 else ARM[1:]:
            left, right = [
                subset[subset.arm == key].set_index(PAIR).sort_index()
                for key in (first, other)
            ]
            assert left.index.equals(right.index) and len(left) == N
            assert left.sequence.equals(right.sequence)
            shared = not other.startswith("own_")
            if shared:
                assert left.init_sha.equals(right.init_sha)
            b, c = left.full.eq(1), right.full.eq(1)
            both = b & c
            l, r = left[both], right[both]
            assert l.changed.equals(r.changed) and l.churn.equals(r.churn)
            row = dict(
                data=d,
                kappa=k,
                G=G,
                reference=first,
                comparator=other,
                start="retention" if G == 13 else ("shared" if shared else "own"),
                paths=N,
                both=int(both.sum()),
                left_only=int((b & ~c).sum()),
                right_only=int((~b & c).sum()),
                neither=int((~b & ~c).sum()),
                left_more_done=int((left.done > right.done).sum()),
                right_more_done=int((left.done < right.done).sum()),
                left_less=int((l.n < r.n).sum()),
                tie=int((l.n == r.n).sum()),
                left_more=int((l.n > r.n).sum()),
            )
            for f in [
                "n",
                "total_n",
                "cpu_s",
                "pub_capped",
                "ready_capped",
                "changed",
                "churn",
            ]:
                row["both_left_" + f] = l[f].mean()
                row["both_right_" + f] = r[f].mean()
                row["both_delta_" + f] = (l[f] - r[f]).mean()
            for f in ["n", "total_n"]:
                row["both_saving_" + f] = (
                    1 - l[f].sum() / r[f].sum() if r[f].sum() else np.nan
                )
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    assert __debug__
    registry = sha(REG)
    cfg = read(REG)
    assert cfg["orders"] == list(map(seq, ORD)) and cfg["seeds"] == SD
    assert cfg["retention"] == RET and cfg["arms"] == ARM
    rows, periods = [], []
    for job in jobs():
        row, detail = unpack(job, registry)
        rows.append(row)
        periods.extend(detail)
    x = pd.DataFrame(rows)
    y = pd.DataFrame(periods)
    sums, per = aggregates(x, y)
    pairs = contrasts(x)
    O.mkdir(exist_ok=True, parents=True)
    for name, table in [
        ("paths", x),
        ("summary", sums),
        ("pairs", pairs),
        ("periods", per),
    ]:
        table.to_csv(O / f"chain_{name}.csv", index=False)
    print("PLAN", registry)
    print(
        sums[sums.kappa == 0.005][
            GROUP
            + [
                "full",
                "done",
                "unresolved",
                "published_open",
                "blocked",
                "update_n",
                "total_n",
                "changed",
                "churn",
            ]
        ].to_string(index=False)
    )
    print(
        pairs[pairs.kappa == 0.005][
            [
                "data",
                "G",
                "comparator",
                "both",
                "left_only",
                "right_only",
                "both_left_n",
                "both_right_n",
                "both_saving_n",
                "both_saving_total_n",
            ]
        ].to_string(index=False)
    )
    print(
        "PASS",
        len(x),
        "paths",
        len(y),
        "period slots",
        x.attempted.sum(),
        "attempts",
        x.n.sum(),
        "updates charged",
    )


if __name__ == "__main__":
    main()
