"""Replay one seed at a time. Pool means are visible only to the evaluator."""

import argparse
from collections import Counter
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import adaptive
import alternate
import launch_budget
import priority
import replay
import stages
import evaluate
from score_pools import setup, read, g, H
from prepare import freeze, sha
from priority_audit import solve

SPLIT = 41000
BASE = Path("store/runs")


def configure(data, profile):
    pool, maps = setup(data, SPLIT)
    if profile == "common":
        ranks = dict.fromkeys(g.S, "ABCD")
    else:
        design = read("store/priority_audit/design.json")
        assert list(maps) == design["maps"] and list(g.E) == design["edges"]
        ranks = design["policies"][profile]
        g.setup(g.E, ranks)
        adaptive.configure()
    assert all(len(pool[e, v]) == 30 for e in g.E for v in (0, 1))
    return pool, ranks


def target(pool, ranks, cp, ref):
    mu = {
        e: float(np.mean([y for y, _ in pool[e, edge.version]]))
        for e, edge in cp[0].items()
    }
    orders = solve(mu, ranks, ref)[0]
    assert orders == launch_budget.empirical_da(mu, ref)
    return orders


def simulate(cp, ref, pool, seed, selector, policy="RLR-P", shadow=False, horizon=H):
    draw = replay.Draws(pool, SPLIT, seed)
    stats = Counter()
    extra = priority.make_pack(stats) if selector == "priority" else alternate.pack
    rec, z = stages.stage(
        cp, ref, draw, policy, selector, horizon, shadow=shadow, extra=extra
    )
    rec["priority_fallback"] = stats["fallback"]
    return rec, z


def record(folder, key, rec, z, seed, pool):
    path = folder / (key + ".json")
    trace = path.with_suffix(".npy")
    if path.exists():
        raise FileExistsError(path)
    np.save(trace, z)
    rec["trace_sha256"] = sha(trace)
    freeze(path, rec)
    evaluate.verify(folder, key, rec["run"], rec, SPLIT, seed, pool)


def summarize(rec, goal):
    r = rec["run"]
    correct = r["orders"] is not None and set(r["orders"]) == goal
    return dict(
        status=r["status"],
        trials=r["launches"],
        correct=int(correct),
        error=int(r["orders"] is not None and not correct),
        done=int(correct and r["ready"] is not None),
        pub=r["pub"],
        ready=r["ready"],
        pub_capped=r["pub"] if correct else H,
        ready_capped=r["ready"] if correct and r["ready"] is not None else H,
        cpu_s=r["controller_s"],
        answer=" ".join(r["orders"] or ()),
        target=" ".join(sorted(goal)),
        pending=r["pending_pub"],
        phases=len(rec["phases"]),
        fallback=rec["priority_fallback"],
    )


def budgets(cp, ref, goal, pool, seed, tag, results):
    schedules = {}
    draw = replay.Draws(pool, SPLIT, seed)
    for b in launch_budget.LIMITS:
        demand = {e: max(0, b - cp[0][e].can) for e in g.E}
        limit = sum(demand.values())
        policies = {"empirical": launch_budget.fixed(cp, ref, draw, demand, schedules)}
        for policy, (rec, z) in results.items():
            policies[policy] = launch_budget.truncated(rec, z, ref, limit, draw)
        for policy, outcome in policies.items():
            assert outcome["cost"] <= limit
            yield dict(
                source=tag,
                b=b,
                limit=limit,
                policy=policy,
                **launch_budget.label(outcome, goal),
            )


def run(data, profile, seed, mode, shadow):
    pool, ranks = configure(data, profile)
    root = BASE / data / profile / str(seed)
    folder = root / mode
    folder.mkdir(exist_ok=False, parents=True)
    pool_id = hashlib.sha256(
        json.dumps(sorted(pool.items()), allow_nan=False).encode()
    ).hexdigest()
    freeze(
        folder / "settings.json",
        dict(
            data=data,
            profile=profile,
            seed=seed,
            mode=mode,
            limit=H,
            pool=pool_id,
            ranks=ranks,
            delta=adaptive.DELTA,
            grid=adaptive.GRID,
            shadow=shadow,
        ),
    )
    rows = []

    def stage(tag, m, cp, ref, policy="RLR-P"):
        goal = target(pool, ranks, cp, ref)
        rec, z = simulate(
            cp,
            ref,
            pool,
            seed,
            "batch" if m in ("reset", "renew") else m,
            policy,
            shadow,
        )
        record(folder, tag + "_" + m + "_" + policy, rec, z, seed, pool)
        rows.append(dict(source=tag, method=m, policy=policy, **summarize(rec, goal)))
        return rec, z

    def ordered(source):
        methods = ["batch", "overlap", "priority"]
        idx = ["initial", *g.S].index(source)
        start = (idx + seed + ["frame", "wrist"].index(data)) % len(methods)
        return methods[start:] + methods[:start]

    initial = replay.empty()
    empty = frozenset()
    if mode == "shared" and profile == "common":
        for method in ordered("initial"):
            cold = initial if method == "batch" else replay.empty()
            result, trace = stage("initial", method, cold, empty)
            if method == "batch":
                init, z = result, trace
                batch_start = rows[-1]
    else:
        init, z = stage("initial", "batch", initial, empty)
        batch_start = rows[-1]
    if not batch_start["done"]:
        pd.DataFrame(rows).to_csv(folder / "paths.csv", index=False)
        raise RuntimeError("Initial allocation unavailable. Dependent repairs blocked.")
    ref = frozenset(init["run"]["orders"])
    if mode == "budget":
        out = []
        for j in ["initial", *g.S]:
            cp, R = (
                (replay.empty(), empty)
                if j == "initial"
                else (replay.fork(initial, ref, j, 1), ref)
            )

            def branch(policy):
                if j == "initial" and policy == "RLR-P":
                    return init, z
                return stage(j, "batch", replay.fork(cp, R), R, policy)

            results = {p: branch(p) for p in launch_budget.POLICIES}
            out.extend(
                budgets(cp, R, target(pool, ranks, cp, R), pool, seed, j, results)
            )
        pd.DataFrame(out).to_csv(folder / "budgets.csv", index=False)
    elif mode == "own":
        for policy in launch_budget.POLICIES:
            for m in ["batch", "overlap", "all"]:
                cp = replay.empty()
                if policy == "RLR-P" and m == "batch":
                    parent = init
                    cp = initial
                else:
                    parent, _ = stage("initial", m, cp, empty, policy)
                if (
                    parent["run"]["ready"] is None
                    or set(parent["run"]["orders"]) != ref
                ):
                    for j in g.S:
                        rows.append(
                            dict(
                                source=j,
                                method=m,
                                policy=policy,
                                status="blocked",
                                done=0,
                                trials=0,
                                pub_capped=H,
                                ready_capped=H,
                                cpu_s=0.0,
                                initial_trials=parent["run"]["launches"],
                                total_trials=parent["run"]["launches"],
                            )
                        )
                    continue
                for j in g.S:
                    rec, _ = stage(j, m, replay.fork(cp, ref, j, 1), ref, policy)
                    rows[-1].update(
                        initial_trials=parent["run"]["launches"],
                        total_trials=parent["run"]["launches"] + rec["run"]["launches"],
                    )
    else:
        if mode == "shared":
            stage("unchanged", "renew", replay.fork(initial, ref), ref)
        for j in g.S:
            if mode == "monitor":
                for policy in ["RLR", "RLR-P"]:
                    stage(j, "batch", replay.fork(initial, ref, j, 1), ref, policy)
                continue
            methods = (
                ordered(j)
                if profile == "common"
                else ["batch", "overlap", "all", "reset"]
            )
            for m in methods:
                cp = replay.fork(
                    initial, ref, j, 1, keep="none" if m == "reset" else "all"
                )
                rec, _ = stage(j, m, cp, ref)
                if m == "batch" and rows[-1]["done"]:
                    nxt = frozenset(rec["run"]["orders"])
                    stage(j, "renew", replay.fork(cp, nxt), nxt)
    df = pd.DataFrame(rows)
    df.to_csv(folder / "paths.csv", index=False)
    updates = df[df.source.isin(g.S) & (df.method != "renew")]
    print(folder, flush=True)
    if not updates.empty:
        stats = updates.groupby(["method", "policy"]).agg(
            attempts=("status", "size"),
            done=("done", "sum"),
            trials=("trials", "mean"),
            publish=("pub_capped", "mean"),
            ready=("ready_capped", "mean"),
            cpu_s=("cpu_s", "mean"),
        )
        stats.to_csv(folder / "summary.csv")
        print(stats.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", choices=["frame", "wrist"])
    parser.add_argument(
        "--profile",
        default="common",
        choices=["common", "count", "random1", "random2", "random3"],
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[3])
    parser.add_argument(
        "--mode", default="shared", choices=["shared", "own", "budget", "monitor"]
    )
    parser.add_argument(
        "--shadow",
        action="store_true",
        help="Check incremental decisions against full evaluation",
    )
    args = parser.parse_args()
    for seed in args.seeds:
        run(args.data, args.profile, seed, args.mode, args.shadow)


if __name__ == "__main__":
    main()
