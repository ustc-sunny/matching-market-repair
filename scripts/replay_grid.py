"""Replay delayed DROID trials from locally measured score and timing pools."""

import argparse
import copy
import csv
import hashlib
import itertools
import json
import random
import statistics
from fractions import Fraction
from pathlib import Path

import alternate
import run_market
import stages
from checkpoint import loadcp
from prepare import R, freeze
from score_pools import H, V, a, ctrl, g, replay


def encode(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def cut(cp, ref, rule):
    """Prune before disclosure. No notice id is an argument of this routine."""
    st, offset = copy.deepcopy(cp)
    eligible = {e for e, s in st.items() if s.can}
    if rule == "valid":
        selected = eligible
    elif rule == "reset":
        selected = set()
    elif rule == "orders":
        selected = eligible & ref
    else:
        assert rule in ("plus1", "plus2", "plus4")
        selected = eligible & ref
        for i in g.B:
            candidates = [e for e in g.buy[i] if e in eligible and e not in ref]
            candidates.sort(key=lambda e: (-st[e].plan[1] - g.K * (e in ref), e))
            selected.update(candidates[: int(rule[-1])])
    for e in g.E:
        a0 = st[e]
        assert a0.pre == a0.issued == a0.can
        if e not in selected:
            offset[e] += a0.issued
            st[e] = ctrl.Edge(version=a0.version)
        assert st[e].issued + offset[e] == cp[0][e].issued + cp[1][e]
    return st, offset


def archive(cp):
    return sum(s.can > 0 for s in cp[0].values()), len(encode(replay.save(cp)))


def update(pre, R, j):
    x = replay.fork(pre, R, j, 1)
    for e, s in x[0].items():
        assert s.issued + x[1][e] == (0 if e[1] == j else pre[0][e].issued + pre[1][e])
        assert s.version == (1 if e[1] == j else pre[0][e].version)
    return x


def batch_detail(box, R):
    """Only pairs in the same midpoint proposal batch at the first unresolved round."""
    L = {e: box[e][0] + g.K * (e in R) for e in g.E}
    U = {e: box[e][1] + g.K * (e in R) for e in g.E}
    todo = {i: [e for e in g.buy[i] if box[e][1] > 0] for i in g.B}
    held = set()
    while True:
        forced = set()
        active = set()
        within = set()
        for i in g.B:
            f = g.C - sum(e[0] == i for e in held)
            options = todo[i]
            if not f or not options:
                continue
            must = {
                e
                for e in options
                if box[e][0] > 0 and sum(U[h] >= L[e] for h in options if h != e) < f
            }
            possible = {
                e
                for e in options
                if sum(box[h][0] > 0 and L[h] > U[e] for h in options if h != e) < f
            }
            if len(must) < min(f, len(options)):
                assert possible - must
                active.update(possible - must)
            else:
                forced.update(must)
            mid = sorted(
                [e for e in options if sum(box[e]) > 0], key=lambda e: (-L[e] - U[e], e)
            )[:f]
            for e, h in itertools.combinations(mid, 2):
                if max(L[e], L[h]) <= min(U[e], U[h]):
                    within.update((e, h))
        if active:
            return active | within
        if not forced:
            return set()
        for i in g.B:
            todo[i] = [e for e in todo[i] if e not in forced]
        held.update(forced)
        gone = {
            e
            for j in g.S
            for e in sorted((x for x in held if x[1] == j), key=g.rank.get)[g.C :]
        }
        held -= gone


def pack_within(st, rule, z, box, R, method):
    assert rule == "RLR" and method == "within"
    active = batch_detail(box, R)
    assert active
    level = 1 << min(st[e].can for e in active).bit_length()
    demand = {e: max(0, level - st[e].can) for e in active}
    return active, ctrl.pack(demand), g.T(demand), z


def scaled(data, pool, factor):
    """Apply a delay multiplier before rounding. Never resample a score."""
    if factor == 1:
        return pool
    if data == "frame":
        buyers, labs = g.droid()
        files = sorted((R / "raw/droid").glob("*.jsonl"))
    else:
        files = [V / "pools/wrist.jsonl"]
    result = {key: [None] * 30 for key in pool}
    for file in files:
        for line in file.read_text().splitlines():
            row = json.loads(line)
            if data == "frame":
                e = buyers[row["task"]] + labs[row["lab"]]
                version = ["raw", "clean", "random"].index(row["version"])
            else:
                e, version = row["edge"], row["version"]
            i, ns = row["batch"], row["duration_ns"]
            assert (row["score"], (ns - 1) // 1000000) == pool[e, version][i]
            lag = max(0, (ns * factor.numerator - 1) // (1000000 * factor.denominator))
            result[e, version][i] = row["score"], lag
    assert all(None not in v for v in result.values())
    return result


def simulate(args, cp, ref, pool, monitor):
    return stages.stage(
        cp,
        ref,
        replay.Draws(pool, run_market.SPLIT, args.seed),
        "RLR" if monitor == "off" else "RLR-P",
        args.screen,
        H,
        extra=pack_within if args.screen == "within" else alternate.pack,
        incremental=monitor != "full",
    )


def paired_time(args, cp, ref, pool, notice):
    """Alternate the order and compare exact trajectories before reducing CPU times."""
    reference = None
    samples = {"inc": [], "full": []}
    rows = []
    for rep in range(4):
        order = (
            ("inc", "full")
            if (args.seed + ord(notice) + rep) % 2 == 0
            else ("full", "inc")
        )
        for monitor in order:
            rec, trace = simulate(args, copy.deepcopy(cp), ref, pool, monitor)
            r = rec["run"]
            signature = hashlib.sha256(
                encode(
                    [
                        hashlib.sha256(trace.tobytes("C")).hexdigest(),
                        rec["events"],
                        rec["after"],
                        rec["phases"],
                        {
                            k: r[k]
                            for k in (
                                "orders",
                                "pub",
                                "ready",
                                "certificate",
                                "launches",
                                "status",
                                "checks",
                            )
                        },
                    ]
                )
            ).hexdigest()
            if reference is None:
                reference = signature
            assert signature == reference, (notice, rep, monitor, "monitor mismatch")
            if rep:
                samples[monitor].append(r["controller_s"])
            elif monitor == args.monitor:
                selected = (rec, trace)
            rows.append(
                dict(
                    rep=rep,
                    monitor=monitor,
                    signature=signature,
                    cpu_s=r["controller_s"],
                    wall_s=r["wall_s"],
                    checks=r["checks"],
                    full=r["full_calls"],
                )
            )
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return selected[0], selected[1], {"observations": rows, "median": medians}


def run(args):
    original, ranks = run_market.configure(args.data, args.profile)
    assert g.S == tuple("abcdefghijkl") and g.C == g.Q == 2 and g.K == 0.005
    assert a.G == 2 and a.DELTA == 0.01 and H == 300000
    pool = scaled(args.data, original, Fraction(args.delay))
    # Restore a non-common ranking after reading the frame ID maps, if needed.
    if args.data == "frame" and Fraction(args.delay) != 1:
        g.setup(g.E, ranks)
        a.configure()
    chain = args.permutation is not None
    if chain:
        notices = list(g.S)
        random.Random(56291 + args.permutation).shuffle(notices)
    elif args.renewal:
        notices = [None]
    else:
        notices = [args.notice] if args.notice else list(g.S)

    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    freeze(
        out / "settings.json",
        dict(
            data=args.data,
            profile=args.profile,
            ranks=ranks,
            seed=args.seed,
            split=run_market.SPLIT,
            retention=args.retain,
            screen=args.screen,
            monitor=args.monitor,
            timing=args.timing,
            delay=args.delay,
            permutation=args.permutation,
            sequence=chain,
            notices=notices,
            round_cap=H,
            delta=a.DELTA,
            lifetimes=a.G,
            grid=a.GRID,
            measured_pool_hash=hashlib.sha256(
                encode(sorted(original.items()))
            ).hexdigest(),
            replay_pool_hash=hashlib.sha256(encode(sorted(pool.items()))).hexdigest(),
        ),
    )

    # Each comparison starts with the same unchanged, drained Batch checkpoint.
    initial = replay.empty()
    base_ref = frozenset()
    target = run_market.target(original, ranks, initial, base_ref)
    parent, trace = run_market.simulate(initial, base_ref, original, args.seed, "batch")
    run_market.record(out, "initial", parent, trace, args.seed, original)
    start = run_market.summarize(parent, target)
    freeze(out / "initial_summary.json", start)
    if not start["done"]:
        raise RuntimeError("Initial checkpoint unavailable. No updates run.")
    del trace
    cp_parent = parent
    a.MAX_TRIALS = replay.MAX_TRIALS = 13 * H if chain else 900000
    cumulative = launches = 0
    with (out / "paths.csv").open("x", newline="") as f:
        for step, j in enumerate(notices, 1):
            ref = frozenset(cp_parent["run"]["orders"])
            retained = cut(loadcp(cp_parent), ref, args.retain)
            cp = update(retained, ref, j) if j else replay.fork(retained, ref)
            before, after = archive(retained)[1], archive(cp)[1]
            target = run_market.target(pool, ranks, cp, ref)
            if args.timing:
                rec, z, timing = paired_time(args, cp, ref, pool, j)
                freeze(out / f"timing_{step:02}.json", timing)
            else:
                rec, z = simulate(args, cp, ref, pool, args.monitor)
            rec["priority_fallback"] = 0
            run_market.record(out, f"notice_{step:02}", rec, z, args.seed, pool)
            del z
            info = run_market.summarize(rec, target)
            if args.timing:
                info["cpu_s"] = timing["median"][args.monitor]
            launches = (launches if chain else 0) + info["trials"]
            cumulative = (cumulative if chain else 0) + info["pub_capped"]
            info.update(
                notice=j or "renewal",
                step=step,
                ledger_bytes_pre=before,
                ledger_bytes=after,
                init_trials=start["trials"],
                total_trials=start["trials"] + launches,
                cumulative_publish_capped=cumulative,
                pending_end=rec["run"]["pending_end"],
                buffered_end=rec["run"]["buffered_end"],
            )
            if step == 1:
                writer = csv.DictWriter(f, fieldnames=list(info))
                writer.writeheader()
            writer.writerow(info)
            f.flush()
            print(step, j or "renewal", info["status"], info["trials"], flush=True)
            if chain:
                if not info["done"]:
                    print("Next notices blocked:", len(notices) - step)
                    break
                cp_parent = rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", choices=["frame", "wrist"])
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument(
        "--profile",
        choices=["common", "count", "random1", "random2", "random3"],
        default="common",
    )
    p.add_argument(
        "--retain",
        choices=["valid", "orders", "reset", "plus1", "plus2", "plus4"],
        default="valid",
    )
    p.add_argument("--screen", choices=["batch", "overlap", "within"], default="batch")
    p.add_argument("--monitor", choices=["inc", "full", "off"], default="inc")
    p.add_argument("--delay", choices=["0", "0.25", "0.5", "1", "2", "5"], default="1")
    p.add_argument(
        "--timing",
        action="store_true",
        help="Time full and incremental Batch checks in alternating order, one warm-up and three measured repetitions each",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument(
        "--notice",
        choices=list("abcdefghijkl"),
        help="Select one lab. Default runs all labs independently.",
    )
    group.add_argument(
        "--renewal",
        action="store_true",
        help="Renew initial orders without changing any offer",
    )
    group.add_argument(
        "--permutation",
        type=int,
        choices=range(10),
        help="Apply a sequence of twelve updates",
    )
    args = p.parse_args()
    if args.timing and (
        args.screen != "batch"
        or args.monitor == "off"
        or args.delay != "1"
        or args.profile != "common"
        or args.retain != "valid"
        or args.permutation is not None
        or args.renewal
    ):
        p.error(
            "Paired timing requires independent common-priority updates with Batch, full or incremental checks, valid evidence and delay 1."
        )
    if args.seed < 0:
        p.error("Seed must be nonnegative")
    if args.permutation is not None and args.retain != "valid":
        p.error(
            "Use valid retention for successive updates to respect the two-lifetime bound."
        )
    run(args)


if __name__ == "__main__":
    main()
