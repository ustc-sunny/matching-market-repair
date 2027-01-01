"""Two decisions on one Bernoulli market with persistent evidence."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import frontier
import graph as g
import numpy as np
import repair as ctrl
from renewal_oracle import da

if not __debug__:
    raise RuntimeError("Enable assertions for the audit.")
T_CONF = 1 << 31
FIXED = frozenset("AZ BW CY DX DW".split())
U = FIXED | {"AY", "BX", "CZ"}
V = FIXED | {"AX", "BY", "CZ"}
PRIORITY = dict(X="DBCA", Y="CAB", Z="AC", W="BD")


def dump(x):
    return json.dumps(x, separators=(",", ":"), sort_keys=True, allow_nan=False)


def sha(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(dump(value) + "\n")
    tmp.replace(path)


def two_dates(eta, sign):
    assert sign in ("plus", "minus") and 0 < eta < 0.01
    mu = dict.fromkeys(FIXED, 1.0) | dict(
        AX=0.80,
        BY=0.80,
        AY=0.40,
        BX=0.40,
        CZ=0.55,
        CX=0.65 + (eta if sign == "plus" else -eta),
    )
    g.setup(mu, PRIORITY, cap=2, q=2, bonus=0.10)
    first = da(mu, frozenset())
    second = da(mu, first)
    assert first == U and second == (U if sign == "plus" else V)
    return mu


def kl(p, q):
    return p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))


def decide(box, ref, count):
    """Input contains only the planner archive and reference, no cap, eta or sign."""

    m, proof = g.certify(box, ref)
    if m is not None:
        return m, proof, {}, []
    active = frontier.frontier(box, ref)
    assert active
    z = 1 << min(count[e] for e in active).bit_length()
    demand = {e: z - count[e] for e in sorted(active) if z > count[e]}
    assert demand and all(d == max(1, count[e]) for e, d in demand.items())
    return None, None, demand, sorted(active)


def move(box, count, total, success, demand, logconf):
    resets = 0
    for e, d in demand.items():
        assert 0 <= success[e] <= d
        count[e] += d
        total[e] += success[e]
        assert 1 <= count[e] <= T_CONF
        mean = total[e] / count[e]
        radius = 0.5 * math.sqrt(2 * logconf / count[e])
        raw = max(-1.0, mean - radius), min(1.0, mean + radius)
        lo, hi = max(raw[0], box[e][0]), min(raw[1], box[e][1])
        if lo > hi:
            resets += 1
            lo, hi = raw
        box[e] = lo, hi
    return resets


def log_factor(delta, size):
    return math.log(2) + math.log(size) + 2 * math.log(T_CONF) - math.log(delta)


def simulate(mu, seed, delta, cap, bank=None, explicit=False):
    # A generator per pair, seeded without sign, period or confidence parameter.
    # Advancement from any positive count m always takes m fresh draws on that pair.
    streams = {e: np.random.default_rng([718, seed, ord(e[0]), ord(e[1])]) for e in g.E}
    count = dict.fromkeys(g.E, 0)
    total = dict.fromkeys(g.E, 0)
    box = dict.fromkeys(g.E, (-1.0, 1.0))
    logconf = log_factor(delta, len(g.E))
    ref = frozenset()
    dates = []
    phases = []
    resets = 0
    for period in (1, 2):
        before = count.copy()
        elapsed = nphase = 0
        while True:
            m, proof, demand, active = decide(box, ref, count)
            if m is not None:
                break
            if any(count[e] + d > cap for e, d in demand.items()):
                break
            nrounds = g.T(demand)
            if bank is None:
                success = {
                    e: int(streams[e].binomial(d, mu[e])) for e, d in demand.items()
                }
            elif explicit:
                # Tiny regression only: pre-generated individual observations in actual quota rounds.
                seen = Counter()
                success = Counter()
                rn = 0
                for batch in ctrl.pack(demand):
                    rn += 1
                    assert len(set(batch)) == len(batch)
                    assert max(Counter("".join(batch)).values(), default=0) <= g.Q
                    for e in batch:
                        success[e] += int(bank[e][count[e] + seen[e]])
                        seen[e] += 1
                assert rn == nrounds and dict(seen) == demand
                success = dict(success)
            else:
                success = {
                    e: int(bank[e][count[e] : count[e] + d].sum())
                    for e, d in demand.items()
                }
            resets += move(box, count, total, success, demand, logconf)
            nphase += 1
            elapsed += nrounds
            phases.append(
                dict(
                    period=period,
                    phase=nphase,
                    active=active,
                    demand=demand,
                    successes=success,
                    rounds=nrounds,
                    planner_hash=sha(box),
                )
            )
        goal = da(mu, ref)
        correct = m == goal if m is not None else None
        stats = dict(
            period=period,
            reference=sorted(ref),
            reference_hash=sha(sorted(ref)),
            goal=sorted(goal),
            orders=None if m is None else sorted(m),
            correct=correct,
            done=bool(correct),
            drained=True,
            certificate=proof,
            phases=nphase,
            analytical_launch_rounds=elapsed,
            stop_reason="per_edge_cap"
            if m is None
            else ("certified" if correct else "wrong"),
            new_trials=sum(count.values()) - sum(before.values()),
            cx_new=count["CX"] - before["CX"],
            cx_cumulative=count["CX"],
            total_trials=sum(count.values()),
            counts=count.copy(),
            sums=total.copy(),
            planner=box.copy(),
        )
        dates.append(stats)
        if not correct:
            break
        ref = m
    return dates, phases, resets


@lru_cache(None)
def check_blocks():
    summaries = []
    for eta in (0.009, 0.007, 0.005, 0.003, 0.001):
        for sign in ("plus", "minus"):
            mu = two_dates(eta, sign)
            cap = 512
            bank = {
                e: np.random.default_rng([7189, i]).binomial(1, mu[e], cap)
                for i, e in enumerate(g.E)
            }
            agg = simulate(mu, 123, 0.05, cap, bank)
            stream = simulate(mu, 123, 0.05, cap, bank, True)
            assert agg == stream and len(agg[1]) >= 5
            assert (
                sum(sum(x["demand"].values()) for x in agg[1])
                == agg[0][-1]["total_trials"]
            )
            summaries.append(
                dict(sign=sign, eta=eta, phases=len(agg[1]), digest=sha(agg))
            )
    assert math.isfinite(log_factor(0.01, 11))
    return summaries


def run_case(eta, sign, seed, delta, out):
    cap = 1 << math.ceil(math.log2(2048 / eta**2))
    assert cap <= T_CONF
    mu = two_dates(eta, sign)
    desc = dict(
        seed=seed,
        eta=eta,
        sign=sign,
        means=mu,
        priorities=PRIORITY,
        delta=delta,
        cap=cap,
        t_conf=T_CONF,
        bonus=0.10,
        quanta=2,
        sigma=0.5,
        logconf=log_factor(delta, len(mu)),
        sampler="independent binomial increments on per-edge dyadic blocks",
        rng="PCG64; seed array [718,seed,ord(buyer),ord(supplier)]",
        numpy=np.__version__,
    )
    before = time.process_time()
    dates, phases, resets = simulate(mu, seed, delta, cap)
    cpu = time.process_time() - before
    trace = dict(inputs=desc, periods=dates, phases=phases, intersection_resets=resets)
    tmp = out / "path.json.gz.part"
    tmp.write_bytes(gzip.compress(dump(trace).encode(), compresslevel=3, mtime=0))
    tmp.replace(out / "path.json.gz")
    first = dates[0]
    second = dates[1] if len(dates) == 2 else {}
    done = len(dates) == 2 and all(x["done"] for x in dates)
    wrong = any(x["correct"] is False for x in dates)
    return dict(
        execution_status="ok",
        input_hash=sha(desc),
        trace_hash=sha(trace),
        graph_id="two_dates",
        edge_count=len(mu),
        seed=seed,
        sign=sign,
        eta=eta,
        delta=delta,
        n=4,
        provider_count=4,
        changed_edges=0,
        history_per_edge=0,
        G=1,
        t_conf=T_CONF,
        ci_rule="finite_prefix_sigma0.5",
        cap=cap,
        screen="Batch",
        monitor="off",
        periods=dates,
        new_trials=dates[-1]["total_trials"],
        phases=len(phases),
        trials_first=first["new_trials"],
        trials_second=second.get("new_trials"),
        cx_first=first["cx_new"],
        cx_second=second.get("cx_new"),
        cx_total=dates[-1]["cx_cumulative"],
        success_first=first["done"],
        success_second=second.get("done"),
        correct=False if wrong else True if done else None,
        drained=True,
        done=done,
        publication_status="correct_ready"
        if done
        else ("wrong" if wrong else "unpublished"),
        stop_reason=dates[-1]["stop_reason"],
        target_source="specified_Bernoulli_means",
        allocation_hash=sha([p["orders"] for p in dates]),
        simulation_cpu_s=cpu,
        intersection_resets=resets,
        kl_reference=kl(1 - delta, delta) / kl(0.65 + eta, 0.65 - eta)
        if sign == "plus"
        else None,
        direction="exchange"
        if second.get("orders") == sorted(V)
        else "renew"
        if second.get("orders") == sorted(U)
        else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        help="New output directory. If omitted, only run the sampler checks.",
    )
    parser.add_argument(
        "--seed", type=int, choices=range(30000, 30100), metavar="30000..30099"
    )
    args = parser.parse_args()
    if args.output is None and args.seed is not None:
        parser.error("--seed requires --output")
    print("Bernoulli block vs individual draw checks", len(check_blocks()))
    if args.output is None:
        return

    args.output.mkdir(exist_ok=False, parents=True)
    seeds = range(30000, 30100) if args.seed is None else [args.seed]
    jobs = itertools.product(
        seeds, (0.009, 0.007, 0.005, 0.003, 0.001), (0.1, 0.05, 0.01), ("plus", "minus")
    )
    count = completed = 0
    with (args.output / "paths.csv").open("x", newline="") as f:
        for seed, eta, delta, sign in jobs:
            out = args.output / f"{seed}_{eta}_{delta}_{sign}"
            out.mkdir()
            row = run_case(eta, sign, seed, delta, out)
            write(out / "result.json", row)
            del row["periods"]
            if not count:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            count += 1
            completed += int(row["done"])
    print(f"{completed}/{count} completed both dates. See {args.output / 'paths.csv'}")


if __name__ == "__main__":
    main()
