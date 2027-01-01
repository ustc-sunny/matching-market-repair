"""Replay independent single and simultaneous changes from a common drained ledger."""

import argparse
import collections
import hashlib
import itertools
import json
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import alternate
import graph as g
import numpy as np
import pandas as pd
import replay
import stages
from launch_budget import empirical_da
from score_pools import setup
from prepare import TASKS, sha

ROOT = Path("store/controls")
H = 300_000
SELECTORS = ("batch", "overlap", "all", "reset")


def catalog(seed):
    """Twelve circular windows for each partial update and one full reset."""
    order = list("abcdefghijkl")
    random.Random(75843 + seed).shuffle(order)
    for k in (1, 3, 6, 9, 12):
        masks = [
            "".join(sorted((order * 2)[b : b + k])) for b in range(12 if k < 12 else 1)
        ]
        assert len(set(masks)) == len(masks)
        assert set(collections.Counter("".join(masks)).values()) == {k if k < 12 else 1}
        yield from masks


def add_versions(pool, split):
    """Add measured Y (external restored) and Z (wrist removed) pools."""
    folder = ROOT / "versions"
    protocol = json.loads((folder / "plan/protocol.json").read_text())
    for name, expected in protocol["inputs"].items():
        assert sha(Path(name)) == expected, name
    for buyer, task in zip("ABC", TASKS):
        path = folder / "raw" / (task + ".jsonl")
        assert (
            sha(path)
            == json.loads((folder / "plan" / (task + ".json")).read_text())["sha256"]
        )
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["split"] != split:
                continue
            assert row["task"] == task and row["provider"] in ("Y1", "Z1")
            assert row["duration_ns"] == sum(
                row[key + "_ns"]
                for key in ("ref_fit", "aug_fit", "ref_eval", "aug_eval")
            )
            assert row["delay"] == (row["duration_ns"] - 1) // 1_000_000 >= 0
            assert row["score"] == (row["L0"] - row["L"]) / (
                row["L0"] + row["L"] + 1e-8
            )
            batches = pool.setdefault((buyer + row["provider"][0], 1), [None] * 30)
            index = row["batch"]
            assert 0 <= index < 30 and batches[index] is None
            batches[index] = (row["score"], row["delay"])
    assert len(pool) == 18 and all(None not in entries for entries in pool.values())


def target(pool, mask, reference):
    """Evaluator-only DA. Independently check the result by requeuing displaced buyers."""
    mu = {e: float(np.mean([v for v, _ in pool[e, int(e[1] in mask)]])) for e in g.E}
    pref = {
        i: sorted(
            (e for e in g.buy[i] if mu[e] > 0),
            key=lambda e: (mu[e] + g.K * (e in reference), -ord(e[1])),
        )
        for i in g.B
    }
    held = {j: [] for j in g.S}
    num = collections.Counter()
    todo = collections.deque(g.B)
    while todo:
        i = todo.popleft()
        while num[i] < g.C and pref[i]:
            e = pref[i].pop()
            j = e[1]
            held[j].append(e)
            num[i] += 1
            if len(held[j]) > g.C:
                x = max(held[j], key=g.rank.get)
                held[j].remove(x)
                num[x[0]] -= 1
                if x != e:
                    todo.append(x[0])
    goal = frozenset(e for edges in held.values() for e in edges)
    assert goal == empirical_da(mu, reference)
    return goal


def branch(initial, reference, mask, selector):
    cp = initial
    for j in mask:
        cp = replay.fork(cp, reference, j, 1)
    if selector in ("reset", "booked"):
        cp = replay.fork(
            cp, reference, keep="none" if selector == "reset" else "booked"
        )
    for e, edge in cp[0].items():
        assert edge.version == int(e[1] in mask)
        if edge.version:
            assert cp[1][e] == edge.issued == edge.pre == edge.can == 0
        else:
            assert cp[1][e] + edge.issued == initial[0][e].issued + initial[1][e]
            if selector == "reset" or (selector == "booked" and e not in reference):
                assert edge.issued == 0
    return cp


def evaluate(cp, reference, selector, pool, split, seed, expected):
    retained = sum(edge.can for edge in cp[0].values())
    method = "batch" if selector in ("reset", "booked") else selector
    record, trace = stages.stage(
        cp,
        reference,
        replay.Draws(pool, split, seed),
        "RLR-P",
        method,
        H,
        extra=alternate.pack,
    )
    r = record["run"]
    assert not r["resets"] and r["status"] in ("ready", "cap", "published_open")
    assert len(trace) == r["launches"] and (r["orders"] is None) == (r["pub"] is None)
    correct = r["pub"] is not None and set(r["orders"]) == expected
    done = correct and r["ready"] is not None
    if r["pub"] is not None:
        assert np.all(trace[:, 0] <= r["pub"])
        end = max(r["pub"], int(trace[:, 5].max(initial=0)))
        assert r["ready"] == (end if end <= H else None)
    assert all(r["ready"] is None or e.can == e.pre == e.issued for e in cp[0].values())
    return dict(
        selector=selector,
        trials=r["launches"],
        retained=retained,
        status=r["status"],
        correct=int(correct),
        done=int(done),
        wrong=int(r["pub"] is not None and not correct),
        pub_raw=r["pub"],
        ready_raw=r["ready"],
        publish=r["pub"] if correct else H,
        ready=r["ready"] if done else H,
        cpu_s=r["controller_s"],
        pending=r["pending_pub"],
        answer=" ".join(r["orders"] or []),
        goal=" ".join(sorted(expected)),
        trace=hashlib.sha256(trace.tobytes()).hexdigest(),
        alias=0,
    )


def replay_seed(job):
    data, split, seed = job
    pool, _ = setup(data, split)
    if data == "robo":
        add_versions(pool, split)
        masks = ("X", "Y", "Z", "XY", "XZ", "YZ", "XYZ")
    else:
        assert "".join(g.S) == "abcdefghijkl"
        masks = tuple(catalog(seed))
    assert g.C == g.Q == 2 and g.K == 0.005
    initial = replay.empty()
    start = evaluate(
        initial, frozenset(), "batch", pool, split, seed, target(pool, "", frozenset())
    )
    if not start["done"]:
        raise RuntimeError(
            f"Cannot form a correct drained checkpoint for {job}: {start}"
        )
    reference = frozenset(start["answer"].split())
    rows = []
    for mask in masks:
        batch = None
        goal = target(pool, mask, reference)
        selectors = SELECTORS + (
            ("booked",) if data == "frame" and len(mask) == 1 else ()
        )
        for selector in selectors:
            cp = branch(initial, reference, mask, selector)
            if len(mask) == len(g.S) and selector == "reset" and data != "robo":
                # The DROID protocol counts the same full-reset branch only once.
                assert replay.save(cp) == replay.save(
                    branch(initial, reference, mask, "batch")
                )
                assert batch is not None
                result = dict(batch, selector="reset", alias=1)
            else:
                result = evaluate(cp, reference, selector, pool, split, seed, goal)
            if selector == "batch":
                batch = result
            elif len(mask) == len(g.S) and selector == "reset":
                assert result["trace"] == batch["trace"]
            rows.append(
                dict(
                    workload=data,
                    split=split,
                    seed=seed,
                    mask=mask,
                    changed=len(mask),
                    initial=start["trials"],
                    reference=start["answer"],
                    **result,
                )
            )
    print(data, split, seed, len(rows), "branches", flush=True)
    return rows


def report(rows, mode):
    frame = pd.DataFrame(rows)
    keys = ["workload", "split", "seed", "mask", "selector"]
    assert not frame.duplicated(keys).any()
    assert len(frame) == (840 if mode == "robo" else 7 * (2 * 49 * 4 + 12))
    out = ROOT / mode
    out.mkdir(parents=True, exist_ok=True)
    frame.sort_values(keys).to_csv(out / "paths.csv", index=False)
    metrics = [
        "trials",
        "correct",
        "done",
        "wrong",
        "publish",
        "ready",
        "cpu_s",
        "retained",
    ]
    unit = "split" if mode == "robo" else "seed"
    groups = ["workload", "changed", "selector"]
    units = frame.groupby(groups + [unit])[metrics].mean()
    units.to_csv(out / "units.csv")
    summary = units.groupby(level=groups).mean()
    summary.to_csv(out / "summary.csv")
    print(summary.round(3))
    if mode == "robo":
        ids = ["mask", "selector"]
        by_split = frame.groupby(ids + ["split"])[metrics].mean()
        by_split.groupby(level=ids).mean().to_csv(out / "notices.csv")
    comparisons = []
    for (data, k), part in frame.groupby(["workload", "changed"]):
        indexed = part.set_index(["split", "seed", "mask", "selector"]).sort_index()
        base = indexed.xs("batch", level="selector")
        for selector in sorted(set(part.selector) - {"batch"}):
            other = indexed.xs(selector, level="selector")
            assert base.index.equals(other.index)
            comparisons.append(
                dict(
                    workload=data,
                    changed=k,
                    comparator=selector,
                    pairs=len(base),
                    both=(base.done * other.done).sum(),
                    less=(base.trials < other.trials).sum(),
                    tied=(base.trials == other.trials).sum(),
                    more=(base.trials > other.trials).sum(),
                    same_trace=(base.trace == other.trace).sum(),
                    savings_pct=100 * (1 - base.trials.sum() / other.trials.sum())
                    if other.trials.sum()
                    else None,
                )
            )
    pd.DataFrame(comparisons).to_csv(out / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("droid", "robo"))
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "droid":
        jobs = itertools.product(("frame", "wrist"), [41000], range(3, 10))
    else:
        jobs = itertools.product(["robo"], range(41000, 41010), range(3))
    with ProcessPoolExecutor(args.workers) as pool:
        report(
            [row for group in pool.map(replay_seed, jobs) for row in group], args.mode
        )
