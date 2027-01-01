"""Compare Camera allocations after replacing whole rows of validation scores."""

import argparse
import csv
import math
from pathlib import Path

from droid_results import da

WORK = Path("store/evaluation")
TASKS = {"A": "folding", "B": "moving", "C": "pressing", "D": "wiping"}
PANELS = {"V": "", "T": "ABCD", "P": "B", "Q": "ACD"}
CAPACITY = 2
BONUS = 0.005


def labels(values):
    return " ".join(sorted(values))


def load_scores(path):
    scores = {}
    with path.open(newline="", encoding="utf8") as f:
        for row in csv.DictReader(f):
            edge, version = row["edge"], row["version"]
            pair = float(row["validation"]), float(row["test"])
            if len(edge) != 2 or edge[0] not in TASKS or (edge, version) in scores:
                raise ValueError(f"Invalid or duplicate key: {edge}, {version}")
            if not all(math.isfinite(x) and -1 <= x <= 1 for x in pair):
                raise ValueError(f"Invalid score: {edge}, {version}")
            scores[edge, version] = pair
    edges = sorted({e for e, v in scores})
    if len(edges) != 23 or len({e[1] for e in edges}) != 12 or set(scores) != {
        (e, version) for e in edges for version in ("raw", "wrist_off")
    }:
        raise ValueError("Expected paired raw and wrist_off scores for all DROID offers")
    return edges, scores


def allocate(mu, reference):
    return da(mu, reference, cap=CAPACITY, bonus=BONUS)[0]


def blocking_edges(mu, reference, orders):
    """Evaluate the original orders using common provider priorities."""
    def key(e):
        return -mu[e] - BONUS * (e in reference), e

    blocks = set()
    for e in set(mu) - orders:
        if mu[e] <= 0:
            continue
        held = [h for h in orders if h[0] == e[0]]
        served = [h for h in orders if h[1] == e[1]]
        if len(held) == CAPACITY and key(e) >= max(map(key, held)):
            continue
        if len(served) < CAPACITY or e[0] < max(h[0] for h in served):
            blocks.add(e)
    return blocks


def analyze(path):
    edges, scores = load_scores(path)
    reference = allocate({e: scores[e, "raw"][0] for e in edges}, set())
    notices, buyers, summary = [], [], []
    for source in sorted({e[1] for e in edges}):
        pairs = {e: scores[e, "wrist_off" if e[1] == source else "raw"] for e in edges}
        base = allocate({e: pair[0] for e, pair in pairs.items()}, reference)
        row = dict(source=source, reference=labels(reference), orders_old=len(base))
        for panel, test in PANELS.items():
            mu = {e: pair[int(e[0] in test)] for e, pair in pairs.items()}
            orders = allocate(mu, reference)
            blocks = blocking_edges(mu, reference, base)
            assert not blocking_edges(mu, reference, orders)
            changed = {e[0] for e in orders ^ base}
            fields = dict(
                allocation=labels(orders), old_positive=sum(mu[e] > 0 for e in base),
                blocking_edges=labels(blocks), blocking_pairs=len(blocks),
                retained=len(base & orders), dropped=len(base - orders), added=len(orders - base),
                changed=int(orders != base), buyer_ids=labels(changed), changed_buyers=len(changed),
            )
            row.update({f"{panel}_{key}": x for key, x in fields.items()})
            for i, task in TASKS.items():
                before = {e[1] for e in base if e[0] == i}
                after = {e[1] for e in orders if e[0] == i}
                local = {e for e in blocks if e[0] == i}
                buyers.append(dict(
                    source=source, panel=panel, buyer=i, task=task,
                    scores="test" if i in test else "validation",
                    before=labels(before), after=labels(after), added=labels(after - before),
                    dropped=labels(before - after), changed=int(before != after),
                    blocking_edges=labels(local), blocking_pairs=len(local),
                ))
        row["PT_same_blocks"] = int(row["P_blocking_edges"] == row["T_blocking_edges"])
        row["PT_same_allocation"] = int(row["P_allocation"] == row["T_allocation"])
        notices.append(row)

    for panel, test in PANELS.items():
        r = dict(panel=panel, test_rows=test, notices=len(notices),
                 orders_old=sum(x["orders_old"] for x in notices),
                 buyer_notices=len(TASKS) * len(notices))
        for key in ("changed", "old_positive", "retained", "dropped", "added",
                    "blocking_pairs", "changed_buyers"):
            r[key] = sum(x[f"{panel}_{key}"] for x in notices)
        for i, task in TASKS.items():
            r[f"{task}_changed"] = sum(i in x[f"{panel}_buyer_ids"] for x in notices)
        for metric, field in (("blocks", "blocking_edges"), ("allocation", "allocation")):
            r[f"same_{metric}_as_T"] = sum(
                x[f"{panel}_{field}"] == x[f"T_{field}"] for x in notices
            )
        summary.append(r)
    return notices, buyers, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=WORK / "panel_scores.csv")
    parser.add_argument("--out", type=Path, default=WORK / "rows")
    args = parser.parse_args()
    tables = analyze(args.scores)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in zip(("panel_rows_by_notice", "panel_buyer_changes", "panel_summary"), tables):
        path = args.out / f"{name}.csv"
        with path.open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(path)


if __name__ == "__main__":
    main()
