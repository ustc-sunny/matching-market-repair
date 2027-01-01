"""Replay a connected market from locally measured DROID scores and durations."""

import argparse
import csv
import json
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from market import build, catalog, da, encode, save
from witness import diagnose


if not __debug__:
    raise RuntimeError("Run with Python assertions enabled.")


def write_csv(path, records):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def execute(path, executable, data, probe=False):
    path.mkdir()
    cmd = [str(executable)]
    if probe:
        cmd.append("--entry-only")
    with (path / "engine.log").open("xb") as log:
        subprocess.run(cmd, cwd=path, input=data, stdout=log, check=True)

    def ledger(file):
        return [list(map(float, row.split())) for row in (path / file).read_text().splitlines()]

    return json.loads((path / "engine.log").read_bytes()), ledger("initial.tsv"), ledger("final.tsv")


def validate(path, engine, initial, final, target, args):
    """Check the full allocation, drains, interval nesting and truncated phases."""
    phases = [json.loads(line) for line in (path / "stages.jsonl").read_text().splitlines()]
    issued = engine["new_trials"]
    pub = engine["t_publish_raw"]
    assert engine["answer"] == (target if pub >= 0 else [])
    assert len(initial) == len(final) == args.buyers * args.degree
    assert all(a[0] + b[10] == b[0] and -1 <= a[3] <= b[3] <= b[5] <= b[6] <= b[4] <= a[4] <= 1
               for a, b in zip(initial, final))
    assert sum(row[10] for row in final) == issued == sum(p["issued"] for p in phases)
    assert 0 <= issued <= args.cap and len(phases) == engine["phases"]
    assert all(p["complete"] for p in phases[:-1])
    last = 0
    for phase in phases:
        assert phase["start"] == last and phase["complete"] == (phase["issued"] == phase["planned"])
        last = phase["last_return"]
    assert last == engine["last_round"]
    if phases:
        assert phases[-1]["launch_digest"] == engine["trace_hash"]
        assert phases[-1]["release_digest"] == engine["release_hash"]
    uncommitted = phases[-1]["issued"] if phases and not phases[-1]["complete"] and issued == args.cap else 0
    assert sum(row[9] for row in final) == sum(row[0] for row in initial) + issued - uncommitted
    if pub >= 0:
        assert engine["last_launch"] <= pub <= last and engine["issued_at_publish"] == issued
        assert engine["stop_reason"] == "published" and engine["proof_code"] in range(1, 4 + args.midpoint)
    else:
        assert engine["stop_reason"] == "new_issue_cap" and issued == args.cap == engine["monitor_checks"]


def run_graph(task):
    args, replica = task
    path = args.out / f"r{replica:02d}"
    path.mkdir()
    n, k = args.buyers, args.degree
    base, past, same, w0 = build(args.pool, n, k, replica, "none")
    graph, old, truth, w1 = build(args.pool, n, k, replica, args.notice)
    assert same == old == past and base["source"] == graph["source"] == args.pool_sha
    reference = graph["reference"]
    assert reference == base["reference"] == da(graph, past, [])
    m0 = da(graph, past, reference)
    m1 = da(graph, truth, reference)
    changed = {e for e, edge in enumerate(graph["edges"]) if edge[5]}
    for e, edge in enumerate(graph["edges"]):
        assert edge[:5] == base["edges"][e][:5] and edge[6] == base["edges"][e][6]
        if e not in changed:
            assert edge == base["edges"][e] and w0[e] == w1[e]
    save(path / "targets.json.gz", dict(reference=reference, renewal=m0, repair=m1,
                                        old_means=past, new_means=truth, changed=sorted(changed)))
    entry = dict(replica=replica, seed=graph["seed"], notice=args.notice, changed_edges=len(changed),
                 renewal_changes_order=int(m0 != reference), repair_changes_order=int(m1 != reference),
                 repair_changes_target=int(m1 != m0))
    executable = args.out / "engine"
    branches = {
        "old": (dict(base, reference=[]), past, w0, reference),
        "renewal": (base, past, w0, m0),
        "repair": (graph, truth, w1, m1),
    }
    # No selection occurs at entry, so these three checks are shared by both methods.
    histories = {}
    for name, (g, mu, weights, target) in branches.items():
        data = encode(g, past, weights, args, "Batch")
        probe, histories[name], _ = execute(path / ("entry_" + name), executable, data, probe=True)
        assert probe["new_trials"] == probe["last_round"] == probe["phases"] == 0
        assert probe["planner_checks"] == 1 and probe["t_publish_raw"] in (-1, 0)
        entry["entry_" + name] = int(probe["t_publish_raw"] == 0)
        assert probe["answer"] == (target if entry["entry_" + name] else [])
    assert histories["old"] == histories["renewal"]
    assert histories["repair"] == [[0, 0, 0, -1, 1] if i in changed else row
                                    for i, row in enumerate(histories["old"])]
    save(path / "entry.json", entry)
    results = []
    if args.entry_only:
        return entry, results

    for name in ("renewal", "repair"):
        if args.only and args.only != name:
            continue
        g, mu, weights, target = branches[name]
        for method in ("Batch", "Overlap"):
            folder = path / (name + "_" + method)
            data = encode(g, past, weights, args, method)
            engine, initial, final = execute(folder, executable, data)
            assert initial == histories[name]
            assert (engine["t_publish_raw"] == 0) == bool(entry["entry_" + name])
            validate(folder, engine, initial, final, target, args)
            save(folder / "graph.json.gz", g)
            save(folder / "ledger.json.gz", dict(
                initial=initial, final=final, target=target,
                columns="count mean W plan_lo plan_hi mon_lo mon_hi raw_lo raw_hi committed newly_issued exact".split(),
                initial_columns="count mean W plan_lo plan_hi".split()))
            published = engine["t_publish_raw"] >= 0
            box = [row[5:7] for row in final]
            diagnostic = dict(uncertainty_class="published")
            if not published:
                diagnostic = diagnose(g, box, past, mu)
                save(folder / "diagnostic.json.gz", diagnostic)
            shared = [int(row[10]) for e, row in enumerate(final) if e not in changed]
            row = dict(replica=replica, seed=g["seed"], branch=name, method=method,
                       status="done" if published else "unpublished", issued=engine["new_trials"],
                       issued_shared_U=sum(shared), touched_shared_U=sum(x > 0 for x in shared),
                       publish=engine["t_publish_raw"] if published else "NA",
                       ready=engine["last_round"] if published else "NA",
                       last_return=engine["last_round"], proof=engine["proof_code"],
                       covered=all(lo <= y <= hi for (lo, hi), y in zip(box, mu)),
                       uncertainty=diagnostic["uncertainty_class"],
                       trace_hash=engine["trace_hash"], release_hash=engine["release_hash"])
            save(folder / "result.json", row)
            results.append(row)
    return entry, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    camera = Path(os.environ.get("CAMERA_DIR", "store/camera"))
    parser.add_argument("--pool", type=Path, default=camera / "pools/wrist.jsonl")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument("--buyers", type=int, choices=[10, 25, 50, 100, 200, 500], default=50)
    parser.add_argument("--degree", type=int, choices=[5, 10], default=5)
    parser.add_argument("--replica", type=int, nargs="+", default=[1], choices=range(1, 11))
    parser.add_argument("--notice", choices=["one", "pct10"], default="one")
    parser.add_argument("--history", choices=["0", "1024", "4096", "16384", "65536", "exact"], default="4096")
    parser.add_argument("--cap", type=int, help="Market-wide new trials, default 65536 per buyer")
    parser.add_argument("--entry-only", action="store_true", help="Check all three starts without new trials")
    parser.add_argument("--only", choices=["renewal", "repair"], help="Default runs both branches")
    parser.add_argument("--midpoint", action="store_true", help="Enable the optional midpoint check")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel graphs")
    args = parser.parse_args()
    if args.cap is None:
        args.cap = 65536 * args.buyers
    if args.jobs < 1 or not 1 <= args.cap <= 262144 * args.buyers:
        parser.error("Use positive jobs and a launch cap from 1 through 262144 times the buyer count")
    if len(set(args.replica)) != len(args.replica):
        parser.error("Each replica must be unique")
    if not args.pool.is_file():
        parser.error("Missing DROID pool. Run python -m wrist or supply --pool.")
    args.pool_sha = catalog(args.pool)[2]
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "settings.json", {k: v for k, v in vars(args).items() if k not in ("out", "pool")})
    source = Path(__file__).resolve().with_name("driver.cpp")
    subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off",
                    str(source), "-o", str(args.out / "engine")], check=True)
    entries, rows = [], []
    with ProcessPoolExecutor(max_workers=min(args.jobs, len(args.replica))) as workers:
        for entry, results in workers.map(run_graph, [(args, i) for i in args.replica]):
            entries.append(entry)
            rows.extend(results)
            print("Checked replica", entry["replica"], entry["seed"], flush=True)
    write_csv(args.out / "entry.csv", entries)
    if rows:
        write_csv(args.out / "summary.csv", rows)


if __name__ == "__main__":
    main()
