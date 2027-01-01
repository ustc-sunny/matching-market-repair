"""Twelve notifications with persistent ledgers and fresh reference orders."""

import os, sys, itertools, random, hashlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from score_pools import setup, read, g, ctrl, sha, freeze, replay, a, np, H
from launch_budget import empirical_da
from checkpoint import loadcp
import stages, alternate, frontier, evaluate as ev
from connected import target

S = Path(os.environ["DELAY_DIR"])
OUT = S / "raw/chain"
REG = S / "plan/chain.json"
D = ["frame", "wrist"]
SD = [3, 4, 5]
K = [0.005, 0.0, 0.02]
ORD = list(range(10))
ARM = ["batch", "overlap", "all", "own_overlap", "own_all"]
RET = ["keep", "booked", "none"]


# The trajectory includes initialization plus twelve notifications.
# Only the runtime guard changes. Confidence parameters remain fixed per job.
def extend():
    a.MAX_TRIALS = replay.MAX_TRIALS = 13 * H


def seq(p):
    sites = list("abcdefghijkl")
    random.Random(56291 + p).shuffle(sites)
    return "".join(sites)


def cfg(d, k, G):
    a.G = G
    pool, m = setup(d, 41000, k=k)
    assert g.K == k and g.C == 2 and g.Q == 2 and tuple("abcdefghijkl") == g.S
    return pool, m


def register():
    inputs = {}
    pool, maps = cfg("frame", 0.005, 2)
    inputs.update(replay.inputs("droid", 41000)[-1])
    for p in [
        Path(os.environ["CAMERA_DIR"]) / "pools/wrist.jsonl",
        Path("store/derived/reserve_audit/candidate.csv"),
        *[
            Path(x.__file__)
            for x in (a, ctrl, g, stages, alternate, frontier, replay, ev)
        ],
        Path(__file__),
    ]:
        inputs[str(p)] = sha(p)
    assert len(set(map(seq, ORD))) == 10
    plan = dict(
        datasets=D,
        seeds=SD,
        kappas=K,
        orders=list(map(seq, ORD)),
        maps=maps,
        arms=ARM,
        retention=RET,
        files=inputs,
        access="Split 41000. Each notice 0 to 1 once, R=last drained book. Per-period H=300000. Quota and capacity 2. Schedule RLR-P. No retries after cap or incorrect publication.",
        CS="grid delta .01 per entire path, epsilon=0. G2 normal, G13 separate retention control .005 including full keep, recalibrated from initialization. Max physical index 13H.",
        init="Build G2 init per method. Kappa has no effect on empty R. Batch init shared for batch/overlap/all, own_overlap/own_all start from own. G13 remeasure Batch initialization.",
        stream="Seed and physical stream shared across permutations. 10 permutations crossed with 3 seeds. Per edge and version draws continue after discarding evidence.",
        primary="kappa=.005 shared Batch versus Overlap, both notice types separately, full-chain completions and matched cost on jointly completed chains. Include all costs and blocked periods. Other kappa and retention as sensitivity.",
    )
    freeze(REG, plan)
    print("REGISTER", sha(REG), flush=True)


def start(job):
    d, s, G, m = job
    pool, _ = cfg(d, 0.005, G)
    p = initial_file(d, s, G, m)
    if not p.exists():
        rec, z = stages.stage(
            replay.empty(),
            frozenset(),
            replay.Draws(pool, 41000, s),
            "RLR-P",
            m,
            H,
            extra=alternate.pack,
        )
        np.save(p.with_suffix(".npy"), z)
        rec["trace_sha256"] = sha(p.with_suffix(".npy"))
        rec["plan"] = sha(REG)
        freeze(p, rec)
    rec = read(p)
    assert rec["plan"] == sha(REG)
    ev.verify(p.parent, p.stem, rec["run"], rec, 41000, s, pool)
    assert rec["run"]["resets"] == 0
    if rec["run"]["ready"] is not None:
        assert set(rec["run"]["orders"]) == empirical_da(
            {e: float(np.mean([x for x, t in pool[e, 0]])) for e in g.E}, set()
        )
    print("INIT", job, rec["run"]["status"], flush=True)


def initial_file(d, s, G, m):
    return OUT / f"init_{d}_{s}_{G}_{m}.json"


def init_path(d, s, arm):
    return initial_file(
        d, s, 13 if arm in RET else 2, arm[4:] if arm.startswith("own_") else "batch"
    )


def jobs():
    return [
        (d, s, k, p, m)
        for d, s, k, p in itertools.product(D, SD, K, ORD)
        for m in ARM + (RET if k == 0.005 else [])
    ]


def folder(job):
    d, s, k, p, m = job
    return OUT / f"{d}_{s}_{int(1000 * k)}_{p}_{m}"


def play(job):
    d, s, k, p, arm = job
    dest = folder(job)
    dest.mkdir(exist_ok=True, parents=True)
    if (dest / "path.json").exists():
        assert read(dest / "path.json")["plan"] == sha(REG)
        return
    G = 13 if arm in RET else 2
    pool, _ = cfg(d, k, G)
    method = "batch" if arm in RET else arm.removeprefix("own_")
    keep = arm if arm in ("none", "booked") else "all"
    src = init_path(d, s, arm)
    o = read(src)
    r = o["run"]
    draw = replay.Draws(pool, 41000, s)
    rows = []
    chain = hashlib.sha256()
    for t, j in enumerate(seq(p), 1):
        if r["ready"] is None or rows and rows[-1]["wrong"]:
            break
        ref = frozenset(r["orders"])
        cp = replay.fork(loadcp(o), ref, j, 1, keep)
        assert all(x.version == int(e[1] in seq(p)[:t]) for e, x in cp[0].items())
        f = dest / f"{t:02}.json"
        zfile = f.with_suffix(".npy")
        if not f.exists():
            rec, z = stages.stage(
                cp, ref, draw, "RLR-P", method, H, extra=alternate.pack
            )
            np.save(zfile, z)
            rec["trace_sha256"] = sha(zfile)
            freeze(f, rec)
            del z
        o = read(f)
        r = o["run"]
        assert (
            r["resets"] == 0
            and r["status"] in ("cap", "ready", "published_open")
            and r["reference"] == sorted(ref)
        )
        mu = {
            e: float(np.mean([x for x, lag in pool[e, int(e[1] in seq(p)[:t])]]))
            for e in g.E
        }
        truth = target(mu, ref)
        assert truth == empirical_da(mu, ref)
        wrong = int(r["orders"] is not None and sorted(truth) != r["orders"])
        rows.append(
            dict(
                step=t,
                notice=j,
                wrong=wrong,
                truth=sorted(truth),
                ready=r["ready"],
                n=r["launches"],
                pub=r["pub"],
                order=r["orders"],
                sha=sha(f),
            )
        )
    freeze(
        dest / "path.json",
        dict(
            job=job,
            init=str(src),
            init_sha=sha(src),
            plan=sha(REG),
            sequence=seq(p),
            periods=rows,
            blocked=12 - len(rows),
        ),
    )
    print("PATH", job, len(rows), sum(x["n"] for x in rows), flush=True)


def check(job):
    d, s, k, p, arm = job
    pool, _ = cfg(d, k, 13 if arm in RET else 2)
    path = folder(job)
    meta = read(path / "path.json")
    assert (
        meta["job"] == list(job)
        and meta["plan"] == sha(REG)
        and meta["sequence"] == seq(p)
    )
    src = init_path(d, s, arm)
    o = read(src)
    assert meta["init_sha"] == sha(src)
    mx = 0
    issued = 0
    for t, row in enumerate(meta["periods"], 1):
        assert o["run"]["ready"] is not None
        ref = frozenset(o["run"]["orders"])
        j = seq(p)[t - 1]
        f = path / f"{t:02}.json"
        assert sha(f) == row["sha"] and j == row["notice"]
        expected = replay.fork(
            loadcp(o), ref, j, 1, arm if arm in ("none", "booked") else "all"
        )
        o = read(f)
        r = o["run"]
        assert json.loads(json.dumps(replay.save(expected))) == o["before"]
        assert r["reference"] == sorted(ref)
        ev.verify(path, f.stem, r, o, 41000, s, pool)
        assert not row["wrong"] and (r["orders"] is None or r["orders"] == row["truth"])
        assert (
            r["ready"] == row["ready"]
            and row["n"] == r["launches"]
            and row["pub"] == r["pub"]
        )
        issued += r["launches"]
        mx = max(
            mx,
            max(
                o["after"]["offset"][e] + x["issued"]
                for e, x in o["after"]["ledger"].items()
            ),
        )
    assert len(meta["periods"]) == 12 or o["run"]["ready"] is None
    return (len(meta["periods"]), issued, mx)


if __name__ == "__main__":
    extend()
    op = sys.argv[1]
    OUT.mkdir(exist_ok=True)
    if op == "run":
        register()
    else:
        assert all(sha(Path(f)) == v for f, v in read(REG)["files"].items())
    n = int(sys.argv[2])
    with ProcessPoolExecutor(n, initializer=extend) as ex:
        if op == "run":
            list(
                ex.map(
                    start,
                    [
                        (d, s, G, m)
                        for d, s in itertools.product(D, SD)
                        for G, m in [
                            (2, "batch"),
                            (2, "overlap"),
                            (2, "all"),
                            (13, "batch"),
                        ]
                    ],
                )
            )
            small = [("frame", 3, 0.005, 0, "batch"), ("wrist", 3, 0.005, 0, "overlap")]
            list(ex.map(play, small))
            print("SMOKE", list(ex.map(check, small)), flush=True)
            tasks = jobs()
            random.Random(5012).shuffle(tasks)
            list(ex.map(play, tasks))
            print("COMPLETE", len(tasks), flush=True)
        elif op == "check":
            result = list(ex.map(check, jobs()))
            print(
                "PASS",
                len(result),
                np.sum(result, axis=0)[:2],
                max(m for _, _, m in result),
            )
        else:
            raise ValueError(op)
