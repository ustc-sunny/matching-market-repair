"""External control with per-launch training. No access to oracle tables in workers."""

from alternate import pack
from stages import stage
from replay import g, sha, freeze
import adaptive as a, replay
from pathlib import Path
from concurrent import futures as fut
import numpy as np

D = Path("store/air_control")
RULES = ["RLR-P", "Width-P"]
import air_online as air
import csv


def aircell(item):
    m, seed, policy, method = item
    g.robo()
    a.configure()
    raw = air.read_data()
    parts = air.prepare(raw, m)
    root = D / "air" / f"{m}_{seed}_{policy}_{method}"
    root.mkdir(parents=True, exist_ok=True)

    def stage_air(tag, cp, R):
        fees = []

        def draw(e, v, k):
            y, abc, x0, x1, elapsed = air.sample(parts, m, seed, e, v, k)
            fees.append((e, v, k, *abc, x0, x1, y, elapsed))
            return 0, (y, 0)

        rec, z = stage(cp, R, draw, policy, method, 10000, extra=pack)
        assert len(fees) == len(z) and rec["run"]["pub"] == rec["run"]["ready"]
        trace = root / (tag + ".npy")
        np.save(trace, z)
        fee = root / (tag + ".csv")
        with fee.open("x") as f:
            w = csv.writer(f)
            w.writerow("edge year k a b c L0 L score ns".split())
            w.writerows(fees)
        rec.update(trace_sha256=sha(trace), fee_sha256=sha(fee))
        freeze(root / (tag + ".json"), rec)
        print(
            root.name, tag, rec["run"]["status"], len(z), rec["run"]["pub"], flush=True
        )
        return rec

    init = replay.empty()
    for e in g.E:
        init[0][e].version = 2013
    raw = stage_air("initial", init, frozenset())["run"]
    for j in g.S:
        if raw["ready"] is None:
            freeze(
                root / (j + ".json"),
                dict(run=dict(status="blocked", ready=None, pub=None, launches=0)),
            )
            continue
        R = frozenset(raw["orders"])
        stage_air(j, replay.fork(init, R, j, 2014), R)
    (root / "DONE").write_text("complete")


if __name__ == "__main__":
    (D / "reports").mkdir(parents=True, exist_ok=True)
    cells = [
        (m, s, rule, method)
        for m in range(4)
        for s in range(3)
        for rule in RULES
        for method in ("all", "overlap", "batch")
    ]
    freeze(
        D / "plan/air.json",
        dict(
            cells=cells,
            source=sha(Path(air.__file__)),
            data=sha(Path("store/raw/beijing.zip")),
            script=sha(Path(__file__)),
            cap=10000,
            delay=0,
            trial="Two uncached fits per issue; physical index for paired draws; no sealed year; full graph stopping; zero delay",
        ),
    )
    with fut.ProcessPoolExecutor(4) as ex:
        list(ex.map(aircell, cells))
    print("AIR COMPLETE")
