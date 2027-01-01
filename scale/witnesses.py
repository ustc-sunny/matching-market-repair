"""Read-only audit of higher-budget terminal boxes with the endpoint witness family."""

import os, sys
from pathlib import Path
from finite_history import *

Z = T
sys.setrecursionlimit(5000)


def witness(job, h):
    new, ref, goal, truth, prior, Y, D, src = d.dataset(*job[:3])
    rec = read(path(job, h))
    z = np.array(rec["ledger"], np.float64)
    assert d.dig(z) == rec["run"]["state"] and rec["goal"] == sorted(goal)
    box = {e: tuple(z[k, 5:7]) for k, e in enumerate(g.E)}
    assert all(l <= truth[e] <= u for e, (l, u) in box.items())

    def encode(s):
        return " ".join(
            str(ord(e[0]) - 0x4000) + "/" + str(ord(e[1]) - 0x7000) for e in sorted(s)
        )

    row = dict(
        cap=h,
        buyers=job[0],
        seed=job[1],
        method=job[-1],
        state=rec["run"]["state"],
        at_limit=rec["n_at_cap"],
    )
    if rec["run"]["ready"] is not None:
        return dict(**row, result="done")
    # Both variants use the same reference, graph, thresholds and priorities.
    for mode in ("pair", "buyer"):
        for e in g.E:
            i, j = e
            if mode == "pair":
                u, w = [truth | {e: t} for t in box[e]]
            else:
                u, w = [
                    truth | {x: box[x][int((x == e) == s)] for x in g.buy[i]}
                    for s in [False, True]
                ]
            a0, b0 = v.target(u, ref), v.target(w, ref)
            if a0 == b0:
                continue
            for x, y in [(u, a0), (w, b0)]:
                assert all(l <= x[f] <= r for f, (l, r) in box.items())
                assert y == empirical_da(x, ref)
            return dict(
                **row,
                result=mode,
                buyer=ord(i) - 0x4000,
                lab=ord(j) - 0x7000,
                left_only=encode(a0 - b0),
                right_only=encode(b0 - a0),
            )
    return dict(**row, result="no_witness")


if __name__ == "__main__":
    checked()
    x = pd.DataFrame([witness(j, h) for j in JOBS for h in STAGES.values()])
    print(x.groupby(["cap", "result"]).size())
    print(x[x.result.eq("no_witness")].to_string())
    x.to_csv(Z / "witnesses.csv", index=False)
    print("PASS", len(x))
