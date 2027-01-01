"""Independent endpoint computation, load and event counter checks."""

from connected import *
import pandas as pd
from launch_budget import empirical_da


def check(item):
    sys.setrecursionlimit(5000)
    n, seed = item
    p = D / f"{n}_{seed}.json"
    y = read(p)
    assert y["registry"] == sha(P)
    new, values, R, goal, base, truth = dataset(n, seed)
    assert (
        y["changes"] == sorted(new)
        and y["reference"] == sorted(R)
        and y["target"] == sorted(goal)
    )
    assert goal == empirical_da(truth, R) and R == empirical_da(
        {e: float(x[0].mean()) for e, x in values.items()}, set()
    )
    rows = []
    assert set(z["method"] for z in y["runs"]) == set(METHODS)
    for run in y["runs"]:
        m = run["method"]
        cost = rounds = 0
        box = base.copy()
        q = {
            e: SimpleNamespace(
                mean=l if e not in new else 0.0, cnt=LIMIT if e not in new else 0
            )
            for e, (l, _) in box.items()
        }
        count = collections.Counter()
        reentry = set()
        prev = set()
        seen = set()
        for step in run["phases"]:
            active = choose(m, box, R, q)
            assert len(active) == step["active"]
            minimum = min(q[e].cnt for e in active)
            level = next(1 << j for j in range(17) if 1 << j > minimum)
            expected = {e: level - q[e].cnt for e in active if q[e].cnt < level}
            assert dict(step["edges"]) == expected and set(expected) <= new
            load = collections.Counter()
            reentry.update((seen - prev) & active)
            prev = active
            seen.update(active)
            for e, k in expected.items():
                count[e] += k
                assert count[e] == level <= LIMIT
                for v in e:
                    load[v] += k
                ids = np.random.default_rng(
                    [832, n, seed, ord(e[0]), ord(e[1])]
                ).integers(0, 30, size=level)
                vals = values[e][1][ids]
                total = vals.mean()
                var = (
                    float(
                        np.sum(
                            (
                                vals
                                - np.r_[0.0, np.cumsum(vals)[:-1] / np.arange(1, level)]
                            )
                            ** 2
                        )
                    )
                    / 4
                )
                width = 2 * min(alpha + beta * var for alpha, beta in a.lines) / level
                q[e].cnt = level
                q[e].mean = total
                lo, hi = box[e]
                box[e] = (max(lo, total - width), min(hi, total + width))
            assert step["charges"] == sum(expected.values())
            assert step["rounds"] == max(
                max(expected.values()), (max(load.values()) + 1) // 2
            )
            rounds += step["rounds"]
            cost += step["charges"]
        assert rounds == run["rounds"] and cost == run["trials"] == sum(count.values())
        err = max(abs(box[e][i] - run["final_box"][e][i]) for e in g.E for i in [0, 1])
        assert err < 1e-10 and not run["coverage_violation"]
        answer, test = certify(box, R)
        assert test == run["proof"]
        if not run["done"]:
            assert (
                answer is None and min(q[e].cnt for e in choose(m, box, R, q)) >= LIMIT
            )
        else:
            assert answer == goal and sorted(goal) == run["answer"] and run["correct"]
        rows.append(
            dict(
                buyers=n,
                seed=seed,
                method=m,
                edges=len(g.E),
                revised=len(new),
                updated_orders=len(goal - R) + len(R - goal),
                touched=len(count),
                reentered=len(reentry),
                cost=cost,
                rounds=rounds,
                stages=len(run["phases"]),
                done=int(run["done"]),
                cpu_ms=run["cpu_ms"],
                wall_ms=run["wall_ms"],
                peak_mib=y["rss_mib"],
                max_error=err,
                entry_ms=np.median([v[0] for v in y["times"]["entry"]]),
                point_ms=np.median([v[0] for v in y["times"]["point"]]),
                selector_ms=np.median([v[0] for v in y["times"][m]])
                if m != "all"
                else None,
            )
        )
    print("PASS", item, flush=True)
    return rows


def verify():
    assert all(sha(Path(f)) == s for f, s in read(P)["source"].items())
    with mp.get_context("spawn").Pool(int(os.environ["SCALE_WORKERS"])) as pool:
        groups = pool.map(check, itertools.product(N, SEEDS))
    q = pd.DataFrame(sum(groups, []))
    assert len(q) == 90 and not q.duplicated(["buyers", "seed", "method"]).any()
    q.to_csv(S / "reports/scale_cells.csv", index=False)
    z = q.groupby(["buyers", "method"]).agg(
        done=("done", "sum"),
        num=("done", "size"),
        cost_mean=("cost", "mean"),
        cost_med=("cost", "median"),
        rounds_med=("rounds", "median"),
        stages_med=("stages", "median"),
        cpu_ms=("cpu_ms", "median"),
        cpu_lo=("cpu_ms", "min"),
        cpu_hi=("cpu_ms", "max"),
        wall_ms=("wall_ms", "median"),
        peak_mib=("peak_mib", "max"),
        entry_ms=("entry_ms", "median"),
        point_ms=("point_ms", "median"),
        selector_ms=("selector_ms", "median"),
        revised=("revised", "median"),
        touched=("touched", "median"),
    )
    z.to_csv(S / "reports/scale.csv")
    print(z.round(3).to_string())
    print("max interval diff", q.max_error.max())
    print("unresolved", q[q.done == 0].to_string(index=False))
    print("max stages", q.groupby("method").stages.max())
    freeze(
        S / "plan/scale_checked.json",
        dict(
            inputs={f.name: sha(f) for f in D.glob("*.json")},
            script=sha(Path(__file__)),
            registry=sha(P),
        ),
    )


if __name__ == "__main__":
    verify()
