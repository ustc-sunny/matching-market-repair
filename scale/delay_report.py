"""Rebuild tables from raw paths. Verify finite-history open cases by endpoint witnesses."""

from delayed import *
import pandas as pd

O = S / "reports"


def audit(job):
    sys.setrecursionlimit(5000)
    n, seed, old, m = job
    data = dataset(n, seed, old)
    new, ref, goal, truth, prior, Y, L, src = data
    rec = read(file(job))
    assert (
        rec["plan"] == sha(P)
        and rec["job"] == list(job)
        and rec["goal"] == sorted(goal)
        and rec["prior"] == dig(prior)
    )
    assert len(rec["runs"]) == 6
    result = []
    checkpoints = {}
    for f in F:
        row = {}
        for mon in (False, True):
            r = next(r for r in rec["runs"] if r["mult"] == f and r["monitor"] == mon)
            fn = file(job).with_suffix(f".{f}_{int(mon)}.npz")
            with np.load(fn) as z:
                T = z["trace"]
                st = z["ledger"]
            verify_trace(job, data, r, T, st)
            t = 0
            paid = 0
            cnt = prior[:, 0].astype(int)
            length = 0
            for p in r["phases"]:
                assert t == p["start"] and p["length"] == g.T(p["dem"])
                (
                    last,
                    end,
                    used,
                    pend,
                    checks,
                    full,
                    buff,
                    peak,
                    why,
                    at,
                    win,
                    queued,
                ) = p["stats"]
                z = T[paid : paid + used]
                assert len(z) == used and z[0, 1] == t + 1 and z[-1, 1] == t + at
                assert z[:, 4].max() == end + t
                assert sum(p["dem"].values()) == p["planned"]
                c = np.bincount(z[:, 0], minlength=len(g.E))
                target = A([p["dem"].get(e, 0) for e in g.E])
                assert (target[cnt >= p["level"]] == 0).all() and (
                    (cnt + target)[target > 0] == p["level"]
                ).all()
                if last < 0:
                    assert np.array_equal(c, target)
                else:
                    # Publication can occur during drain, after all slots were issued.
                    assert (
                        p == r["phases"][-1]
                        and min(last, p["length"]) == at
                        and t + last == r["pub"]
                        and z[win, 4] == r["pub"]
                    )
                    assert (c <= target).all()
                t += end
                cnt += c
                paid += used
                length += at
            assert t == r["drain"] and paid == len(T) and np.array_equal(cnt, st[:, 0])
            assert r["full"] <= 1 + 2 * len(g.E) + n * 90
            row[mon] = (r, st, T)
            res = dict(
                buyers=n,
                seed=seed,
                prior=old,
                method=m,
                mult=f,
                monitor=int(mon),
                issued=r["issued"],
                pub=r["pub"],
                ready=r["ready"],
                drain=r["drain"],
                complete=int(r["ready"] is not None),
                cancel=r["cancel"],
                pending=r["pending"],
                checks=r["checks"],
                full=r["full"],
                cpu=r["cpu"],
                rss=rec["rss"],
                phases=len(r["phases"]),
                launch_rounds=length,
                peak_buf=max(p["stats"][6] for p in r["phases"]),
                peak_inflight=max(p["stats"][7] for p in r["phases"]),
                trace_digest=r["trace"],
                state_digest=r["state"],
            )
            result.append(res)
            if mon and r["ready"] is None:
                # RLR-P can certify when the unmonitored planner is still open.
                # Diagnose only the terminal state of unresolved monitored paths.
                if "open" in checkpoints:
                    assert checkpoints["open"] == r["state"]
                checkpoints["open"] = r["state"]
                unresolved_state = st.copy()
            if not mon:
                if "base" in checkpoints:
                    assert checkpoints["base"] == r["state"]
                checkpoints["base"] = r["state"]
        subset(*row[True], row[False][0], row[False][2])
        del row
    witness = None
    if "open" in checkpoints:
        st = unresolved_state
        assert dig(st) == checkpoints["open"]
        box = {e: tuple(st[k, 5:7]) for k, e in enumerate(g.E)}
        plan = {e: tuple(st[k, 3:5]) for k, e in enumerate(g.E)}
        assert v.certify(box, ref)[0] is None and v.certify(plan, ref)[0] is None
        act = v.choose(
            m, plan, ref, {e: SimpleNamespace(mean=st[i, 1]) for i, e in enumerate(g.E)}
        )
        ids = {e: h for h, e in enumerate(g.E)}
        assert min(st[ids[e], 0] for e in act) >= 65536
        # Vary ONE pair, holding others at truth. Check both DA endpoints.
        for e in sorted(v.frontier.frontier(box, ref)) + list(g.E):
            if box[e][0] == box[e][1]:
                continue
            endpoints = [v.target(truth | {e: val}, ref) for val in box[e]]
            if endpoints[0] != endpoints[1]:
                witness = dict(
                    buyers=n,
                    seed=seed,
                    prior=old,
                    method=m,
                    buyer=ord(e[0]) - 0x4000,
                    seller=ord(e[1]) - 0x7000,
                    revised=int(e in new),
                    incumbent=int(e in ref),
                    low=box[e][0],
                    high=box[e][1],
                    n=int(st[ids[e], 0]),
                    changed=len(endpoints[0] ^ endpoints[1]),
                )
                break
        if not witness:
            witness = dict(buyers=n, seed=seed, prior=old, method=m, changed=0)
    print("OK", job, flush=True)
    return result, witness


def summarize(res):
    x = pd.DataFrame([r for a, b in res for r in a])
    w = pd.DataFrame(
        [b for a, b in res if b],
        columns=[
            "buyers",
            "seed",
            "prior",
            "method",
            "buyer",
            "seller",
            "revised",
            "incumbent",
            "low",
            "high",
            "n",
            "changed",
        ],
    )
    key = ["prior", "buyers", "method", "mult"]
    pair = key + ["seed"]
    assert len(x) == 360 and not x.duplicated(pair + ["monitor"]).any()
    out = (
        x.groupby(key + ["monitor"])
        .agg(
            N=("complete", "size"),
            done=("complete", "sum"),
            cost=("issued", "median"),
            med_pub_done=("pub", "median"),
            med_ready_done=("ready", "median"),
            med_cpu=("cpu", "median"),
            peak_rss=("rss", "max"),
            cancel=("cancel", "sum"),
            pending=("pending", "sum"),
            peak_buffer=("peak_buf", "max"),
            peak_jobs=("peak_inflight", "max"),
            checks=("checks", "sum"),
            full=("full", "sum"),
        )
        .reset_index()
    )
    assert (out.N == 5).all()
    a, b = [x[x.monitor == t].set_index(pair).sort_index() for t in [1, 0]]
    assert a.index.equals(b.index)
    y = pd.DataFrame(
        dict(
            both=b.complete,
            extra=a.complete - b.complete,
            saved=b.issued - a.issued,
            baseline=b.issued,
            pub_gain=b.pub - a.pub,
            ready_gain=b.ready - a.ready,
            lead=a.ready - a.pub,
            pending=a.pending,
            baseline_cpu=b.cpu,
            monitor_cpu=a.cpu,
            earlier=(b.pub > a.pub).astype(int),
            drained_earlier=(b.ready > a.ready).astype(int),
            fewer=(b.issued > a.issued).astype(int),
        )
    )
    assert (y.saved >= 0).all() and (y.extra >= 0).all()
    p = y.groupby(key).agg(
        both=("both", "sum"),
        extra=("extra", "sum"),
        saved=("saved", "sum"),
        baseline=("baseline", "sum"),
        mean_pub_gain_done=("pub_gain", "mean"),
        med_pub_gain_done=("pub_gain", "median"),
        med_ready_gain_done=("ready_gain", "median"),
        med_lead_done=("lead", "median"),
        earlier=("earlier", "sum"),
        drained_earlier=("drained_earlier", "sum"),
        fewer=("fewer", "sum"),
        pending=("pending", "sum"),
    )
    p["saving"] = p.saved / p.baseline
    for label, df in [
        ("cells", x),
        ("witness", w),
        ("summary", out),
        ("pairs", p.reset_index()),
        ("bygraph", y.reset_index()),
    ]:
        df.to_csv(O / f"delay_{label}.csv", index=False)
    print(out.query("mult==1").round(4).to_string(index=False))
    print(
        p.reset_index()
        .query("buyers==500 or (mult==1 and prior==0)")
        .round(5)
        .to_string(index=False)
    )
    print(
        "total paths",
        len(x),
        "total comparisons",
        len(y),
        "open monitored graphs",
        len(w),
        "witnesses",
        sum(w.changed > 0),
        "changed edge",
        w.revised.sum(),
    )
    print(
        y.reset_index()
        .groupby(["prior", "method", "mult"])[
            [
                "both",
                "extra",
                "saved",
                "baseline",
                "earlier",
                "drained_earlier",
                "fewer",
                "pending",
            ]
        ]
        .sum()
        .to_string()
    )
    print("DELAY REPORT PASS")


if __name__ == "__main__":
    assert all(sha(Path(p)) == d for p, d in read(P)["inputs"].items())
    with mp.get_context("spawn").Pool(
        int(os.environ["SCALE_WORKERS"]), maxtasksperchild=2
    ) as ex:
        summarize(ex.map(audit, cases(), chunksize=1))
