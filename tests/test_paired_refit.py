"""Small deterministic fixtures for the real refit event loop. No fits or replay records."""
import copy
from dataclasses import asdict
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / k) for k in ("scripts", "prep")]
import refit as f

if not __debug__:
    raise RuntimeError("This smoke test requires Python assertions.")


def fixture(edges, orders):
    buyers = "".join(sorted({e[0] for e in edges}))
    f.g.setup(edges, {e[1]:buyers for e in edges}, q=2, cap=2, bonus=.005)
    f.a.configure()
    f.orders = frozenset(orders)
    state, offsets = f.replay.empty()
    for i,e in enumerate(edges):
        x = state[e]
        for k in range(1,65):
            x.issued += 1
            x.observe(k,.9 if e in orders else -.9)
        x.commit()
        assert (x.mon[0] > 0) if e in orders else (x.mon[1] < 0)
        offsets[e] = 10 + i
    f.raw = {"after": f.replay.save((state,offsets))}
    # run hashes these two paths even when its in-memory checkpoint is a fixture.
    f.CP = f.REG = Path(__file__).resolve()


def launch(notice, keep, draw, budget):
    before = copy.deepcopy(f.raw)
    events = []
    out = f.run(notice, "batch", draw, budget=budget, keep=keep,
                observer=lambda tag,state:events.append((tag,state)))
    assert [k for k,s in events] == ["start","end"]
    a,b = [v for k,v in events]
    assert f.raw == before
    assert out["issued"] <= budget and out["drain"] == max([r["due"] for r in out["draws"]]+[0])
    for e,ledger in b["ledger"].items():
        rows = [r for r in out["draws"] if r["e"] == e]
        initial = a["ledger"][e]
        first = a["offset"][e] + initial["issued"] + 1
        assert [r["k"] for r in rows] == list(range(first,first+len(rows)))
        assert all(r["v"] == initial["version"] for r in rows)
        assert initial["issued"] + len(rows) == ledger["issued"] == ledger["pre"]
        assert not ledger["resets"]
    return a,b,out


def retention_and_isolation():
    fixture(("Ax","Ay","Az","Bx","By","Bz"), {"Ax","Ay","Bz"})
    base = copy.deepcopy(f.raw["after"])

    def draw(j,e,v,k):
        assert v == int(e[1] == j)
        return dict(e=e,v=v,k=k,score=.9 if e in f.orders else -.9,lag=0)

    snapshots = {}
    for j in ("x","y","x"):
        for keep in ("all","booked"):
            a,b,out = launch(j,keep,draw,300)
            assert out["verdict"] and set(out["verdict"]["answer"]) == f.orders
            assert out["ready"] == out["drain"]
            for e,x in a["ledger"].items():
                old = base["ledger"][e]
                off = base["offset"][e]
                if e[1] == j:
                    # A revised booked or declined offer is reset exactly once.
                    assert x == asdict(f.ctrl.Edge(version=1)) and a["offset"][e] == 0
                elif keep == "booked" and e not in f.orders:
                    # Forgetting evidence must not replay the discarded physical draws.
                    assert x == asdict(f.ctrl.Edge(version=0))
                    assert a["offset"][e] == off + old["issued"]
                else:
                    assert x == old and a["offset"][e] == off
            assert snapshots.setdefault((j,keep),(a,b,out)) == (a,b,out)
    assert f.raw["after"] == base
    for j in "xy":
        full = snapshots[j,"all"][2]["draws"]
        restricted = snapshots[j,"booked"][2]["draws"]
        assert {r["e"] for r in full} == {"A"+j,"B"+j}
        assert any(r["v"] == 0 and r["k"] > 64 for r in restricted)
    # Exhaust the cap between members of one legal trial group.
    _,end,result = launch("x","all",draw,1)
    assert result["issued"] == result["drain"] == 1
    assert result["verdict"] is result["ready"] is None
    assert result["phases"][-1]["remaining"] > 0
    assert sum(end["ledger"][e]["pre"] for e in ("Ax","Bx")) == 1
    print("PASS revision plus retention, physical offsets, notice isolation and group truncation")


def delayed_prefix():
    fixture(("Ax",),{"Ax"})

    def value(k):
        return {3:-.81,4:-.85}.get(k,-.83)

    # Derive the first sign decision using the actual grid. No scripted verdicts.
    x = f.ctrl.Edge(version=1)
    for k in range(1,128):
        x.issued += 1
        x.observe(k,value(k))
        if x.mon[1] < 0:
            break
    cut = x.pre
    assert x.mon[1] < 0 and 16 < cut < 31
    box = x.mon

    def draw(j,e,v,k):
        assert (j,e,v) == ("x","Ax",1)
        return dict(e=e,v=v,k=k,score=value(k),lag={3:4,cut:4,cut+1:8}.get(k,0))

    observed = []
    observe = f.ctrl.Edge.observe

    def trace(edge,position,y):
        observed.append((position,y))
        return observe(edge,position,y)

    for cap in [cut-1,cut,cut+1]:
        observed.clear()
        with patch.object(f.ctrl.Edge, "observe", trace):
            start,end,out = launch("x","all",draw,cap)
        rows = out["draws"]
        assert rows[3]["due"] < rows[2]["due"] and rows[4]["t"] > rows[2]["due"]
        assert observed == [(k,value(k)) for k in range(1,cap+1)]
        assert out["phases"][-1]["remaining"] > 0 and out["issued"] == cap
        assert start["ledger"]["Ax"]["pre"] == 0
        final = end["ledger"]["Ax"]
        if cap < cut:
            assert out["verdict"] is out["ready"] is None and final["mon"][1] >= 0
            assert final["can"] == 16 and final["pre"] == cap
        else:
            v = out["verdict"]
            assert v["channel"] == "mon" and v["box"]["Ax"] == box and v["answer"] == []
            assert v["at"] == cap and rows[-1]["t"] < v["pub"] == rows[cut-1]["due"]
            assert out["ready"] == out["drain"] == rows[-1]["due"]
            assert (out["ready"] > v["pub"]) == (cap > cut)
            assert out["checks"] == cut+1
            assert final["can"] == final["pre"] == cap
    print("PASS out-of-order returns, uncertified cap, first publication during drain and later physical readiness")


if __name__ == "__main__":
    retention_and_isolation()
    delayed_prefix()
