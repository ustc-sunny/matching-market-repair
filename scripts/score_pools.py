"""No pool means passed to the controller."""

import os, json
from pathlib import Path
import replay, adaptive as a
from replay import g, ctrl, sha, freeze
import numpy as np

V = Path(os.environ.get("CAMERA_DIR", "store/camera"))
H = 300000


def read(p):
    return json.loads(Path(p).read_bytes())


def load_wrist():
    d = {}
    for l in (V / "pools/wrist.jsonl").read_text().splitlines():
        r = json.loads(l)
        e = r["edge"]
        v = r["version"]
        k = r["batch"]
        z = d.setdefault((e, v), [None] * 30)
        assert (
            z[k] is None
            and v in [0, 1]
            and r["delay"] == (r["duration_ns"] - 1) // 1000000
        )
        z[k] = (r["score"], r["delay"])
    assert len(d) == 46 and all(None not in z for z in d.values())
    return d


def setup(data, split, q=2, k=0.005):
    assert data in ("wrist", "frame", "robo")
    if data == "wrist":
        assert split == 41000
        pool = load_wrist()
        maps = g.droid(q=q, bonus=k)
    else:
        pool, maps, _, _ = replay.inputs("robo" if data == "robo" else "droid", split)
        if q != 2 or k != 0.005:
            (g.robo if data == "robo" else g.droid)(q=q, bonus=k)
    a.configure()
    return pool, maps


def cells(data):
    return (
        [(data, s, u) for s in range(41000, 41010) for u in range(3)]
        if data == "robo"
        else [(data, 41000, u) for u in range(3, 10)]
    )


def sources(data):
    return ["X"] if data == "robo" else list(g.S)


def kind(data):
    return "robo" if data == "robo" else "droid"


def strict(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    freeze(p, json.loads(json.dumps(x)))


def validate(path, sp, seed, pool, cp, ref, policy):
    import evaluate as ev

    rec = read(path)
    r = rec["run"]
    assert r["reference"] == sorted(ref) and r["policy"] == policy and r["cap"] == H
    assert r["status"] in ("ready", "cap", "published_open") and r["resets"] == 0
    assert rec["before"] == json.loads(json.dumps(replay.save(cp)))
    assert r["epsilon"] == 0 and r["incremental"]
    ev.verify(path.parent, path.stem, r, rec, sp, seed, pool)
    return rec
