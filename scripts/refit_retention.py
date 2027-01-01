"""Run paired Camera refits from drained checkpoints, or check saved controller decisions."""
import argparse, gzip, hashlib, json, os, sys, time, traceback, platform, multiprocessing as mp
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
from datetime import datetime, timezone
ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT
sys.path[:0] = [str(CORE / s) for s in ("scripts","prep")]
import refit as r
from dataclasses import asdict
REG = ROOT / "configs/retention.json"
C = r.read(REG)
r.REG = REG
SEEDS, LABS, CAP = C["seeds"], C["labs"], C["cap"]
ARMS = C["retention"]
def now():
    return datetime.now(timezone.utc).isoformat()
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()
def name(s,j):
    return f"{s}_{j}"
def select(s):
    r.CP = OUTPUT / f"state_{s}.json"
    r.raw = r.read(r.CP)
    r.orders = frozenset(r.raw["run"]["orders"])
    r.FRESH = C["stream_base"]+s
    assert r.raw["run"]["resets"]==0 and r.raw["run"]["ready"] is not None
    assert r.raw["run"]["pending_end"]==r.raw["run"]["buffered_end"]==0
    assert set(r.raw["after"]["ledger"])==set(r.g.E)
    assert all(u["can"]==u["pre"]==u["issued"] and u["version"]==u["resets"]==0 for u in r.raw["after"]["ledger"].values())
    assert sum(u["issued"] for u in r.raw["after"]["ledger"].values())==r.raw["run"]["launches"]
def audit(row,s,j,arm,cap):
    after = row["end"]
    old = r.replay.save(r.loadcp(r.raw))
    start = row["start"]
    z = row["path"]
    assert z["init_sha"]==r.sha(r.CP) and z["registration"]==r.sha(REG)
    assert z["issued"]==len(z["draws"])<=cap and (z["verdict"] or z["issued"]==cap)
    assert z["drain"]==max([d["due"] for d in z["draws"]]+[0])
    assert (z["ready"]==z["drain"]) if z["verdict"] else z["ready"] is None
    count=Counter()
    for d in z["draws"]:
        e=d["e"]; count[e]+=1
        assert d["k"]==start["ledger"][e]["issued"]+start["offset"][e]+count[e]
        assert d["v"]==int(e[1]==j) and d["due"]-d["t"]==d["lag"]==(sum(d["ns"])-1)//1000000
        assert (d["bid"]==-1 if d["v"] else 0<=d["bid"]<30)
    for e,x in old["ledger"].items():
        reset = e[1]==j or (arm=="Orders-only" and e not in r.orders)
        expected = asdict(r.ctrl.Edge(version=int(e[1]==j))) if reset else x
        assert digest(start["ledger"][e])==digest(expected)
        off=0 if e[1]==j else old["offset"][e]+reset*x["issued"]
        assert start["offset"][e]==after["offset"][e]==off
        y=after["ledger"][e]
        assert y["can"]<=y["pre"]==y["issued"]==expected["issued"]+count[e] and not y["resets"]
        assert y["version"]==expected["version"]
def execute(s,j,arm,cap,stored=None):
    row={}
    cpu=0
    def observe(k,v):
        row[k]=v
    def fetch(j,e,v,k):
        nonlocal cpu
        a=time.process_time_ns()
        d=r.actual(j,e,v,k)
        cpu+=time.process_time_ns()-a
        return {key:d[key] for key in ("e","v","k","bid","members","score","ns","cpu_ns","lag")}
    if stored:
        stream={(d["e"],d["v"],d["k"]):d for d in stored["path"]["draws"]}
        def fetch(j,e,v,k):
            return {key:value for key,value in stream[e,v,k].items() if key not in ("t","due")}
    wall=time.perf_counter_ns()
    t=time.process_time_ns()
    row["path"]=r.run(j,"batch",fetch,cap,keep=ARMS[arm],observer=observe)
    ctrl=time.process_time_ns()-t-cpu
    elapsed=time.perf_counter_ns()-wall
    audit(row,s,j,arm,cap)
    if stored:
        assert all(digest(x)==digest(stored[k]) for k,x in row.items())
        return
    row.update(wall_ns=elapsed,controller_ns=ctrl,callback_ns=cpu)
    execute(s,j,arm,cap,row)
    return row
def match(rows):
    streams=[{(w["e"],w["v"],w["k"]):(w["members"],w["bid"],w["score"]) for w in row["path"]["draws"]} for row in rows.values()]
    common=set(streams[0])&set(streams[1])
    assert all(streams[0][k]==streams[1][k] for k in common)
    return len(common)
def job(key):
    s,j,probe=key
    select(s)
    cap=C["probe_cap"] if probe else CAP
    arms=list(ARMS)[::-1] if (s+LABS.index(j))%2 else list(ARMS)
    out=OUTPUT/("probe.json.gz" if probe else name(s,j)+".json.gz")
    if out.exists():
        data=json.loads(gzip.decompress(out.read_bytes()))
        assert data["seed"]==s and data["lab"]==j and data["order"]==arms
        for arm in arms:execute(s,j,arm,cap,data["rows"][arm])
        assert data["shared"]==match(data["rows"])
        return
    rows={}; start=now()
    for arm in arms:
        rows[arm]=execute(s,j,arm,cap)
        z=rows[arm]["path"]
        print(now(),out.name,arm,z["issued"],z["ready"],flush=True)
    n=match(rows)
    if probe: assert n>=2,n
    data=dict(seed=s,lab=j,order=arms,rows=rows,shared=n,started=start,ended=now(),
              cpu=sorted(os.sched_getaffinity(0)))
    tmp=out.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(json.dumps(data,allow_nan=False,separators=(",",":")).encode(),mtime=0))
    tmp.replace(out)
    print("VERIFIED",out.name,n,flush=True)
def pin(queue):
    os.sched_setaffinity(0,{queue.get()})
def main():
    global OUTPUT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",default="store/runs/wrist/common/{seed}/shared/initial_batch_RLR-P.json")
    p.add_argument("--out",type=Path,default=Path("store/paired_refit"))
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--probe-only",action="store_true")
    a=p.parse_args()
    if not __debug__:
        p.error("Python assertions must be enabled")
    if not 1 <= a.workers <= len(os.sched_getaffinity(0)):
        p.error("Choose a positive worker count within your available CPUs")
    OUTPUT=a.out
    OUTPUT.mkdir(parents=True,exist_ok=True)
    assert os.environ.get("PYTHONHASHSEED")=="0"
    for s in SEEDS:
        f=Path(a.checkpoint.format(seed=s))
        if not f.is_file():
            p.error(f"Missing checkpoint {f}. Run python -m run_market wrist --seeds {s}")
        raw=r.read(f)
        if (f.parent/"settings.json").exists():
            cfg=r.read(f.parent/"settings.json")
            assert (cfg["data"],cfg["profile"],cfg["seed"],cfg["mode"]) == ("wrist","common",s,"shared")
        assert raw["run"]["orders"] is not None
        data=dict(source_sha=r.sha(f),after=raw["after"],run={k:raw["run"][k] for k in ("orders","ready","resets","pending_end","buffered_end","launches")})
        r.freeze(OUTPUT/f"state_{s}.json",data)
    r.CP=OUTPUT/"state_3.json"
    with r.threadpool_limits(1):
        r.init()
        for s in SEEDS:select(s)
        assert r.a.G==C["G"] and r.a.DELTA==C["delta"] and r.g.Q==r.g.C==2 and r.g.K==0.005
        info=[(d["internal_api"],d["num_threads"],d["version"]) for d in r.threadpool_info()]
        assert all(d[1]==1 for d in info)
        cpus=sorted(os.sched_getaffinity(0))[:a.workers]
        assert len(cpus)==a.workers
        log=dict(cpu=cpus,threads=info,started=now(),load=os.getloadavg(),python=platform.python_version(),
                 inputs={f.name:r.sha(f) for f in [REG,r.CAND,r.R/"plan/droid_batches.json",r.R/"plan/droid_features.json",Path(__file__),Path(r.__file__),Path(r.fit.__file__)]})
        r.freeze(OUTPUT/("launch_"+str(time.time_ns())+".json"),log)
        job((3,"a",True))
        if a.probe_only:return
        ctx=mp.get_context("fork")
        q=ctx.Queue()
        for c in cpus:q.put(c)
        with ProcessPoolExecutor(a.workers,mp_context=ctx,initializer=pin,initargs=(q,)) as pool:
            tasks=[pool.submit(job,(s,j,False)) for s in SEEDS for j in LABS]
            for t in tasks:t.result()
        print("COMPLETE",now(),os.getloadavg(),flush=True)
if __name__=="__main__":main()
