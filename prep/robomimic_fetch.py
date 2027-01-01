"""HTTPS only, resumable exact ranges, per-task SHA-256 and data layouts."""

import sys, requests, shutil, json, hashlib, time
from pathlib import Path
import concurrent.futures
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import h5py

targets = {
    "lift_real": 2002679116,
    "can_real": 5618279160,
    "tool_hang_real": 61217963286,
}
dst = Path("store/raw/robomimic")
dst.mkdir(exist_ok=True, parents=True)
Path("reports").mkdir(exist_ok=True)


def job(task):
    n = targets[task]
    url = (
        f"https://downloads.cs.stanford.edu/downloads/rt_benchmark/{task}/ph/demo.hdf5"
    )
    partial = dst / (task + ".hdf5.part")
    final = dst / (task + ".hdf5")
    s = requests.Session()
    s.mount(
        "https://",
        HTTPAdapter(
            max_retries=Retry(
                total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
            )
        ),
    )
    chunk = 8 * 1024**2
    fails = 0
    meta = dst / (task + ".json")
    if not final.is_file():
        if partial.exists() and partial.stat().st_size > 0:
            with partial.open("rb") as inp:
                assert inp.read(8) == b"\x89HDF\r\n\x1a\n"
        while not partial.exists() or partial.stat().st_size < n:
            if shutil.disk_usage(dst).free < 8 * 1024**2:
                raise RuntimeError("insufficient free space")
            a = partial.stat().st_size if partial.exists() else 0
            b = min(n, a + chunk) - 1
            try:
                with s.get(
                    url,
                    stream=True,
                    headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"},
                    timeout=(18, 110),
                ) as r:
                    r.raise_for_status()
                    assert (
                        r.status_code == 206
                        and r.headers["Content-Range"] == f"bytes {a}-{b}/{n}"
                    )
                    version = {
                        "url": url,
                        "n": n,
                        "etag": r.headers.get("ETag"),
                        "modified": r.headers.get("Last-Modified"),
                    }
                    if meta.exists():
                        assert json.loads(meta.read_text()) == version
                    else:
                        meta.write_text(json.dumps(version))
                    with open(partial, "ab") as out:
                        for block in r.iter_content(16 * 1024):
                            if out.tell() == 0:
                                assert block[:8] == b"\x89HDF\r\n\x1a\n"
                            out.write(block)
                    assert partial.stat().st_size == b + 1
                    fails = 0
                    print(
                        task, b + 1, n, round((b + 1) * 100 / n, 2), time.strftime("%T")
                    )
            except requests.RequestException as e:
                print(task, "retry", type(e).__name__)
                if partial.exists() and partial.stat().st_size > a:
                    fails = 0
                    continue
                fails += 1
                if fails > 5:
                    raise
                time.sleep(min(2**fails, 30))
        assert partial.stat().st_size == n
        with h5py.File(partial, "r") as h:
            assert "data" in h
        partial.rename(final)
    hsum = hashlib.sha256()
    with open(final, "rb") as f:
        for block in iter(lambda: f.read(4 * 1024**2), b""):
            hsum.update(block)
    with h5py.File(final, "r") as h:
        names = sorted(h["data"])
        first = h["data"][names[0]]
        summary = {
            "bytes": n,
            "sha256": hsum.hexdigest(),
            "episodes": len(names),
            "groups": list(first.keys()),
            "obs": {k: tuple(v.shape) for k, v in first["obs"].items()},
            "actions": tuple(first["actions"].shape),
        }
        summary["length_mismatch"] = sum(
            any(v.shape[0] != g["actions"].shape[0] for v in g["obs"].values())
            for g in h["data"].values()
        )
        print(task, summary)
        Path("reports/" + task + ".json").write_text(json.dumps(summary, indent=2))


def locked_job(task):
    import fcntl

    with open(dst / (task + ".lock"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if (
            Path("reports/" + task + ".json").exists()
            and (dst / (task + ".hdf5")).exists()
        ):
            return
        job(task)


def main():
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        selected = sys.argv[1:] or list(targets)
        if any(t not in targets for t in selected):
            raise SystemExit("Tasks: " + ", ".join(targets))
        futures = {pool.submit(locked_job, t): t for t in selected}
        for f in concurrent.futures.as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print("failed", futures[f], type(e).__name__, str(e)[:120])
    if not all(Path("reports/" + t + ".json").exists() for t in selected):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
