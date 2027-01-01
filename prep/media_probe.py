"""Fetch or reuse the trajectory and two videos for a selected DROID episode."""

from fetch_details import dest
from urllib.parse import quote
import json, hashlib, subprocess, time, requests
from pathlib import Path
import h5py
import numpy as np
from screen import digest

D = Path("store/raw/media")
D.mkdir(exist_ok=True, parents=True)


def get(url, f):
    if f.exists():
        return
    for attempt in range(3):
        try:
            with requests.get(url, stream=True, timeout=(10, 40)) as r:
                r.raise_for_status()
                if int(r.headers.get("Content-Length", 0)) > 120 * 1024**2:
                    raise ValueError("file size cap")
                h = hashlib.md5()
                with open(f.with_suffix(".part"), "wb") as stream:
                    for b in r.iter_content(262144):
                        h.update(b)
                        stream.write(b)
                        if stream.tell() > 120 * 1024**2:
                            raise ValueError("stream cap")
                if r.headers.get("Content-Length"):
                    assert f.with_suffix(".part").stat().st_size == int(
                        r.headers["Content-Length"]
                    )
                import base64

                if "md5=" in r.headers.get("x-goog-hash", ""):
                    assert (
                        "md5=" + base64.b64encode(h.digest()).decode()
                        in r.headers["x-goog-hash"]
                    )
                f.with_suffix(".part").replace(f)
                return
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)


def fetchmedia(row):
    task, k, p, it = row
    name = digest((k, p))
    m = json.loads(dest(k, p).read_bytes())
    fdir = D / name
    fdir.mkdir(exist_ok=True)
    record = {"id": name, "task": task, "lab": m["lab"], "n": m["trajectory_length"]}
    for key, fn in [
        ("hdf5_path", "traj.h5"),
        ("wrist_mp4_path", "wrist.mp4"),
        ("ext1_mp4_path", "ext1.mp4"),
    ]:
        assert m[key].startswith(p.split("/", 1)[1] + "/")
        url = (
            "https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1/"
            + quote(m["lab"] + "/" + m[key], safe="/")
        )
        f = fdir / fn
        get(url, f)
        record[fn + "_bytes"] = f.stat().st_size
        record[fn + "_sha256"] = hashlib.sha256(f.read_bytes()).hexdigest()
        if fn.endswith("h5"):
            with h5py.File(f, "r") as h:
                for a in ("cartesian_velocity", "gripper_position"):
                    x = h["action/" + a][:]
                    record[a] = len(x)
                    assert np.isfinite(x).all()
        else:
            cmd = [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,nb_frames,duration",
                "-of",
                "json",
                str(f),
            ]
            v = json.loads(subprocess.check_output(cmd))["streams"][0]
            for col in ("width", "height", "nb_frames"):
                record[fn + "_" + col] = int(v[col])
    return record
