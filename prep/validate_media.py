"""Bounded, resumable, pre-outcome DROID validation of a metadata-only candidate manifest."""

import pandas as pd, numpy as np
from fetch_details import items, select, load
from media_probe import fetchmedia, D
from screen import digest, frames
from pathlib import Path
import time, concurrent.futures, subprocess, hashlib, json, h5py, collections

m = Path("store/derived/metadata_manifest.csv")
assert (
    hashlib.sha256(m.read_bytes()).hexdigest()
    == "398688fa37fe44978e5704dc35dfdf72afcc2bf5fbf4a6d0371a5b8baf325762"
)
manifest = pd.read_csv(m)
_, rows = select(items())
ids = set(manifest.id)
work = {
    digest((row[1], row[2])): row for row in rows if digest((row[1], row[2])) in ids
}
assert len(work) == len(manifest) == 1295
K = {
    k.split("--")[1].rsplit("/trajectory.h5", 1)[0].split("/r2d2-data-full/")[1]: v
    for k, v in load("keep_ranges_1_0_1.json").items()
}
out = Path("store/derived/media_checks")
out.mkdir(exist_ok=True)


def validate(id):
    f = out / (id + ".json")
    if f.exists():
        rec = json.loads(f.read_bytes())
        if all(
            (D / id / name).is_file()
            and hashlib.sha256((D / id / name).read_bytes()).hexdigest()
            == rec[name + "_sha256"]
            for name in ("traj.h5", "wrist.mp4", "ext1.mp4")
        ) and all(
            (D / id / (v + "_audit_thumbnail.npy")).is_file() for v in ("wrist", "ext1")
        ):
            return rec
        raise RuntimeError("Cached check does not match media for " + id)
    row = work[id]
    try:
        rec = fetchmedia(row)
        base = D / id
        vlen = rec["n"] - 1
        assert rec["gripper_position"] == rec["cartesian_velocity"] == vlen + 1, (
            "action count"
        )
        if any(rec[j + ".mp4_nb_frames"] != vlen for j in ["wrist", "ext1"]):
            raise ValueError("video_count")
        with h5py.File(base / "traj.h5") as h:
            assert h["action/cartesian_velocity"].shape == (vlen + 1, 6), (
                "velocity shape"
            )
            assert h["action/gripper_position"].shape == (vlen + 1,), "gripper shape"
            stamps = h["observation/timestamp/control/step_start"][:]
            assert len(stamps) == vlen + 1 and np.all(np.diff(stamps) > 0), "time order"
        counts = frames(vlen, K[row[2]])
        assert counts is not None and counts[2] > 0, "empty filtered grid"
        rec.update(kept=counts[0], ngrid=counts[1], kgrid=counts[2])
        for view in ("wrist", "ext1"):
            file = base / (view + ".mp4")
            cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-xerror",
                "-nostdin",
                "-threads",
                "1",
                "-i",
                str(file),
                "-filter_threads",
                "1",
                "-vf",
                "scale=16:9:flags=area",
                "-pix_fmt",
                "gray",
                "-f",
                "rawvideo",
                "pipe:1",
            ]
            pixels = subprocess.run(
                cmd, timeout=120, capture_output=True, check=True
            ).stdout
            assert len(pixels) == vlen * 16 * 9, "decode count"
            rec[view + "_decoded_sha256"] = hashlib.sha256(pixels).hexdigest()
            image = np.frombuffer(pixels, np.uint8).reshape(vlen, 9, 16)
            np.save(
                base / (view + "_audit_thumbnail.npy"),
                image[np.linspace(0, vlen - 1, 5).astype(int)],
            )
        rec["status"] = "ok"
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        tmp.replace(f)
        return rec
    except Exception as ex:
        if isinstance(ex, OSError) and ex.errno in {2, 13, 28}:
            raise
        return dict(
            id=id,
            status=type(ex).__name__
            + ":"
            + str(ex).split("https")[0].split("/")[0][:64],
        )


def main():
    tic = time.time()
    stats = collections.Counter()
    order = manifest.sort_values("id").id.tolist()
    recs = []
    with (
        concurrent.futures.ThreadPoolExecutor(4) as pool,
        open("store/derived/media_validation.jsonl", "a") as fd,
    ):
        for a in range(0, len(order), 20):
            for rec in pool.map(validate, order[a : a + 20]):
                recs.append(rec)
                stats[rec["status"]] += 1
                fd.write(json.dumps(rec) + "\n")
                fd.flush()
            print(
                len(recs),
                dict(stats),
                "elapsed_s",
                round(time.time() - tic),
                time.strftime("%T"),
            )
            if len(recs) - stats["ok"] > max(6, 0.15 * len(recs)):
                break
    df = manifest[["id", "task", "lab", "role"]].merge(
        pd.DataFrame(recs).drop(columns=["task", "lab"], errors="ignore"),
        how="left",
        on="id",
    )
    df["status"] = df.status.fillna("pending")
    df.to_csv("store/derived/media_status.csv", index=False)
    df.groupby(["task", "role", "status"]).size().rename("episodes").to_csv(
        "reports/droid/media_status.csv"
    )
    if len(recs) != len(order):
        raise RuntimeError("validation incomplete")
    good = df[df.status == "ok"]
    for field in ["wrist_decoded_sha256", "ext1_decoded_sha256", "traj.h5_sha256"]:
        print(field, "duplicate rows", int(good[field].duplicated(keep=False).sum()))
    print(
        "Media validation complete. Inspect media_status.csv before selecting reserves."
    )


if __name__ == "__main__":
    main()
