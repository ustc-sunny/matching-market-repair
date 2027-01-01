"""DROID common stride grid, two cameras, CUDA float32, never opens sealed files."""

from prepare import R, W, freeze, sha
from pathlib import Path
import json, time, subprocess, fcntl
import numpy as np, pandas as pd, h5py, torch, torchvision
from torchvision.models import resnet18
from concurrent.futures import ThreadPoolExecutor

cand = Path("store/derived/reserve_audit/candidate.csv")
ranges = R / "plan/droid_ranges.json"
assert sha(cand) == "a969a88768bc7171c1c525e227dc0d7d5617746c6b9c38315bed7ac9d37fbd6c"
assert sha(ranges) == "34c66fde349c7d482a218bc48c63f67fe364d41c7362d46f1aaa0c43aeb33e97"
assert sha(W) == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
K = json.loads(ranges.read_bytes())
m = pd.read_csv(cand)
OUT = R / "features/droid"
OUT.mkdir(exist_ok=True, parents=True)


def grid(row):
    g = np.arange(0, row.n, 5)
    mask = np.zeros(len(g), bool)
    for a, b in K[row.id]:
        assert 0 <= a < b <= row.n
        mask |= (g >= a) & (g < b)
    assert len(g) == row.ngrid and mask.sum() == row.kgrid > 0
    rng = np.random.default_rng([41000, int(row.id[:16], 16)])
    rand = np.zeros(len(g), bool)
    rand[rng.choice(len(g), int(mask.sum()), replace=False)] = True
    return g, mask, rand


def read(row):
    assert row.role != "sealed"
    src = Path("store/raw/media") / row.id
    chk = json.loads(
        (Path("store/derived/media_checks") / (row.id + ".json")).read_text()
    )
    assert all(
        sha(src / f) == chk[f + "_sha256"] for f in ("traj.h5", "wrist.mp4", "ext1.mp4")
    )
    idx, mask, rand = grid(row)
    with h5py.File(src / "traj.h5", "r") as h:
        y = np.column_stack(
            [h["action/cartesian_velocity"][:], h["action/gripper_position"][:]]
        )
        assert y.shape == (row.n + 1, 7)
    images = []
    for view in ["ext1", "wrist"]:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-xerror",
            "-threads",
            "1",
            "-i",
            str(src / (view + ".mp4")),
            "-filter_threads",
            "1",
            "-vf",
            r"select=not(mod(n\,5)),scale=455:256:flags=area,crop=224:224:116:16",
            "-vsync",
            "0",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]
        img = np.frombuffer(
            subprocess.check_output(cmd, timeout=150), dtype=np.uint8
        ).reshape(-1, 224, 224, 3)
        assert len(img) == len(idx)
        images.append(img)
    return np.concatenate(images), y[idx].astype(np.float64), idx, mask, rand


def main():
    lock = (OUT / "writer.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(W, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.cuda().eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]

    @torch.inference_mode()
    def embed(z):
        x = torch.from_numpy(z).cuda().permute(0, 3, 1, 2).contiguous().float() / 255
        return (
            torch.nn.functional.normalize(model((x - mean) / std), dim=1).cpu().numpy()
        )

    t = time.perf_counter()
    embed(np.zeros((64, 224, 224, 3), dtype="uint8"))
    torch.cuda.synchronize()
    print("warm_s", time.perf_counter() - t, "gpu", torch.cuda.get_device_name())
    freeze(
        R / "plan/droid_protocol.json",
        dict(
            manifest=sha(cand),
            ranges=sha(ranges),
            weight=sha(W),
            script=sha(Path(__file__)),
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            gpu=torch.cuda.get_device_name(),
            video="1280x720 ext1 then wrist, stride 5 at 0, area resize to 455x256, central crop 224x224 at (116,16), IMAGENET1K_V1, L2 normalized",
            action="Cartesian velocity then gripper position at same index; videos N-1 only",
            random="matched count per trajectory, default_rng([41000, int(id[:16],16)])",
            target="TRI all unfiltered, sealed excluded",
            provider="same 30 batches of 20 for original, DROID mask and equal-count random; per task-lab hash seed",
            timing="same ridge and validation timer as robomimic",
            notes="pick_place includes moving and placing; broad task families. Thumbnail screening and metadata grouping do not certify scene independence.",
        ),
    )
    rows = [r for r in m.itertuples() if r.role != "sealed"]
    assert len(rows) == 1215
    start = time.perf_counter()
    with ThreadPoolExecutor(3) as pool:
        for l in range(0, len(rows), 6):
            todo = [r for r in rows[l : l + 6] if not (OUT / (r.id + ".npz")).exists()]
            if (OUT / "STOP").exists():
                return
            for r, (images, y, g, clean, rand) in zip(todo, pool.map(read, todo)):
                tick = time.perf_counter()
                z = np.vstack(
                    [embed(images[k : k + 64]) for k in range(0, len(images), 64)]
                )
                torch.cuda.synchronize()
                sec = time.perf_counter() - tick
                assert np.allclose(np.linalg.norm(z, axis=1), 1, atol=1e-5)
                x = np.hstack(np.split(z, 2))
                assert x.shape == (len(y), 1024)
                path = OUT / (r.id + ".npz")
                tmp = path.with_suffix(".tmp.npz")
                np.savez(tmp, x=x, y=y, idx=g, clean=clean, random=rand, encoding_s=sec)
                tmp.replace(path)
            if l % 30 == 0:
                print(
                    time.strftime("%FT%T"),
                    l + len(rows[l : l + 6]),
                    "of",
                    len(rows),
                    "wall_s",
                    round(time.perf_counter() - start, 2),
                )
    dig = {}
    for r in rows:
        p = OUT / (r.id + ".npz")
        with np.load(p) as a:
            assert all(
                np.array_equal(a[k], v)
                for k, v in zip(["idx", "clean", "random"], grid(r))
            )
            assert np.isfinite(a["x"]).all() and np.isfinite(a["y"]).all()
        dig[r.id] = sha(p)
    freeze(R / "plan/droid_features.json", dig)
    print(
        "PASS",
        len(dig),
        "wall_s",
        time.perf_counter() - start,
        "gpu_peak",
        torch.cuda.max_memory_allocated(),
    )


if __name__ == "__main__":
    main()
