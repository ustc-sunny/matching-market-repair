"""Dataset paths, immutable registries and robomimic feature extraction."""

import sys, hashlib, json, time, fcntl
from pathlib import Path
import numpy as np

if not __debug__:
    raise RuntimeError("Run without -O so data and protocol checks are active")
R = Path("store/robot")
TASKS = ["lift_real", "can_real", "tool_hang_real"]
W = R / "weights/resnet18-f37072fd.pth"


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def freeze(p, obj):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    b = json.dumps(obj, sort_keys=True, indent=1, allow_nan=False).encode()
    if p.exists():
        assert p.read_bytes() == b, p
    else:
        tmp = p.with_suffix(".pending")
        tmp.write_bytes(b)
        tmp.replace(p)


def plan(t):
    sealed = (
        np.random.default_rng([20261225, t]).choice(200, 20, replace=False).tolist()
    )
    remain = sorted(set(range(200)) - set(sealed))
    splits = {}
    for seed in range(41000, 41010):
        ids = np.random.default_rng([seed, t, 1]).permutation(remain).tolist()
        d = dict(
            zip(
                ["ref", "val", "X", "Y", "Z"],
                [ids[:25], ids[25:45], ids[45:90], ids[90:135], ids[135:]],
            )
        )
        assert sorted(sum(d.values(), sealed)) == list(range(200))
        d["batch"] = {}
        for j, name in enumerate("XYZ"):
            rng = np.random.default_rng([seed, t, 2, j])
            d["batch"][name] = [
                sorted(rng.choice(d[name], 20, replace=False).tolist())
                for i in range(30)
            ]
        splits[str(seed)] = d
    return dict(task=TASKS[t], sealed=sealed, splits=splits)


def manifest():
    for t, name in enumerate(TASKS):
        freeze(R / "plan" / (name + ".json"), plan(t))
    freeze(
        R / "plan/protocol.json",
        dict(
            sha256_weights=sha(W),
            split="20 sealed per task, 25/20/45/45/45, n=200, no outcome-dependent selection",
            feature="ResNet18 IMAGENET1K_V1 torchvision preset RGB; FP32 avgpool, per-view L2, ext then wrist, stride 5 from 0",
            views={"X": "both", "X1": "external", "Y": "wrist", "Z": "both"},
            ridge="0.001 SSE, no intercept, float64 Cholesky primal or dual, single CPU thread",
            timing="CPU from each two-model fit through validation, no feature IO; delay=max(0,ceil(seconds*1000)-1)",
            test="sealed until all outputs frozen",
            record_cap=900000,
            delta=0.01,
            rounds=300000,
            bonus=0.005,
            q=2,
            capacity=2,
            seeds=[0, 1, 2],
            priority=["CBA", "BAC", "ACB"],
        ),
    )


def extract(t):
    import h5py, torch, torchvision
    from torchvision.models import resnet18, ResNet18_Weights

    name = TASKS[t]
    out = R / "features" / (name + ".npz")
    out.parent.mkdir(exist_ok=True, parents=True)
    views = ("image_side" if name == "tool_hang_real" else "image", "image_wrist")
    size = 240 if name == "tool_hang_real" else 120
    lock = out.with_suffix(".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = Path("store/raw/robomimic") / (name + ".hdf5")
    rec = json.loads(Path("reports", name + ".json").read_text())
    assert path.stat().st_size == rec["bytes"] and sha(path) == rec["sha256"]
    assert rec["episodes"] == 200 and rec["length_mismatch"] == 0
    assert sha(W) == "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
    cfg = plan(t)
    freeze(R / "plan" / (name + ".json"), cfg)
    if out.exists() and out.with_suffix(".json").exists():
        assert (
            sha(out)
            == json.loads(out.with_suffix(".json").read_text())["features_sha256"]
        )
        return
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(W, map_location="cpu", weights_only=True))
    model.fc = torch.nn.Identity()
    model.cuda().eval()
    norm = ResNet18_Weights.IMAGENET1K_V1.transforms()

    @torch.inference_mode()
    def embed(x):
        y = torch.from_numpy(x).to("cuda").permute(0, 3, 1, 2).contiguous()
        return torch.nn.functional.normalize(model(norm(y)), dim=1).cpu().numpy()

    warm = time.perf_counter()
    embed(np.zeros((64, size, size, 3), dtype=np.uint8))
    torch.cuda.synchronize()
    warm = time.perf_counter() - warm
    print(name, "warm", warm, torch.cuda.get_device_name())
    frames = {}
    sigs = {}
    start = time.perf_counter()
    gpu_s = 0.0
    with h5py.File(path, "r") as h:
        assert set(h["data"]) == {"demo_" + str(k) for k in range(200)}
        for k in range(200):
            g = h["data"]["demo_" + str(k)]
            n = len(g["actions"])
            assert g["actions"].shape == (n, 7) and n > 0
            for view in views:
                v = g["obs"][view]
                assert len(v) == n and v.dtype == np.uint8 and v.shape[-1] == 3
            # Hash raw actions for exact-duplicate screening only. No sealed image extraction or evaluation.
            a = g["actions"][:]
            assert np.isfinite(a).all()
            sig = hashlib.sha256(a.tobytes()).hexdigest()
            assert sig not in sigs, (k, sigs.get(sig))
            sigs[sig] = k
            if k in cfg["sealed"]:
                continue
            X = []
            for view in views:
                imgs = g["obs"][view][::5]
                tick = time.perf_counter()
                emb = np.vstack(
                    [embed(imgs[b : b + 64]) for b in range(0, len(imgs), 64)]
                )
                torch.cuda.synchronize()
                gpu_s += time.perf_counter() - tick
                assert np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-5)
                X.append(emb)
            frames["x" + str(k)] = np.hstack(X)
            frames["y" + str(k)] = a[::5]
            if k % 25 == 0:
                print(name, k, "elapsed", round(time.perf_counter() - start, 1))
    assert len(frames) == 360
    sec = time.perf_counter() - start
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **frames)
    tmp.replace(out)
    info = dict(
        task=name,
        source_sha256=rec["sha256"],
        features_sha256=sha(out),
        split_sha256=sha(R / "plan" / (name + ".json")),
        weights=sha(W),
        unique_actions=len(sigs),
        sealed=20,
        used=180,
        grids=sum(len(x) for k, x in frames.items() if k.startswith("y")),
        wall_s=sec,
        encoding_s=gpu_s,
        warm_s=warm,
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        gpu=torch.cuda.get_device_name(),
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    freeze(out.with_suffix(".json"), info)
    print(info)


if __name__ == "__main__":
    manifest()
    for name in sys.argv[1:]:
        extract(TASKS.index(name))
