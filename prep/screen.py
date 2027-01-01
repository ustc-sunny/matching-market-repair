"""Metadata-only feasibility. No score inputs. No visual dedup or claim of final split."""

from fetch_details import items, select, load, dest, raw
import pandas as pd
import json, hashlib, base64, re
from collections import Counter
from pathlib import Path
from tasks import TASKS

RULE = {
    "open_drawer": r"open or close slidable objects?|open.*drawer",
    "close_drawer": r"open or close slidable objects?|close.*drawer",
    "pick_place": r"move object (?:into or out of container|to a new position and orientation)|pnp[- ]|pick and place",
    "wipe": r"use cloth to clean|wipe\b|clean\b",
    "press_button": r"press button",
    "pour": r"use cup to pour|pour\b",
    "fold": r"fold[, -]",
    "stack": r"stack\b|stacking",
}


def digest(x):
    return hashlib.sha256(str(x).encode()).hexdigest()


def frames(n, v):
    if not isinstance(n, int) or n <= 0 or not v:
        return None
    last = 0
    grid = 0
    kept = 0
    for a, b in v:
        if not (isinstance(a, int) and isinstance(b, int) and last <= a < b <= n):
            return None
        grid += (b + 4) // 5 - (a + 4) // 5
        kept += b - a
        last = b
    return kept, (n + 4) // 5, grid


def missing(x):
    return str(x).strip().lower() in {
        "",
        "n/a",
        "none",
        "nan",
        "unknown",
        "null",
        "-1",
        "na",
    }


def check(row, K):
    task, k, p, it = row
    f = dest(k, p)
    if not f.exists():
        return "pending", None
    b = f.read_bytes()
    if (
        len(b) != int(it["size"])
        or base64.b64encode(hashlib.md5(b).digest()).decode() != it["md5Hash"]
    ):
        return "bad_checksum", None
    m = json.loads(b)
    lab = p.split("/")[0]
    if (
        m.get("lab") != lab
        or m.get("uuid") != k
        or m.get("success") is not True
        or (lab + "/" + str(m.get("hdf5_path"))) != p + "/trajectory.h5"
    ):
        return "raw_identity_mismatch", None
    if not all(
        str(m.get(key, "")).startswith(p.split("/", 1)[1] + "/recordings/MP4/")
        for key in ["wrist_mp4_path", "ext1_mp4_path"]
    ):
        return "view_path_missing", None
    n = (
        m["trajectory_length"] - 1
    )  # metadata estimate from independent TFDS alignment audit, actual media still required
    counts = frames(n, K[p])
    if counts is None:
        return "bounds", None
    kept, ngrid, kg = counts
    if kg == 0:
        return "empty_grid", None
    task_verified = bool(
        re.match(RULE[task], str(m.get("current_task", "")).strip().lower())
    )
    scene_ok = not any(
        missing(m.get(k)) for k in ["building", "robot_serial", "scene_id"]
    )
    room = " ".join(str(m.get("building", "")).lower().split())
    site = (lab, room, m.get("robot_serial"))
    scene = (*site, m.get("scene_id"))
    reason = (
        "task_not_confirmed"
        if not task_verified
        else "missing_scene"
        if not scene_ok
        else "valid_metadata"
    )
    return reason, dict(
        id=digest((k, p)),
        task=task,
        lab=lab,
        filter_label=reason,
        n=n,
        kept=kept,
        ngrid=ngrid,
        kgrid=kg,
        site=digest(site),
        scene=digest(scene),
        raw_scene_id=digest((lab, m.get("scene_id"))),
        source_md5=it["md5Hash"],
    )


def possibility(sizes):
    # Exactly test existence of disjoint scene groups yielding 25/20/20, allowing excess discarded.
    a, b, c = 25, 20, 20
    if len(sizes) < 3 or sum(sizes) < 65:
        return False
    states = {(0, 0, 0)}
    for n in sorted(sizes, reverse=True):
        states = (
            {(min(a, x + n), y, z) for x, y, z in states}
            | {(x, min(b, y + n), z) for x, y, z in states}
            | {(x, y, min(c, z + n)) for x, y, z in states}
        )
        if (a, b, c) in states:
            return True
    return False


def matrix_stats(df, labs, out):
    valid = df[df.filter_label == "valid_metadata"]

    def mat(d, value=None):
        g = d.groupby(["task", "lab"])
        s = g.size() if value is None else g[value].nunique()
        return s.unstack(fill_value=0).reindex(
            index=sorted(TASKS), columns=labs, fill_value=0
        )

    for name, d in [
        ("language_and_frames", df),
        ("task_confirmed", df[df.filter_label != "task_not_confirmed"]),
        ("verified", valid),
    ]:
        mat(d).to_csv(out / (name + ".csv"))
    for f in ("site", "scene", "raw_scene_id"):
        mat(valid, f).to_csv(out / (f + "_counts.csv"))
    T = mat(valid)
    print(T.to_string())
    groups = []
    for (task, lab), d in valid.groupby(["task", "lab"]):
        g = [
            possibility(d.groupby(key).size().values.tolist())
            for key in ("scene", "site")
        ]
        groups.append((task, lab, len(d), *g))
    G = pd.DataFrame(groups, columns=["task", "lab", "eligible", "by_scene", "by_site"])
    G.to_csv(out / "target_splits.csv", index=False)
    markets = []
    for key in ("by_scene", "by_site"):
        for lab in labs:
            target = G[(G.lab == lab) & G[key]].task
            graph = T.loc[target].drop(columns=lab) >= 45
            deg = graph.sum(axis=1)
            w = graph.sum(axis=0)
            ok = bool(
                (deg > 0).sum() >= 3
                and (w > 0).sum() >= 3
                and (deg > 2).any()
                and (w > 2).any()
            )
            markets.append(
                (
                    lab,
                    key,
                    len(target),
                    int((deg > 0).sum()),
                    int((w > 0).sum()),
                    int(w.sum()),
                    int((deg > 2).sum()),
                    int((w > 2).sum()),
                    ok,
                )
            )
    M = pd.DataFrame(
        markets,
        columns=[
            "target_lab",
            "grouping",
            "target_tasks",
            "active_buyers",
            "suppliers",
            "edges",
            "buyers_deg_gt2",
            "suppliers_deg_gt2",
            "structural",
        ],
    )
    M.to_csv(out / "market_feasibility.csv", index=False)
    print("structural candidates", M[M.structural].to_string(index=False))
    print("per-edge 45+", int((T >= 45).sum().sum()))
    sums = valid.groupby("task")[["n", "kept", "ngrid", "kgrid"]].sum()
    sums["retained_fraction"] = sums.kgrid / sums.ngrid
    sums.to_csv(out / "frame_summary.csv")
    print(
        "frames",
        valid.n.sum(),
        valid.kept.sum(),
        "grid",
        valid.ngrid.sum(),
        valid.kgrid.sum(),
        "unchanged",
        int((valid.ngrid == valid.kgrid).sum()),
    )


def main():
    out = Path("reports/droid")
    out.mkdir(exist_ok=True, parents=True)
    Path("store/derived").mkdir(exist_ok=True, parents=True)
    assert (raw / "objects/done.txt").is_file()
    E = items()
    assert len(E) == int((raw / "objects/done.txt").read_text())
    C, R = select(E)
    print("complete raw listing", len(E), C)
    assert len(R) == C["candidate"]
    J = load("keep_ranges_1_0_1.json")
    K = {
        k.split("--")[1].rsplit("/trajectory.h5", 1)[0].split("/r2d2-data-full/")[1]: v
        for k, v in J.items()
    }
    assert len(K) == len(J)
    labs = sorted(set(p.split("/")[0] for k, p, it in E))
    kcounts = Counter()
    rows = []
    for row in R:
        reason, record = check(row, K)
        kcounts[reason] += 1
        if record:
            rows.append(record)
    print("checks", kcounts)
    if kcounts["pending"] or kcounts["bad_checksum"]:
        raise RuntimeError("incomplete fetch")
    data = pd.DataFrame(rows)
    assert data.id.is_unique and sum(kcounts.values()) == len(R)
    data.to_csv("store/derived/" + out.name + "_episodes.csv", index=False)
    matrix_stats(data, labs, out)
    print(
        "covered source count",
        len(labs),
        "missing from raw listing",
        set(k.split("/")[0] for k in K) - set(labs),
    )
    summary = {
        "filters": len(K),
        "filter_success": sum("/success/" in k for k in K),
        "success_filter_empty": sum("/success/" in k and not v for k, v in K.items()),
        "gcs_objects": len(E),
        "screen": dict(C),
        "checks": dict(kcounts),
        "verified_count": kcounts["valid_metadata"],
        "metadata_only": True,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
