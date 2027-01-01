"""Same lab/task deterministic reserves, with original manifest and failure data unchanged."""

from validate_media import manifest, rows, work, digest, validate, out
import pandas as pd
import json, concurrent.futures
from pathlib import Path

root = Path("store/derived")
vdir = root / "reserve_audit"
vdir.mkdir(exist_ok=True)
st = pd.read_csv(root / "media_status.csv")
assert set(st.id) == set(manifest.id) and st.id.is_unique
bad = st[st.status != "ok"].sort_values("id")
assert len(bad) == 13 and set(bad.role) == {"provider"}, (
    "Unexpected media failures. Check media_status.csv and retry interrupted downloads before using reserves."
)
all_df = pd.read_csv(root / "droid_episodes.csv")
extra = all_df[
    (all_df.filter_label == "valid_metadata") & (~all_df.id.isin(st.id))
].sort_values("id")
work.update({digest((r[1], r[2])): r for r in rows})


def group(pair):
    (lab, task), miss = pair
    cand = extra[(extra.lab == lab) & (extra.task == task)]
    assert (
        cand.id.min()
        > manifest[(manifest.lab == lab) & (manifest.task == task)].id.max()
    )
    j = 0
    matches = []
    with open(vdir / (lab + "_" + task + ".jsonl"), "w") as log:
        for ix in cand.id.iloc[: len(miss) * 3 + 3]:
            rec = validate(ix)
            old = miss.iloc[j].id
            log.write(
                json.dumps(
                    dict(
                        lab=lab, task=task, old=old, candidate=ix, status=rec["status"]
                    )
                )
                + "\n"
            )
            log.flush()
            print(lab, task, rec["status"], flush=True)
            if rec["status"] == "ok":
                matches.append((old, ix))
                j += 1
            if j == len(miss):
                break
    return matches


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    pairs = dict(
        item
        for group_pairs in pool.map(group, bad.groupby(["lab", "task"]))
        for item in group_pairs
    )
print("reserves found", len(pairs), "required", len(bad))
pd.DataFrame(pairs.items(), columns=["old", "reserve"]).to_csv(
    vdir / "map.csv", index=False
)
assert len(pairs) == len(bad)
fixed = manifest.copy()
for old, new in pairs.items():
    a = fixed.index[fixed.id == old][0]
    rec = extra.loc[extra.id == new].iloc[0]
    assert fixed.loc[a, "task"] == rec.task and fixed.loc[a, "lab"] == rec.lab
    for col, val in rec.items():
        fixed.at[a, col] = val
assert fixed.id.is_unique and fixed.groupby("site").role.nunique().max() == 1
assert fixed.groupby("raw_scene_id").role.nunique().max() == 1
assert fixed[fixed.role != "provider"].equals(manifest[manifest.role != "provider"])
checks = pd.DataFrame(json.loads((out / (i + ".json")).read_bytes()) for i in fixed.id)
assert len(checks) == 1295 and checks.status.eq("ok").all()
for col in ("wrist_decoded_sha256", "ext1_decoded_sha256", "traj.h5_sha256"):
    assert checks[col].is_unique, col
assert fixed[fixed.role == "provider"].groupby(["task", "lab"]).size().eq(45).all()
import hashlib

candidate = fixed.to_csv(index=False).encode()
if (
    hashlib.sha256(candidate).hexdigest()
    != "a969a88768bc7171c1c525e227dc0d7d5617746c6b9c38315bed7ac9d37fbd6c"
):
    raise RuntimeError("Candidate cohort differs. Check failed media and reserve IDs.")
(vdir / "candidate.csv").write_bytes(candidate)
print("PASS metadata, lengths and exact duplicate checks.")
