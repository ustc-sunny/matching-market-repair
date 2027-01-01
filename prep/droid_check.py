"""Pre-fit gates, diagnostic pairs, no validation or test outcomes."""

from pathlib import Path
import json, hashlib
import numpy as np, pandas as pd
from scipy.spatial.distance import pdist, squareform
from fetch_details import select, items, load
from screen import digest, check
from tasks import vote

root = Path("store/derived")
cand = root / "reserve_audit/candidate.csv"
p = Path("store/robot/reports")
p.mkdir(exist_ok=True, parents=True)
df = pd.read_csv(cand).sort_values("id").reset_index(drop=True)
assert len(df) == df.id.nunique() == 1295
for col in ["site", "scene", "raw_scene_id"]:
    assert df.groupby(col).role.nunique().max() == 1
assert df[df.role == "provider"].groupby(["task", "lab"]).size().eq(45).all()
assert all(
    (df.role == role).sum() == 4 * n
    for role, n in dict(reference=25, validation=20, sealed=20).items()
)
views = []
for view in ["ext1", "wrist"]:
    a = np.array(
        [
            np.load(Path("store/raw/media") / row.id / (view + "_audit_thumbnail.npy"))
            for row in df.itertuples()
        ],
        dtype=float,
    )
    assert a.shape == (1295, 5, 9, 16)
    views.append(squareform(pdist(a.reshape(len(df), -1), "cityblock")) / (5 * 9 * 16))
d = (views[0] + views[1]) / 2
u, v = np.triu_indices(len(df), k=1)
pair = pd.DataFrame(
    dict(
        i=u,
        j=v,
        mae=d[u, v],
        ext=views[0][u, v],
        wrist=views[1][u, v],
        role_diff=df.role.values[u] != df.role.values[v],
        site_diff=df.site.values[u] != df.site.values[v],
    )
)
cross = pair[pair.role_diff].nsmallest(20, "mae")
print(
    "pairs",
    len(pair),
    "cross role min",
    cross.mae.min(),
    "cross site min",
    pair[pair.site_diff].mae.min(),
)
print(
    "both views <=3/255",
    int(((pair.ext <= 3) & (pair.wrist <= 3)).sum()),
    "across roles",
    int(((pair.ext <= 3) & (pair.wrist <= 3) & pair.role_diff).sum()),
)
short = pd.concat(
    [pair.nsmallest(40, "mae"), cross, pair[(pair.ext <= 3) & (pair.wrist <= 3)]]
).drop_duplicates()
for k in ["i", "j"]:
    for col in ["role", "lab", "task", "id"]:
        short[k + "_" + col] = df[col].values[short[k]]
short.to_csv(p / "droid_neighbors.csv", index=False)
_, all_rows = select(items())
rows = {digest((r[1], r[2])): r for r in all_rows}
K = {
    k.split("--")[1].rsplit("/trajectory.h5", 1)[0].split("/r2d2-data-full/")[1]: v
    for k, v in load("keep_ranges_1_0_1.json").items()
}
L = load("droid_language_annotations.json")
audit = []
sample = []
masks = {}
for r in df.itertuples():
    row = rows[r.id]
    assert row[0] == r.task
    status, actual = check(row, K)
    assert status == "valid_metadata"
    assert all(str(actual[c]) == str(getattr(r, c)) for c in actual)
    ver = json.loads((root / "media_checks" / (r.id + ".json")).read_text())
    assert ver["status"] == "ok" and ver["ngrid"] == r.ngrid and ver["kgrid"] == r.kgrid
    masks[r.id] = K[row[2]]
    words = [L[row[1]]["language_instruction" + str(k)] for k in range(1, 4)]
    agree = sum(vote(w) == r.task for w in words)
    assert agree >= 2
    audit.append((r.id, r.lab, r.task, r.role, agree))
    if r.role != "sealed":
        sample.append([r.task, r.lab, r.role, r.id, *words])
a = pd.DataFrame(audit, columns=["id", "lab", "task", "role", "votes"])
a.groupby(["lab", "task", "role", "votes"]).size().rename("episodes").to_csv(
    p / "droid_votes.csv"
)
s = (
    pd.DataFrame(sample, columns=["task", "lab", "role", "id", "a", "b", "c"])
    .groupby(["task", "lab"])
    .head(2)
)
s.to_csv(p / "droid_label_samples.csv", index=False)
print("votes", a.votes.value_counts().to_dict(), "samples", len(s))
for _, r in s.iterrows():
    print(r.task, r.lab, r.a[:76], "|", r.b[:76])
print("grids", df.groupby("role")[["ngrid", "kgrid"]].sum().to_dict())
print("candidate", hashlib.sha256(cand.read_bytes()).hexdigest())
out = Path("store/robot/plan/droid_ranges.json")
out.parent.mkdir(exist_ok=True, parents=True)
encoded = json.dumps(masks).encode()
assert (
    hashlib.sha256(encoded).hexdigest()
    == "34c66fde349c7d482a218bc48c63f67fe364d41c7362d46f1aaa0c43aeb33e97"
)
out.write_bytes(encoded)
