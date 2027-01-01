"""Preselect a candidate manifest by metadata only. Share a role across all tasks at a site."""

from pathlib import Path
import pandas as pd, numpy as np, hashlib
from scipy.optimize import Bounds, LinearConstraint, milp
from screen import digest

data = pd.read_csv("store/derived/droid_episodes.csv")
data = data[data.filter_label == "valid_metadata"]
T = pd.read_csv("reports/droid/verified.csv", index_col=0)
market = pd.read_csv("reports/droid/market_feasibility.csv")
target = pd.read_csv("reports/droid/target_splits.csv")
roles = {"reference": 25, "validation": 20, "sealed": 20}
candidates = []
for lab in sorted(
    market.loc[market.structural & (market.grouping == "by_site"), "target_lab"]
):
    tasks = sorted(target.loc[(target.lab == lab) & target.by_site, "task"])
    z = data[(data.lab == lab) & data.task.isin(tasks)]
    counts = pd.crosstab(z.site, z.task).loc[:, tasks]
    n = len(counts)
    scores = np.array(
        [
            int(digest((41000, r, site))[:10], 16) / float(2**40)
            for r in roles
            for site in counts.index
        ]
    )
    constraints = [LinearConstraint(np.tile(np.eye(n), (1, 3)), 1, 1)]
    for h, (role, need) in enumerate(roles.items()):
        unit = np.zeros((len(tasks), 3 * n))
        unit[:, h * n : (h + 1) * n] = counts.values.T
        constraints.append(LinearConstraint(unit, need, np.inf))
    res = milp(
        scores,
        integrality=np.ones(len(scores)),
        bounds=Bounds(0, 1),
        constraints=constraints,
    )
    print(lab, "global across tasks", res.message)
    if not res.success:
        continue
    alloc = res.x.reshape(3, n)
    for h, (role, need) in enumerate(roles.items()):
        for task in tasks:
            d = z.loc[
                (z.task == task) & z.site.isin(counts.index[alloc[h] > 0.5])
            ].sort_values("id")
            assert len(d) >= need
            candidates.append(d.head(need).assign(role=role, target_lab=lab))
    for task in tasks:
        for source in T.columns:
            if source == lab or T.loc[task, source] < 45:
                continue
            d = data[(data.lab == source) & (data.task == task)].sort_values("id")
            candidates.append(d.head(45).assign(role="provider", target_lab=lab))
if candidates:
    x = pd.concat(candidates).sort_values(["target_lab", "task", "role", "lab", "id"])
    assert not x.duplicated(["target_lab", "id"]).any()
    assert x.groupby(["target_lab", "site"]).role.nunique().max() == 1
    assert x.groupby(["target_lab", "raw_scene_id"]).role.nunique().max() == 1, (
        "shared scene_id across site roles"
    )
    dest = Path("store/derived/metadata_manifest.csv")
    x.to_csv(dest, index=False)
    assert (
        hashlib.sha256(dest.read_bytes()).hexdigest()
        == "398688fa37fe44978e5704dc35dfdf72afcc2bf5fbf4a6d0371a5b8baf325762"
    ), "Metadata cohort mismatch. Check input version and MILP solver."
    print("manifest", len(x), hashlib.sha256(dest.read_bytes()).hexdigest())
    y = x.groupby(["target_lab", "task", "role"]).size().unstack()
    y["sources"] = y.provider // 45
    y.to_csv("reports/droid/joint_split.csv")
    print(y.to_string())
else:
    raise RuntimeError("Cannot allocate disjoint sites for the configured roles")
