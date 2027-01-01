"""Offline evaluator only. No test rows, no online feedback. Exact means over all legal three-week batches."""

import numpy as np, pandas as pd, zipfile, io, itertools, time, hashlib
from pathlib import Path

out = Path("reports")
out.mkdir(exist_ok=True)
features = ["PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
z = zipfile.ZipFile("store/raw/beijing.zip")
zz = zipfile.ZipFile(io.BytesIO(z.read("PRSA2017_Data_20130301-20170228.zip")))
data = {}
for member in zz.namelist():
    if not member.endswith(".csv"):
        continue
    df = pd.read_csv(io.BytesIO(zz.read(member)), nrows=26304)
    df.index = pd.to_datetime(df[["year", "month", "day", "hour"]])
    assert df.index.max() < pd.Timestamp(2016, 3, 1)
    df["sin"] = np.sin(2 * np.pi * df.index.hour / 24)
    df["cos"] = np.cos(2 * np.pi * df.index.hour / 24)
    df["y"] = df["PM2.5"].shift(-1)
    data[df.station.iloc[0]] = df.loc[
        df.index.hour < 23, features + ["sin", "cos", "y"]
    ].dropna()
blocks = pd.read_csv(out / "air_blocks.csv", parse_dates=["start"])
role = pd.read_csv(out / "air_roles.csv")


def design(d, mu, sd):
    a = d.to_numpy()
    return np.column_stack(((a[:, :-1] - mu) / sd, np.ones(len(d)), a[:, -1]))


def fit(m):
    return np.linalg.solve(
        m[..., :-1, :-1] + np.diag([0.001] * 8 + [0]), m[..., :-1, -1:]
    )[..., 0]


def mse(w, gram, n):
    v = np.concatenate([w, -np.ones((*w.shape[:-1], 1))], axis=-1)
    return ((v @ gram) * v).sum(axis=-1) / n


res = []
tic = time.time()
scores = Path("store/derived/air_oracle")
scores.mkdir(exist_ok=True)
for market, g in role.groupby("market"):
    for _, a in g[g.role == "buyer"].iterrows():
        x = data[a.station]
        ref = x[
            (x.index >= pd.Timestamp(2015, 3, 1) - pd.Timedelta(days=28))
            & (x.index < pd.Timestamp(2015, 3, 1))
        ]
        val = x[x.index >= pd.Timestamp(2015, 3, 1)]
        mu = ref.values[:, :-1].mean(axis=0)
        sd = ref.values[:, :-1].std(axis=0)
        sd[sd == 0] = 1
        X, V = design(ref, mu, sd), design(val, mu, sd)
        H = X.T @ X
        G = V.T @ V
        base = mse(fit(H), G, len(V))
        assert np.isclose(
            base, ((V[:, :-1] @ fit(H) - V[:, -1]) ** 2).mean(), rtol=1.0e-10
        )
        for _, p in g[g.role == "provider"].iterrows():
            zdata = data[p.station]
            for year in (2013, 2014):
                b = blocks[
                    (blocks.station == p.station)
                    & (blocks.year == year)
                    & (blocks.eligible == 1)
                ]
                design_blocks = []
                for row in b.itertuples():
                    q = design(
                        zdata[
                            (zdata.index >= row.start)
                            & (zdata.index < row.start + pd.Timedelta(days=7))
                        ],
                        mu,
                        sd,
                    )
                    assert len(q) == row.valid_hour_pairs
                    design_blocks.append(q)
                C = np.stack([u.T @ u for u in design_blocks])
                idx = np.array(list(itertools.combinations(range(len(b)), 3)))
                moments = H + C[idx[:, 0]] + C[idx[:, 1]] + C[idx[:, 2]]
                w = fit(moments)
                loss = mse(w, G, len(V))
                gain = (base - loss) / (base + loss + 1.0e-8)
                assert np.isfinite(gain).all() and abs(gain).max() <= 1
                for j in [0, len(idx) // 2, len(idx) - 1]:
                    M = np.concatenate([X] + [design_blocks[q] for q in idx[j]])
                    aug = np.vstack([M[:, :-1], np.diag([np.sqrt(0.001)] * 8 + [0])])
                    y = np.r_[M[:, -1], np.zeros(9)]
                    w2 = np.linalg.lstsq(aug, y, rcond=None)[0]
                    check = np.mean((V[:, :-1] @ w2 - V[:, -1]) ** 2)
                    assert np.isclose(loss[j], check, rtol=1e-9, atol=1e-8)
                name = f"{market}_{a.id}_{p.id}_{year}"
                np.savez_compressed(
                    scores / (name + ".npz"),
                    block=b.block.values[idx],
                    gain=gain,
                    loss=loss,
                    baseline=base,
                )
                res.append(
                    [
                        market,
                        a.id,
                        a.station,
                        p.id,
                        p.station,
                        year,
                        len(gain),
                        base,
                        gain.mean(),
                        gain.std(),
                        (gain > 0).mean(),
                    ]
                )
    print("market", market, "done", time.time() - tic)
frame = pd.DataFrame(
    res,
    columns="market buyer target provider source year combinations ref_mse mean_gain sd_gain fraction_positive".split(),
)
assert len(frame) == 72
frame.to_csv(out / "air_edge_means.csv", index=False)
print(
    "evaluation only",
    frame.groupby("year").agg(
        rows=("mean_gain", "size"),
        positive=("mean_gain", lambda x: sum(x > 0)),
        min_gain=("mean_gain", "min"),
        max_gain=("mean_gain", "max"),
        combos=("combinations", "sum"),
    ),
)
