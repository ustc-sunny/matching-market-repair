"""Zero-delay, actual refit at every launch. No reads from evaluation outputs."""

import os, io, zipfile, time, random, hashlib, csv, json, copy, sys, resource
from pathlib import Path
import pandas as pd
import numpy as np
from repair import E, Edge, run, begin, choice

H = 10000
STREAM_ID = 508624658993  # Five-byte namespace of the original sampling stream.


def read_data():
    raw = Path("store/raw/beijing.zip").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
    )
    z = zipfile.ZipFile(io.BytesIO(raw))
    zz = zipfile.ZipFile(io.BytesIO(z.read("PRSA2017_Data_20130301-20170228.zip")))
    result = {}
    for f in zz.namelist():
        if not f.endswith(".csv"):
            continue
        df = pd.read_csv(io.BytesIO(zz.read(f)), nrows=26304)
        ts = pd.to_datetime(df[["year", "month", "day", "hour"]])
        assert ts.max() < pd.Timestamp(2016, 3, 1)
        df.index = ts
        df["sin"] = np.sin(2 * np.pi * df.index.hour / 24)
        df["cos"] = np.cos(2 * np.pi * df.index.hour / 24)
        df["y"] = df["PM2.5"].shift(-1)
        result[df.station.iloc[0]] = df.loc[
            df.index.hour < 23,
            ["PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "sin", "cos", "y"],
        ].dropna()
    return result


def prepare(raw, market):
    roles = pd.read_csv("reports/air_roles.csv")
    blocks = pd.read_csv("reports/air_blocks.csv", parse_dates=["start"])
    names = roles[roles.market == market].set_index("id").station.to_dict()
    parts = {}
    for i in "ABC":
        x = raw[names[i]]
        ref = x[
            (x.index >= pd.Timestamp(2015, 3, 1) - pd.Timedelta(days=28))
            & (x.index < pd.Timestamp(2015, 3, 1))
        ]
        val = x[x.index >= pd.Timestamp(2015, 3, 1)]
        mu = ref.values[:, :-1].mean(axis=0)
        sd = ref.values[:, :-1].std(axis=0)
        sd[sd == 0] = 1

        def d(s):
            return np.column_stack(
                ((s.values[:, :-1] - mu) / sd, np.ones(len(s)), s.values[:, -1])
            )

        X = d(ref)
        V = d(val)
        G = V.T @ V
        for j in "XYZ":
            source = names[j]
            z = raw[source]
            for yr in (2013, 2014):
                weeks = {}
                for row in blocks[
                    (blocks.station == source)
                    & (blocks.year == yr)
                    & (blocks.eligible == 1)
                ].itertuples():
                    q = d(
                        z[
                            (z.index >= row.start)
                            & (z.index < row.start + pd.Timedelta(days=7))
                        ]
                    )
                    assert len(q) == row.valid_hour_pairs
                    weeks[row.block] = q
                parts[(i + j, yr)] = (X, G, len(V), weeks, tuple(sorted(weeks)))
    return parts


PENALTY = np.diag([0.001] * 8 + [0])


def loss(data, gram, n):
    m = data.T @ data
    beta = np.linalg.solve(m[:-1, :-1] + PENALTY, m[:-1, -1])
    w = np.empty(10)
    w[:9] = beta
    w[-1] = -1
    return float(w @ gram @ w) / n


def sample(parts, market, seed, e, yr, k):
    X, G, n, w, keys = parts[e, yr]
    # Independent of launch order across other edges, method, scenario and wall time.
    rng = random.Random(
        STREAM_ID.to_bytes(5, "big") + f"|{market}|{seed}|{e}|{yr}|{k}".encode()
    )
    abc = tuple(sorted(rng.sample(keys, 3)))
    t = time.perf_counter_ns()
    both = np.concatenate((X, w[abc[0]], w[abc[1]], w[abc[2]]))
    loss0 = loss(X, G, n)
    aug = loss(both, G, n)
    score = (loss0 - aug) / (loss0 + aug + 1.0e-8)
    return score, abc, loss0, aug, time.perf_counter_ns() - t
