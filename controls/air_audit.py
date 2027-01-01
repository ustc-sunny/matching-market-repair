"""Audit station/time eligibility. No test metrics, no fitting."""

from pathlib import Path
import zipfile, io, hashlib, math, json
import numpy as np, pandas as pd

raw = Path("store/raw/beijing.zip")
out = Path("reports")
out.mkdir(exist_ok=True)
blob = raw.read_bytes()
assert (
    hashlib.sha256(blob).hexdigest()
    == "b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4"
)
z = zipfile.ZipFile(io.BytesIO(blob))
z2 = zipfile.ZipFile(io.BytesIO(z.read("PRSA2017_Data_20130301-20170228.zip")))
cols = ["PM2.5", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]
full = pd.date_range("2013-03-01", "2017-03-01", inclusive="left", freq="h")
result = []
blocks = []
role = []
kept = []
for member in sorted(z2.namelist()):
    if not member.endswith(".csv"):
        continue
    df = pd.read_csv(
        io.BytesIO(z2.read(member)),
        usecols=["year", "month", "day", "hour", "station"] + cols,
    )
    assert df.station.nunique() == 1
    station = df.station.iloc[0]
    ts = pd.to_datetime(df[["year", "month", "day", "hour"]])
    assert not ts.duplicated().any() and ts.is_monotonic_increasing
    assert df.station.isna().sum() == 0 and pd.DatetimeIndex(ts).equals(full)
    df.index = full
    # Do not evaluate completeness of the sealed test outcomes during model selection.
    dev = df[df.index < "2016-03-01"]
    ok = (
        dev[cols].notnull().all(axis=1)
        & dev["PM2.5"].shift(-1).notnull()
        & (dev.index.hour < 23)
    )
    rec = {"station": station, "n_rows": len(df), "sealed_rows": len(df) - len(dev)}
    for y in (2013, 2014):
        counts = []
        for j in range(52):
            t = pd.Timestamp(y, 3, 1) + pd.Timedelta(days=7 * j)
            n = int(ok[(ok.index >= t) & (ok.index < t + pd.Timedelta(days=7))].sum())
            use = n >= math.ceil(0.8 * 7 * 23)
            blocks.append((station, y, j, t.date(), n, int(use)))
            if use:
                counts.append(n)
        rec["blocks_" + str(y)] = len(counts)
        rec["combinations_" + str(y)] = math.comb(len(counts), 3)
    rec["reference_valid"] = int(
        ok[
            (ok.index >= pd.Timestamp("2015-03-01") - pd.Timedelta(days=28))
            & (ok.index < "2015-03-01")
        ].sum()
    )
    rec["validation_valid"] = int(
        ok[(ok.index >= "2015-03-01") & (ok.index < "2016-03-01")].sum()
    )
    result.append(rec)
table = pd.DataFrame(result).sort_values("station")
assert len(table) == table.station.nunique() == 12
table.to_csv(out / "air_stations.csv", index=False)
pd.DataFrame(
    blocks,
    columns=["station", "year", "block", "start", "valid_hour_pairs", "eligible"],
).to_csv(out / "air_blocks.csv", index=False)
S = table.station.tolist()
groups = [S[j : j + 3] for j in range(0, 12, 3)]
for i, group in enumerate(groups):
    for j, st in enumerate(group):
        role.append((i, "buyer", "ABC"[j], st))
    for j, st in enumerate(groups[(i + 1) % 4]):
        role.append((i, "provider", "XYZ"[j], st))
pd.DataFrame(role, columns=["market", "role", "id", "station"]).to_csv(
    out / "air_roles.csv", index=False
)
print(table.to_string(index=False))
print(
    "total rows",
    table.n_rows.sum(),
    "sealed",
    table.sealed_rows.sum(),
    "valid blocks",
    table.blocks_2013.sum() + table.blocks_2014.sum(),
    "of",
    len(blocks),
)
print(
    "per version min/max",
    table[["blocks_2013", "blocks_2014"]].min().min(),
    table[["blocks_2013", "blocks_2014"]].max().max(),
)
