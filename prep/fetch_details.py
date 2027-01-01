"""Rate-limited retrieval of published DROID 1.0.1 metadata only. No images."""

import json, hashlib, base64, random, threading, concurrent.futures, time
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import quote
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from tasks import classify, TASKS

raw = Path("store/raw")


def load(f):
    return json.loads((raw / f).read_bytes())


def items():
    entries = {}
    for f in (raw / "objects").glob("*.json"):
        for it in json.loads(f.read_bytes()).get("items", []):
            name = it["name"]
            p, fn = name[0:].split("1.0.1/")[1].rsplit("/", 1)
            k = fn[9:-5]
            assert name not in entries
            entries[name] = (k, p, it)
    return list(entries.values())


def select(entries):
    A = load("droid_language_annotations.json")
    K = {
        k.split("--")[1].rsplit("/trajectory.h5", 1)[0].split("/r2d2-data-full/")[1]: v
        for k, v in load("keep_ranges_1_0_1.json").items()
    }
    np = Counter(p for k, p, it in entries)
    nk = Counter(k for k, p, it in entries)
    counts = Counter()
    selected = []
    for k, p, it in sorted(entries):
        if np[p] != 1:
            why = "path_ambiguous"
        elif nk[k] != 1:
            why = "id_ambiguous"
        elif p.split("/")[0] != k.split("+")[0]:
            why = "lab_mismatch"
        elif k not in A:
            why = "no_language"
        elif p not in K:
            why = "no_filter"
        elif not K[p]:
            why = "empty"
        else:
            task = classify(A[k])
            if task in TASKS:
                selected.append((task, k, p, it))
                why = "candidate"
            else:
                why = task
        counts[why] += 1
    return counts, selected


def dest(k, p):
    key = hashlib.sha256((k + " " + p).encode()).hexdigest()
    return raw / "details" / key[:2] / (key + ".json")


local = threading.local()


def one(row):
    task, k, p, it = row
    f = dest(k, p)
    if f.is_file():
        content = f.read_bytes()
        if (
            len(content) == int(it["size"])
            and base64.b64encode(hashlib.md5(content).digest()).decode()
            == it["md5Hash"]
        ):
            return "cached"
    if not hasattr(local, "s"):
        local.s = requests.Session()
        local.s.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=2,
                    backoff_factor=1,
                    status_forcelist=[429, 500, 502, 503, 504],
                )
            ),
        )
    try:
        start = time.monotonic()
        r = local.s.get(
            "https://storage.googleapis.com/gresearch/" + quote(it["name"], safe="/"),
            timeout=(8, 15),
        )
        if r.status_code != 200:
            return "http_" + str(r.status_code)
        content = r.content
        if (
            len(content) != int(it["size"])
            or base64.b64encode(hashlib.md5(content).digest()).decode() != it["md5Hash"]
        ):
            return "checksum"
        meta = json.loads(content)
        if not isinstance(meta, dict):
            return "schema"
        f.parent.mkdir(exist_ok=True, parents=True)
        tmp = f.with_suffix(".part")
        tmp.write_bytes(content)
        tmp.replace(f)
        return "ok"
    except Exception as ex:
        return type(ex).__name__
    finally:
        time.sleep(max(0, 0.45 - (time.monotonic() - start)))


def main():
    all_rows = items()
    assert len(all_rows) == int((raw / "objects/done.txt").read_text())
    print("entries", len(all_rows))
    counts, selected = select(all_rows)
    print("screen", counts)
    groups = defaultdict(list)
    for row in selected:
        groups[row[0], row[2].split("/")[0]].append(row)
    for g, rows in sorted(groups.items()):
        random.Random("41000 " + str(g)).shuffle(rows)
    if not groups:
        raise RuntimeError("No matching DROID episodes")
    limit = max(map(len, groups.values()))
    rows = [
        row
        for i in range(limit)
        for g, block in sorted(groups.items())
        for row in block[i : i + 1]
    ]
    print("stratified request", len(rows), "groups", len(groups))
    t = time.time()
    stats = Counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=18) as pool:
        for start in range(0, len(rows), 200):
            part = rows[start : start + 200]
            stats.update(pool.map(one, part))
            print(start + len(part), stats, round(time.time() - t, 2))
            if sum(stats.values()) - stats["cached"] - stats["ok"] > max(
                15, 0.05 * sum(stats.values())
            ):
                raise RuntimeError("too many retrieval errors")
    if sum(stats.values()) != stats["cached"] + stats["ok"]:
        raise RuntimeError("Missing or corrupt metadata. Rerun this step to retry.")


if __name__ == "__main__":
    main()
