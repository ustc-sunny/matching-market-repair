"""List successful DROID 1.0.1 episodes in the public metadata index."""

import json, requests, hashlib
from pathlib import Path

base = Path("store/raw")
out = base / "objects"
out.mkdir(exist_ok=True, parents=True)
s = requests.Session()
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

s.mount(
    "https://",
    HTTPAdapter(
        max_retries=Retry(
            total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504]
        )
    ),
)
prefix = "robotics/droid_raw/1.0.1/"
token = ""
seen = set()
n = 0
for i in range(1900):
    p = dict(
        prefix=prefix,
        matchGlob=prefix + "*/success/*/*/metadata_*.json",
        fields="items(name,md5Hash,size),nextPageToken",
        maxResults=1000,
    )
    if token:
        p["pageToken"] = token
    f = out / (hashlib.sha256(token.encode()).hexdigest() + ".json")
    if not f.exists():
        res = s.get(
            "https://storage.googleapis.com/storage/v1/b/gresearch/o",
            params=p,
            timeout=30,
        )
        if not res.ok:
            print(res.status_code, res.text[:200])
            res.raise_for_status()
        tmp = f.with_suffix(".part")
        tmp.write_bytes(res.content)
        tmp.replace(f)
    x = json.loads(f.read_bytes())
    items = x.get("items", [])
    assert all(
        "/success/" in it["name"]
        and "/metadata_" in it["name"]
        and it["name"].endswith(".json")
        for it in items
    )
    n += len(items)
    if i % 10 == 0:
        print(i, n)
    token = x.get("nextPageToken")
    if not token:
        print("complete", i + 1, n)
        (out / "done.txt").write_text(str(n))
        break
    if token in seen:
        raise ValueError("pagination")
    seen.add(token)
else:
    raise RuntimeError("Incomplete listing: page limit exceeded")
