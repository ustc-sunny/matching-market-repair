"""Connected markets, shared trial streams and an independent allocation evaluator."""

from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
import math
import random


# Keep the original random-stream domain and wire representation across releases.
STREAM_DOMAIN = (31655405304295736).to_bytes(7, "big").decode("ascii")
BONUS = 0.005
QUOTA = 2


def wire(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(wire(parts)).digest()[:8], "big")


def save(path, data):
    raw = wire(data)
    if path.suffix == ".gz":
        raw = gzip.compress(raw, compresslevel=2, mtime=0)
    path.write_bytes(raw)


@lru_cache(maxsize=1)
def catalog(path):
    """Read the measured original and masked versions without splitting scores from times."""
    raw = path.read_bytes()
    pools = defaultdict(lambda: [None] * 30)
    for line in raw.splitlines():
        r = json.loads(line)
        edge, v, k = r["edge"], r["version"], r["batch"]
        score, ns = r["score"], r["duration_ns"]
        assert v in (0, 1) and 0 <= k < 30 and pools[edge, v][k] is None
        assert -1 <= score <= 1 and isinstance(ns, int) and ns > 0
        lag = (ns - 1) // 1_000_000
        assert r["delay"] == lag
        pools[edge, v][k] = (score, lag, ns)
    tags = sorted({tag for tag, v in pools})
    assert len(tags) == 23 and len(pools) == 46
    assert all(None not in pools[tag, v] for tag in tags for v in (0, 1))
    return tags, pools, hashlib.sha256(raw).hexdigest()


def da(graph, raw, reference):
    """Simultaneous buyer proposals, independently of the serial C++ implementation."""
    n, b, edges = graph["buyers"], graph["quota"], graph["edges"]
    ref = set(reference)
    offers = [[] for _ in range(n)]
    for e, edge in enumerate(edges):
        if raw[e] > 0:
            offers[edge[0]].append(e)
    for row in offers:
        row.sort(key=lambda e: (-raw[e] - BONUS * (e in ref), e))
    held = [[] for _ in range(2 * n)]
    index, count = [0] * n, [0] * n
    todo = set(range(n))
    while todo:
        bids = defaultdict(list)
        for i in todo:
            start = index[i]
            for e in offers[i][start:start + b - count[i]]:
                bids[edges[e][1]].append(e)
                index[i] += 1
                count[i] += 1
        todo = set()
        for j, new in bids.items():
            ranked = sorted(new + held[j], key=lambda e: edges[e][2])
            held[j] = ranked[:b]
            for e in ranked[b:]:
                i = edges[e][0]
                count[i] -= 1
                todo.add(i)
    return sorted(e for group in held for e in group)


def build(path, n, degree, replica, notice):
    """Use the same ring, priorities and paired pools for every notice on a graph."""
    tags, pools, fingerprint = catalog(path)
    # The ten-offer grid and its 50-buyer subset share a seed schedule.
    shared = degree == 10 or (n, degree) == (50, 5)
    seed = 9999 + replica if shared else seed_for(20261231, n, degree, replica, "graph")

    def key(*parts):
        return seed_for(STREAM_DOMAIN, n, seed, *parts)

    def rng(*parts):
        return random.Random(key(*parts))

    m = 2 * n
    nodes = list(range(m))
    rng("ring").shuffle(nodes)
    perm = list(range(m))
    rng("notice").shuffle(perm)
    many = perm[:n // 5]
    if shared:
        selector = random.Random(seed_for(20261231, n, degree, replica, "notice_subset"))
        one = selector.choice(many)
    else:
        one = many[0]
    changed = {"none": set(), "one": {one}, "pct10": set(many)}[notice]
    ranks = []
    for j in range(m):
        rank = list(range(n))
        rng("ranking", j).shuffle(rank)
        ranks.append(rank)

    edges, weights, past, truth = [], [], [], []
    adj = defaultdict(set)
    for i in range(n):
        ring = [nodes[(2 * i + k) % m] for k in range(3)]
        rest = [j for j in range(m) if j not in ring]
        rng("extra", i).shuffle(rest)
        for j in sorted(ring + rest[:degree - 3]):
            adj[i].add(n + j)
            adj[n + j].add(i)
            mapping = rng("map", i, j)
            tag = mapping.choice(tags)
            shift = mapping.uniform(-0.002, 0.002)
            v = int(j in changed)
            edges.append([i, j, ranks[j][i], tag, shift, v,
                          key("past", i, j, 0), key("future", i, j, v)])

            def shifted(version):
                return [(min(1., max(-1., score + shift)), lag, ns)
                        for score, lag, ns in pools[tag, version]]

            old = shifted(0)
            now = shifted(1) if v else old
            past.append(math.fsum(x[0] for x in old) / 30)
            truth.append(math.fsum(x[0] for x in now) / 30)
            weights.append(now)

    seen, queue = {0}, [0]
    for vertex in queue:
        for other in adj[vertex] - seen:
            seen.add(other)
            queue.append(other)
    assert len(seen) == n + m and len(edges) == degree * n
    graph = dict(buyers=n, providers=m, degree=degree, seed=seed, quota=QUOTA,
                 notice_order=perm, changed_providers=sorted(changed), source=fingerprint,
                 edges=edges, columns="buyer provider priority_rank source_pair shift version prior_key future_key".split())
    graph["reference"] = da(graph, past, [])
    return graph, past, truth, weights


def encode(graph, past, weights, args, method):
    """Expose old exact means only for unchanged offers in the exact-history mode."""
    ref = set(graph["reference"])
    h = -1 if args.history == "exact" else int(args.history)
    header = [graph["buyers"], graph["providers"], len(graph["edges"]), graph["quota"],
              QUOTA, args.cap, h, int(method == "Overlap"), int(args.midpoint), 0, 0]
    lines = [" ".join(map(str, header))]
    for e, (i, j, rank, _, _, v, prior, future) in enumerate(graph["edges"]):
        old = past[e] if h < 0 and not v else 0.
        row = [i, j, rank, int(e in ref), v, old, prior, future]
        row.extend(value for observation in weights[e] for value in observation)
        lines.append(" ".join(map(str, row)))
    return ("\n".join(lines) + "\n").encode()
