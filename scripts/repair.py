"""Two-character edge IDs. Fixed 3x3 controller, zero or delayed feedback."""

import math, itertools, heapq
from dataclasses import dataclass
from collections import Counter
from functools import lru_cache

B = "ABC"
S = "XYZ"
V = B + S
E = tuple(i + j for i in B for j in S)
rank = {i + j: dict(X="CBA", Y="BAC", Z="ACB")[j].index(i) for i, j in E}
A = math.log(4 * 9 * 900000**2 / 0.01)


@dataclass
class Edge:
    version: int = 2013
    issued: int = 0
    pre: int = 0
    can: int = 0
    mean: float = 0.0
    m2: float = 0.0
    mon: tuple = (-1.0, 1.0)
    plan: tuple = (-1.0, 1.0)
    raw: tuple = (-1.0, 1.0)
    resets: int = 0

    def shrink(self, p):
        l = max(p[0], self.raw[0])
        u = min(p[1], self.raw[1])
        if l <= u:
            return (l, u)
        self.resets += 1
        return self.raw

    def observe(self, n, y):
        assert self.pre + 1 == n and n <= 900000 and -1 <= y <= 1
        self.pre = n
        d = y - self.mean
        self.mean += d / n
        self.m2 += d * (y - self.mean)
        if n > 1:
            r = math.sqrt(2 * A * max(0, self.m2) / (n * (n - 1))) + 14 * A / (
                3 * (n - 1)
            )
            self.raw = (max(-1, self.mean - r), min(1, self.mean + r))
        self.mon = self.shrink(self.mon)

    def commit(self):
        assert self.pre == self.issued
        self.can = self.pre
        self.plan = self.shrink(self.plan)


def renewal(box, R, L, U):
    if not R or any(box[e][0] <= 0 for e in R):
        return None
    g = {v: [] for v in V}
    for i, j in R:
        g[j].append(i)
    for e in E:
        if e in R or box[e][1] <= 0:
            continue
        i, j = e
        H = [a for a in R if a[0] == i]
        if len(H) == 2 and U[e] < min(L[h] for h in H):
            continue
        if len(g[j]) < 2 or any(rank[e] < rank[k + j] for k in g[j]):
            return None
        g[i].append(j)
    color = {}

    def visit(v):
        if v in color:
            return color[v] == 2
        color[v] = 1
        if not all(visit(w) for w in g[v]):
            return False
        color[v] = 2
        return True

    return R if all(visit(v) for v in V) else None


def locks(box, L, U):
    left = list(E)
    cap = dict.fromkeys(V, 2)
    fixed = set()
    while left:
        active = {e[0] for e in left if box[e][1] > 0}
        left = [e for e in left if e[0] in active]
        if not left:
            break
        for e in left:
            if box[e][0] <= 0:
                continue
            i, j = e
            if sum(h[1] == j and rank[h] < rank[e] for h in left) >= cap[j]:
                continue
            if sum(h[0] == i and h != e and U[h] >= L[e] for h in left) >= cap[i]:
                continue
            fixed.add(e)
            cap[i] -= 1
            cap[j] -= 1
            left = [h for h in left if h != e and cap[h[0]] and cap[h[1]]]
            break
        else:
            return None
    return frozenset(fixed)


def proposals(box, L, U):
    todo = {i: [e for e in E if e[0] == i and box[e][1] > 0] for i in B}
    held = set()
    while True:
        offered = set()
        for i in B:
            n = 2 - sum(e[0] == i for e in held)
            if not n or not todo[i]:
                continue
            cand = sorted(
                [e for e in todo[i] if sum(box[e]) > 0], key=lambda e: (-L[e] - U[e], e)
            )[:n]
            if not cand or any(box[e][0] <= 0 for e in cand):
                return None
            rest = [e for e in todo[i] if e not in cand]
            if rest and (
                len(cand) < n or min(L[e] for e in cand) <= max(U[e] for e in rest)
            ):
                return None
            offered.update(cand)
            todo[i] = rest
        if not offered:
            return frozenset(held)
        held.update(offered)
        for j in S:
            ordered = sorted((e for e in held if e[1] == j), key=rank.get)
            held.difference_update(ordered[2:])


def certify(box, R):
    L = {e: box[e][0] + 0.005 * (e in R) for e in E}
    U = {e: box[e][1] + 0.005 * (e in R) for e in E}
    out = renewal(box, R, L, U)
    if out is not None:
        return out, "renew"
    out = locks(box, L, U)
    if out is not None:
        return out, "lock"
    out = proposals(box, L, U)
    return out, "propose" if out is not None else None


def T(D):
    return max(
        [0, *D.values()]
        + [(sum(n for e, n in D.items() if v in e) + 1) // 2 for v in V]
    )


@lru_cache(maxsize=4096)
def choice(allowed, forced, low, high):
    # Enumerate feasible binary integral roundings for nine edges. No scores in this routine.
    opts = [e for e in allowed if e not in forced]
    for n in reversed(range(len(opts) + 1)):
        for x in itertools.combinations(opts, n):
            chosen = forced + x
            c = Counter("".join(chosen))
            if all(l <= c[v] <= h for v, l, h in zip(V, low, high)):
                return tuple(sorted(chosen))
    raise AssertionError("no integral round")


def pack(D):
    rem = D.copy()
    for t in range(T(D), 0, -1):
        allow = tuple(e for e in E if rem.get(e, 0))
        force = tuple(e for e in allow if rem[e] == t)
        total = [sum(rem[e] for e in allow if v in e) for v in V]
        pick = choice(
            allow,
            force,
            tuple(x // t for x in total),
            tuple((x + t - 1) // t for x in total),
        )
        for e in pick:
            rem[e] -= 1
        yield pick
    assert not any(rem.values())


def phase(st, rule, z):
    if rule == "RLR":
        while all(s.can >= z for s in st.values()):
            z *= 2
        D = {e: max(0, z - s.can) for e, s in st.items()}
        return pack(D), T(D), 2 * z
    assert rule == "Width"
    width = {e: x.plan[1] - x.plan[0] for e, x in st.items()}
    mx = max(width.values())
    if not mx:
        return iter(()), 0, z
    used = Counter()
    chosen = {}
    for e in sorted(E, key=lambda e: (-width[e], e)):
        if width[e] >= mx / 2 and all(used[v] < 2 for v in e):
            chosen[e] = max(1, st[e].can)
            used.update(e)
    n = max(chosen.values())
    return (
        (tuple(sorted(e for e, x in chosen.items() if x > k)) for k in range(n)),
        n,
        z,
    )


def begin():
    return {e: Edge() for e in E}


def run(st, R, rule, trial, H=10000, monitor=True, check=certify, emit=lambda *x: None):
    assert all(e.can == e.pre == e.issued for e in st.values())
    z = 1
    t = cost = checks = 0
    pub = ready = answer = proof = None
    pending = []
    buf = {e: {} for e in E}
    peak_buf = peak_pending = 0
    prefix = {}

    def test(which):
        nonlocal checks, pub, answer, proof
        checks += 1
        box = {e: getattr(s, which) for e, s in st.items()}
        a, why = check(box, R)
        if a is not None:
            assert pub is None
            pub = t
            answer = tuple(sorted(a))
            proof = which + "_" + why
            emit("publish", t, cost, proof, answer)

    def result(status):
        return dict(
            status=status,
            pub=pub,
            ready=ready,
            orders=answer,
            certificate=proof,
            rounds=t,
            launches=cost,
            peak_backlog=peak_buf,
            peak_pending=peak_pending,
            checks=checks,
            at_budget=prefix,
            resets=sum(s.resets for s in st.values()),
        )

    test("plan")
    if monitor and pub is None:
        test("mon")
    if pub is not None:
        ready = 0
        return result("ready")
    while t < H:
        schedule, left, z = phase(st, rule, z)
        if not left:
            return result("stall")
        touched = set()
        while left or pending:
            t += 1
            if left:
                batch = next(schedule)
                left -= 1
                cost += len(batch)
                touched.update(batch)
                for e in batch:
                    st[e].issued += 1
                for e in batch:
                    s = st[e]
                    k = s.issued
                    y, delay = trial(t, e, s.version, k)
                    assert delay >= 0
                    heapq.heappush(pending, (t + delay, e, k, y))
            while pending and pending[0][0] == t:
                _, e, k, y = heapq.heappop(pending)
                buf[e][k] = y
                s = st[e]
                while s.pre + 1 in buf[e]:
                    p = s.pre + 1
                    s.observe(p, buf[e].pop(p))
                    if monitor and pub is None:
                        test("mon")
                        if pub is not None:
                            left = 0
            peak_pending = max(peak_pending, len(pending))
            peak_buf = max(peak_buf, sum(map(len, buf.values())))
            if not left and not pending:
                assert not any(buf.values())
                for e in touched:
                    st[e].commit()
                emit("commit", t, cost, {e: st[e].can for e in E})
                if pub is None:
                    test("plan")
                if pub is not None:
                    ready = t
                    return result("ready")
            if t in (1000, 10000, H):
                prefix[str(t)] = cost
            if t == H:
                return result("published_open" if pub is not None else "cap")
    return result("cap")
