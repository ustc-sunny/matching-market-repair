import random, unittest
from unittest.mock import patch
import repair as r
from repair import E, V, begin, pack, T, certify, run
from air_allocation import oracle


class Tests(unittest.TestCase):
    def test_pack(self):
        assert len(list(pack(dict.fromkeys(E, 1)))) == 2
        for seed in range(100):
            rnd = random.Random(seed)
            D = {e: rnd.randrange(12) for e in E}
            sched = list(pack(D))
            self.assertEqual(len(sched), T(D))
            for events in sched:
                assert (
                    len(events) == len(set(events))
                    and max(r.Counter("".join(events)).values()) <= 2
                )
            assert all(sum(e in batch for batch in sched) == D[e] for e in E)

    def test_certificates(self):
        rng = random.Random(312)
        hits = r.Counter()
        for it in range(800):
            R = frozenset(oracle({e: rng.random() - 0.2 for e in E}, set())[0])
            mu = {
                e: rng.choice([-0.01, 0, 0.003, 0.005, 0.01, 0.015, 0.1, 0.3, 0.6])
                for e in E
            }
            box = {e: (v, v) for e, v in mu.items()}
            chosen = rng.sample(E, 3)
            for e in chosen:
                a, b = box[e]
                box[e] = (a - 0.002, b + 0.002)
            L = {e: a + 0.005 * (e in R) for e, (a, b) in box.items()}
            U = {e: b + 0.005 * (e in R) for e, (a, b) in box.items()}
            outs = {
                "renew": r.renewal(box, R, L, U),
                "locks": r.locks(box, L, U),
                "proposals": r.proposals(box, L, U),
            }
            for k, o in outs.items():
                if o is None:
                    continue
                hits[k] += 1
                for vals in r.itertools.product(
                    *[(box[e][0], mu[e], box[e][1]) for e in chosen]
                ):
                    assert o == oracle(mu | dict(zip(chosen, vals)), R)[0], (
                        k,
                        mu,
                        box,
                        R,
                        o,
                    )
        assert len(hits) == 3, hits
        print("nonempty tests", hits)

    def test_complete_box(self):
        box = {e: (-0.001, -0.001) for e in E}
        assert certify(box, frozenset({"AX"}))[0] == set()
        assert certify({e: (-1, 1) for e in E}, frozenset())[0] is None

    def test_hold_and_cancel(self):
        calls = []
        st = begin()

        def trial(t, e, y, k):
            calls.append((t, e))
            return 0.1, 0

        def fake(b, R):
            fake.n += 1
            return (frozenset(), "fake") if fake.n == 3 else (None, None)

        fake.n = 0
        ans = run(st, set(), "RLR", trial, H=1, check=fake)
        assert (ans["pub"], ans["ready"], ans["launches"]) == (1, 1, len(calls))
        assert len(calls) > 1 and sum(x.can for x in st.values()) == len(calls)
        assert all(x.pre == x.can == x.issued for x in st.values())
        st = begin()
        a = run(st, set(), "RLR", trial, H=1)
        assert a["status"] == "cap" and sum(x.can for x in st.values()) == 0

    def test_out_of_order_drain(self):
        R = frozenset("AX AY BY BZ CX CZ".split())
        mu = {e: v / 100 for e, v in zip(E, [4, 8, 6, 6, 9, 7, 7, 3, 9])}

        def observe(self, n, y):
            assert n == self.pre + 1
            self.pre = n
            self.mean = y
            self.raw = (y - 0.019 / n**0.5, y + 0.019 / n**0.5)
            self.mon = self.shrink(self.mon)

        def scripted(st, rule, z):
            return iter([("AX", "CX"), ("AX", "BX"), ("BX", "CX")]), 3, 8

        expected = frozenset("AY AZ BX BY CX CZ".split())
        for monitor, cap in [(True, 5), (False, 5), (True, 4)]:
            st = begin()
            hist = []
            for e, s in st.items():
                for n in range(1, (2 if e[1] == "X" else 16) + 1):
                    s.issued += 1
                    observe(s, n, mu[e])
                s.commit()

            def send(t, e, y, k):
                return mu[e], {("AX", 3): 2, ("BX", 3): 3, ("BX", 4): 2}.get((e, k), 0)

            with (
                patch.object(r.Edge, "observe", observe),
                patch.object(r, "phase", scripted),
            ):
                a = run(
                    st,
                    R,
                    "RLR",
                    send,
                    H=cap,
                    monitor=monitor,
                    emit=lambda *x: hist.append(x),
                )
            assert (
                a["pub"] == (3 if monitor else 5)
                and a["launches"] == 6
                and a["peak_backlog"] == 1
            ), a
            assert (
                a["ready"] == (5 if cap == 5 else None) and set(a["orders"]) == expected
            )
            assert sum(x[0] == "publish" for x in hist) == 1
            assert st["BX"].can == (4 if cap == 5 else 2)

    def test_shadow(self):
        def go(mon):
            log = []

            def trial(t, e, v, k):
                log.append((t, e, v, k))
                return (
                    0.8 if e[0] + e[1] in ["AX", "AY", "BY", "BZ", "CX", "CZ"] else -0.8
                ), k % 4

            a = run(begin(), set(), "RLR", trial, H=2000, monitor=mon)
            return a, log

        a, x = go(True)
        b, y = go(False)
        assert x == y[: len(x)] and a["pub"] <= b["pub"] and a["ready"] <= b["ready"]
        assert a["orders"] == b["orders"]


if __name__ == "__main__":
    unittest.main()
