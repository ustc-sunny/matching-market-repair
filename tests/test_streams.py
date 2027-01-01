"""A deterministic, data-free integration test. No files are downloaded."""

import unittest
import numpy as np
import adaptive
import graph as g
import replay
from run_market import simulate, target, budgets, summarize


def fixture():
    ranks = dict.fromkeys("XYZ", "ABC")
    g.setup([i + j for i in "ABC" for j in ranks], ranks)
    adaptive.configure()
    pool = {}
    for e in g.E:
        for v in (0, 1):
            y = 0.85 if e in ("AX", "AY", "BY", "BZ", "CX", "CZ") else -0.65
            if e == "AX" and v:
                y = -0.55
            pool[e, v] = [(y + (n % 3 - 1) * 0.015, n % 4) for n in range(30)]
    return pool, ranks


class ReplayTests(unittest.TestCase):
    def test_shared_history(self):
        pool, ranks = fixture()
        init = replay.empty()
        R = frozenset()
        rec, z = simulate(init, R, pool, 3, "batch", shadow=True, horizon=5000)
        self.assertIsNotNone(rec["run"]["ready"])
        ref = target(pool, ranks, init, R)
        self.assertEqual(set(rec["run"]["orders"]), ref)
        saved = replay.save(init)
        cp = replay.fork(init, ref, "X", 1)
        goal = target(pool, ranks, cp, ref)
        self.assertNotEqual(ref, goal)
        for m in ("batch", "overlap", "priority", "all"):
            a, x = simulate(
                replay.fork(cp, ref), ref, pool, 3, m, shadow=True, horizon=5000
            )
            b, y = simulate(
                replay.fork(cp, ref), ref, pool, 3, m, shadow=False, horizon=5000
            )
            self.assertTrue(np.array_equal(x, y))
            self.assertEqual(a["events"], b["events"])
            self.assertEqual(a["after"], b["after"])
            self.assertTrue(summarize(a, goal)["done"])
            self.assertEqual(
                a["run"]["ready"], max(a["run"]["pub"], int(x[:, 5].max(initial=0)))
            )
        self.assertEqual(saved, replay.save(init))
        capped, _ = simulate(replay.fork(cp, ref), ref, pool, 3, "batch", horizon=1)
        self.assertIsNone(capped["run"]["ready"])
        results = {
            p: simulate(replay.fork(cp, ref), ref, pool, 3, "batch", p, horizon=5000)
            for p in ("RLR-P", "Width-P")
        }
        rows = list(budgets(cp, ref, goal, pool, 3, "X", results))
        self.assertEqual(len(rows), 18)
        self.assertTrue(all(r["cost"] <= r["limit"] for r in rows))
        self.assertTrue(
            all(
                r["unpublished"] or r["correct"]
                for r in rows
                if r["policy"] != "empirical"
            )
        )


if __name__ == "__main__":
    unittest.main()
