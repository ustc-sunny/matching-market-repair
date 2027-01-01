import unittest

import pandas as pd

from wrist import provider_layout


class WristPoolTests(unittest.TestCase):
    def test_provider_layout_is_sparse_and_ordered(self):
        pairs = [(i % 4, i) for i in range(12)]
        pairs += [((i + 1) % 4, i) for i in range(11)]
        rows = [("provider", str(t), f"lab{j:02d}") for t, j in pairs]
        rows += [rows[0], ("sealed", "0", "other")]
        cohort = pd.DataFrame(rows, columns=["role", "task", "lab"])
        maps, edges = provider_layout(cohort.iloc[::-1])
        self.assertEqual(edges, sorted("ABCD"[t] + "abcdefghijkl"[j] for t, j in pairs))
        self.assertNotIn("other", maps[1])
        self.assertEqual((maps, edges), provider_layout(cohort))
