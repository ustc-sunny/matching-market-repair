"""Small markets and fallback checks. Run directly or with unittest."""
import itertools
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'market_replay'))
import decisions as d

from collections import deque
BONUS = d.BONUS

def evaluate(graph, ref, allocation, lower, upper=None):
    """Test an allocation at raw scores, or in a box with conservative tie handling."""
    box = upper is not None
    if not box:
        upper = lower
    edges, q, n = graph['edges'], graph['quota'], graph['buyers']
    m = graph['providers']
    ref = set(ref)
    buy = [[] for _ in range(n)]
    sell = [[] for _ in range(m)]
    members = set(allocation)
    assert len(members) == len(allocation)
    arcs = [[] for _ in range(n + m)]
    degree = [0] * (n + m)
    for e in allocation:
        i, j, _ = edges[e]
        buy[i].append(e)
        sell[j].append(e)
        arcs[n + j].append(i)
        degree[i] += 1
    assert all(len(bundle) <= q for bundle in buy + sell), 'Infeasible assignment'

    def adjusted(mu, e):
        return mu[e] + (BONUS if e in ref else 0.)

    # At a point, smaller edge ID wins a tie. For an interval proof,
    # equality at the boundary generates a possible replacement arc.
    worst = [min(((adjusted(lower, e), -e) for e in row), default=None)
             for row in buy]
    last = [max((edges[e][2] for e in row), default=None) for row in sell]
    invalid = [e for e in allocation if lower[e] <= 0]
    blockers = []
    for e, (i, j, rank) in enumerate(edges):
        if e in members or upper[e] <= 0:
            continue
        u = adjusted(upper, e)
        if len(buy[i]) == q:
            wish = u >= worst[i][0] if box else (u, -e) > worst[i]
            if not wish:
                continue
        if len(sell[j]) < q or rank < last[j]:
            blockers.append(e)
        arcs[i].append(n + j)
        degree[n + j] += 1
    if not box:
        return invalid, blockers
    stable = not invalid and not blockers
    if not stable:
        return False, False, len(invalid), len(blockers)
    # This extra topological check is kept separate from stability alone.
    ready = deque(k for k, d in enumerate(degree) if d == 0)
    count = 0
    while ready:
        v = ready.popleft()
        count += 1
        for w in arcs[v]:
            degree[w] -= 1
            if degree[w] == 0:
                ready.append(w)
    return True, count == n + m, 0, 0


def category(g, ref, order, mu, truth):
    invalid, blockers = evaluate(g, ref, order, mu)
    if order == truth:
        assert not invalid and not blockers
        kind = 'exact'
    elif invalid:
        kind = 'invalid'
    elif blockers:
        kind = 'blocked'
    else:
        kind = 'stable_nonoptimal'
    return kind, invalid, blockers


G = dict(buyers=1, providers=2, quota=1, edges=[[0, 0, 0], [0, 1, 0]])


def point(mu):
    return list(zip(mu, mu))


class Severity(unittest.TestCase):
    def test_sign_at_fixed_epsilon(self):
        for eta in (.0009, .00001, 1e-12):
            positive, negative = [eta, .001], [-eta, .001]
            self.assertEqual(d.proposals(G, positive, [0]), [0])
            self.assertEqual(d.proposals(G, negative, [0]), [1])
            for order in ([1], []):
                invalid, pairs = d.realized(G, [0], order, positive)
                self.assertFalse(invalid)
                self.assertEqual(pairs[0]['edge'], 0)
                self.assertAlmostEqual(pairs[0]['delta'], (.004 if order else .005) + eta)
                self.assertFalse(d.passes(d.bound(G, [0], order, point(positive)), .002))
            self.assertEqual(d.realized(G, [0], [0], negative)[0], [0])
            self.assertFalse(d.passes(d.bound(G, [0], [0], point(negative)), .01))
            self.assertTrue(d.passes(d.bound(G, [0], [1], point(negative)), 0))

    def test_id_block_without_gain(self):
        mu = [.1, .1]
        _, pairs = d.realized(G, [], [1], mu)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]['tie_by_id'], pairs[0]['delta']), (1, 0.))
        self.assertTrue(d.passes(d.bound(G, [], [1], point(mu)), 0.))
        self.assertEqual(d.realized(G, [], [0], mu), ([], []))

    def test_unacceptable_raw_and_zero_lower(self):
        self.assertEqual(d.realized(G, [0], [], [0., -.001]), ([], []))
        self.assertTrue(d.passes(d.bound(G, [0], [], [(-.1, 0.), (-1, -.001)]), 0.))
        test = d.bound(G, [0], [0], [(0., .2), (-.1, 0.)])
        self.assertEqual((test['sign_unresolved'], test['bound']), (1, 0.))
        self.assertFalse(any(d.passes(test, eps) for eps in d.EPS))

    def test_vacant_buyer_and_full_provider(self):
        g = dict(buyers=2, providers=4, quota=1, edges=[[0, 0, 1], [1, 0, 0], [1, 1, 0]])
        mu = [.8, .1, .2]
        invalid, pairs = d.realized(g, [], [0], mu)
        self.assertEqual(invalid, [])
        self.assertEqual((pairs[0]['buyer_full'], pairs[0]['provider_full'],
                          pairs[0]['provider_displaced_edge'], pairs[0]['delta']), (0, 1, 0, .1))
        self.assertEqual(d.realized(g, [], [0, 2], mu), ([], []))
        self.assertTrue(d.passes(d.bound(g, [], [0, 2], point(mu)), 0.))
        self.assertEqual(d.realized(g, [], [1], mu)[1][0]['edge'], 2)
        self.assertAlmostEqual(d.bound(g, [], [1], point(mu))['bound'], .1)

    def test_nonoptimal_stable(self):
        # Negative-sign fixture, scaled by .05 for the fixed .005 bonus.
        g = dict(buyers=4, providers=8, quota=2, edges=[
            [0, 0, 3], [0, 1, 1], [0, 2, 0], [1, 0, 1], [1, 1, 2], [1, 3, 0],
            [2, 0, 2], [2, 1, 0], [2, 2, 1], [3, 0, 0], [3, 3, 1]])
        mu = [.05*x for x in (.8, .4, 1, .4, .8, 1, .645, 1, .55, 1, 1)]
        u, v = [1, 2, 3, 5, 7, 8, 9, 10], [0, 2, 4, 5, 7, 8, 9, 10]
        self.assertEqual(d.proposals(g, mu, u), v)
        self.assertEqual(d.realized(g, u, u, mu), ([], []))
        self.assertTrue(d.passes(d.bound(g, u, u, point(mu)), 0.))
        self.assertEqual(category(g, u, u, mu, v)[0], 'stable_nonoptimal')

    def test_infeasible(self):
        for order in ([0, 1], [0, 0], [-1], [3]):
            self.assertFalse(d.passes(d.bound(G, [], order, point([.1, .2])), 1.))
            self.assertEqual(d.realized(G, [], order, [.1, .2]), (None, None))

    def test_missing_prefix_and_prior(self):
        box = [(-1., 1.), (.1, .6)]
        order, source, prior = d.select('empirical', None, G, [0], box, [None, .2], [0, 1])
        self.assertEqual((order, source, prior), ([1], 'empirical', [0]))
        with self.assertRaises(AssertionError):
            d.score_vector('empirical', box, [None, .2], [1, 1])
        with self.assertRaises(AssertionError):
            d.score_vector('empirical', box, [None, None], [0, 0])

    def test_preserve_wrong_publication(self):
        mu = [.05, .2]
        for bad in ([0], []):
            self.assertNotEqual(bad, d.proposals(G, mu, []))
            for rule in d.RULES:
                result = d.select(rule, bad, G, [], point(mu), mu, [4, 4])
                self.assertEqual(result, (bad, 'published', []))
        self.assertEqual(d.select('exact', None, G, [], point(mu), mu, [4, 4]),
                         (None, 'abstention', []))

    def test_point_estimates_may_disagree(self):
        box = [(.1, .5), (.1, .4)]
        raw = [.2, .3]
        orders = [d.select(kind, None, G, [], box, raw, [6, 5])[0]
                  for kind in ('midpoint', 'empirical')]
        self.assertEqual(orders, [[0], [1]])

    def test_corners_covered(self):
        g = dict(buyers=2, providers=4, quota=1,
                 edges=[[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]])
        box = [(.001, .01), (.002, .003), (-.1, .004), (.003, .003)]
        for ref in ([], [1, 2], [0, 3]):
            for order in ([], [0], [1], [2], [3], [0, 3], [1, 2]):
                test = d.bound(g, ref, order, box)
                flags = [d.passes(test, eps) for eps in d.EPS]
                self.assertEqual(flags, sorted(flags))
                for mu in itertools.product(*box):
                    inv, pairs = d.realized(g, ref, order, mu)
                    self.assertEqual((inv, [p['edge'] for p in pairs]), evaluate(g, ref, order, mu))
                    if not inv:
                        self.assertLessEqual(max((p['delta'] for p in pairs), default=0.), test['bound'])
                    else:
                        self.assertTrue(test['sign_unresolved'])
                        self.assertTrue(all(p['delta'] is None for p in pairs))


if __name__ == '__main__':
    unittest.main()
