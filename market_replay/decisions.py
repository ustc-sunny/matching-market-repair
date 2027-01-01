"""Evaluate alternative orders on a completed local replay, without issuing any trials."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from market import BONUS, da as proposals
from witness import verify_candidate

RULES = ('exact', 'midpoint', 'empirical')
EPS = (0., .002, .005, .01)

def ids(edges):
    return '|'.join(map(str, edges))


def bundles(g, order):
    buy = [[] for _ in range(g['buyers'])]
    sell = [[] for _ in range(g['providers'])]
    if len(set(order)) != len(order):
        return None
    for e in order:
        if e < 0 or e >= len(g['edges']):
            return None
        i, j, _ = g['edges'][e]
        buy[i].append(e)
        sell[j].append(e)
        if max(len(buy[i]), len(sell[j])) > g['quota']:
            return None
    return buy, sell


def bound(g, ref, order, box):
    """Scan the visible box only. Numeric equality cannot rule out an ID block."""
    grouped = bundles(g, order)
    if grouped is None:
        return dict(feasible=0, sign_unresolved=0, sign_ids='', bound=None, upper_edge=None)
    buyers, sellers = grouped
    q, edges = g['quota'], g['edges']
    ref, assigned = set(ref), set(order)
    assert len(edges) == len(box)
    assert all(-1 <= lo <= hi <= 1 for lo, hi in box)
    uncertain = [e for e in order if box[e][0] <= 0]
    t = [0. if len(row) < q else min(box[e][0] + BONUS * (e in ref) for e in row)
         for row in buyers]
    last = [None if len(row) < q else max(edges[e][2] for e in row) for row in sellers]
    limit, argmax = 0., None
    for e, (i, j, rank) in enumerate(edges):
        hi = box[e][1]
        if e in assigned or hi <= 0 or (last[j] is not None and rank >= last[j]):
            continue
        diff = hi + BONUS * (e in ref) - t[i]
        if diff > limit:
            limit, argmax = diff, e
    return dict(feasible=1, sign_unresolved=int(bool(uncertain)), sign_ids=ids(uncertain),
                bound=limit, upper_edge=argmax)


def passes(test, eps):
    return bool(test['feasible'] and not test['sign_unresolved'] and test['bound'] <= eps)


def realized(g, ref, order, mu):
    """Enumerate raw defects, even for orders with both defect types.

    A numeric gain needs a feasible order with every signed offer acceptable.
    """
    grouped = bundles(g, order)
    if grouped is None:
        return None, None
    buyers, sellers = grouped
    q, edges = g['quota'], g['edges']
    ref, assigned = set(ref), set(order)
    score = [u + BONUS * (e in ref) for e, u in enumerate(mu)]
    invalid = [e for e in order if mu[e] <= 0]
    low = [None if len(row) < q else min(row, key=lambda e: (score[e], -e))
           for row in buyers]
    last = [None if len(row) < q else max(row, key=lambda e: edges[e][2]) for row in sellers]
    pairs = []
    for e, (i, j, rank) in enumerate(edges):
        if e in assigned or mu[e] <= 0:
            continue
        s, h = last[j], low[i]
        if s is not None and rank >= edges[s][2]:
            continue
        threshold = 0. if h is None else score[h]
        if h is not None and (score[e], -e) <= (threshold, -h):
            continue
        pairs.append(dict(edge=e, buyer=i, provider=j, R_membership=int(e in ref),
                          buyer_full=int(h is not None), provider_full=int(s is not None),
                          displaced_edge=h, provider_displaced_edge=s, raw_gain=mu[e],
                          adjusted_gain=score[e], current_threshold=threshold,
                          delta=None if invalid else score[e]-threshold,
                          tie_by_id=int(h is not None and score[e] == threshold)))
    return invalid, pairs


def score_vector(kind, box, empirical, count):
    """The prior is [-1,1] only where the recorded prefix is empty."""
    assert len(box) == len(empirical) == len(count)
    if kind == 'midpoint':
        return [(lo+hi)/2 for lo, hi in box], []
    assert kind == 'empirical'
    raw, prior = [], []
    for e, (v, n, pair) in enumerate(zip(empirical, count, box)):
        assert isinstance(n, int) and n >= 0
        if n:
            assert v is not None and -1 <= v <= 1, 'Missing empirical mean on a nonempty prefix'
            raw.append(v)
        else:
            assert v is None and tuple(pair) == (-1, 1)
            prior.append(e)
            raw.append(0.)
    return raw, prior


def select(rule, publication, g, ref, box, empirical, count):
    if publication is not None:
        return publication, 'published', []
    if rule == 'exact':
        return None, 'abstention', []
    gains, prior = score_vector(rule, box, empirical, count)
    return proposals(g, gains, ref), rule, prior



def read_json(path):
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as f:
            return json.load(f)
    return json.loads(path.read_text())


def assess(folder):
    """Read only a drained run produced by run.py."""
    ledger = read_json(folder / 'ledger.json.gz')
    graph = read_json(folder / 'graph.json.gz')
    result = read_json(folder / 'result.json')
    engine = read_json(folder / 'engine.log')
    targets = read_json(folder.parent / 'targets.json.gz')
    key = result['branch']
    assert key in ('renewal', 'repair')
    final = ledger['final']
    assert len(graph['edges']) == len(final)
    assert result['issued'] == sum(r[10] for r in final) == engine['new_trials']
    assert result['last_return'] == engine['last_round']
    ref = graph['reference']
    assert ref == targets['reference']
    g = dict(graph, edges=[edge[:3] for edge in graph['edges']])
    box = [(r[5], r[6]) for r in final]
    count = [int(r[0]) for r in final]
    if any(r[11] for r in final):
        raise ValueError('Use a finite history for empirical fallback comparisons.')
    means = [r[1] if r[0] else None for r in final]
    pub = engine['answer'] if engine['t_publish_raw'] >= 0 else None
    assert (pub is not None) == (result['status'] == 'done')
    candidates = {rule: select(rule, pub, g, ref, box, means, count)
                  for rule in RULES}
    truth = targets['new_means' if key == 'repair' else 'old_means']
    target = proposals(g, truth, ref)
    assert target == ledger['target'] == targets[key]
    covered = all(lo <= y <= hi for (lo, hi), y in zip(box, truth, strict=True))
    for rule, (order, source, prior) in candidates.items():
        row = dict(replica=result['replica'], seed=result['seed'], branch=key, method=result['method'],
                   issued=result['issued'], final_round=result['last_return'], published=int(pub is not None),
                   rule=rule, source=source, prior_edges=ids(prior), outcome='abstain', category='',
                   order='', invalid='', blockers='', max_gain='', upper_bound='', box_covered=int(covered),
                   exact_check='')
        row.update({f'pass_{eps:g}': '' for eps in EPS})
        if order is not None:
            invalid, pairs = realized(g, ref, order, truth)
            test = bound(g, ref, order, box)
            assert test['feasible']
            actual = max((p['delta'] for p in pairs), default=0.) if not invalid else None
            if covered and actual is not None:
                assert actual <= test['bound'] + 1e-14
            row.update(outcome='correct' if order == target else 'wrong', order=ids(order),
                       category='invalid' if invalid else 'blocked' if pairs else
                       'exact' if order == target else 'stable_nonoptimal',
                       invalid=ids(invalid), blockers=ids(p['edge'] for p in pairs), max_gain=actual,
                       upper_bound=None if test['sign_unresolved'] else test['bound'],
                       exact_check=verify_candidate(g, box, order))
            row.update({f'pass_{eps:g}': int(passes(test, eps)) for eps in EPS})
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Output of market_replay/run.py')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Keep Python assertions enabled')
    summary = args.directory / 'summary.csv'
    if not summary.is_file():
        parser.error('Provide a finished replay with summary.csv')
    with summary.open(newline='') as f:
        runs = list(csv.DictReader(f))
    rows, seen = [], set()
    for run in runs:
        key = f"r{int(run['replica']):02}/{run['branch']}_{run['method']}"
        if key in seen:
            raise ValueError('Repeated run: ' + key)
        seen.add(key)
        rows.extend(assess(args.directory / key))
    if not rows:
        parser.error('No completed replay paths found')
    with (args.directory / 'decisions.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f'Checked {len(runs)} paths. Wrote {len(rows)} decisions to {args.directory}/decisions.csv')


if __name__ == '__main__':
    main()
