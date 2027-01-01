"""Summarize paired refits without using externally supplied scores or reference answers."""

import argparse
import csv
import gzip
import json
from pathlib import Path


def report(folder):
    config = json.loads((Path(__file__).resolve().parents[1] / 'configs/retention.json').read_text())
    for seed in config['seeds']:
        for lab in config['labs']:
            with gzip.open(folder / f'{seed}_{lab}.json.gz', 'rt') as f:
                pair = json.load(f)
            assert (seed, lab) == (pair['seed'], pair['lab'])
            assert set(pair['rows']) == set(config['retention'])
            assert len({item['path']['init_sha'] for item in pair['rows'].values()}) == 1
            for arm in config['retention']:
                rec = pair['rows'][arm]
                path = rec['path']
                draws = path['draws']
                pub = path['verdict']
                issued = len(draws)
                assert issued == path['issued'] <= config['cap']
                assert pub or issued == config['cap']
                assert path['drain'] == max((d['due'] for d in draws), default=0)
                assert all(v['pre'] == v['issued'] for v in rec['end']['ledger'].values())
                assert path['ready'] == (path['drain'] if pub else None)
                revised = sum(d['v'] for d in draws)
                yield dict(seed=seed, lab=lab, retention=arm, done=int(bool(pub)),
                           hit_cap=int(issued == config['cap']), launches=issued, revised=revised,
                           unchanged=issued-revised, fit_validation_s=sum(sum(d['ns']) for d in draws)/1e9,
                           controller_s=rec['controller_ns']/1e9, wall_s=rec['wall_ns']/1e9,
                           publish=pub['pub'] if pub else None, ready=path['ready'], drain=path['drain'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error('Keep Python assertions enabled')
    rows = list(report(args.folder))
    with (args.folder / 'summary.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for arm in sorted({r['retention'] for r in rows}):
        group = [r for r in rows if r['retention'] == arm]
        print(arm, 'completed', sum(r['done'] for r in group), 'of', len(group),
              'mean launches', sum(r['launches'] for r in group)/len(group))
