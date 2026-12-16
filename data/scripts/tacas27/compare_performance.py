#!/usr/bin/env python3
"""Compare the performance tables of two output directories of runme.sh row by row (e.g. two data/output/<mode>/,
or two CSCS outputs, such as runs with different epsilons): fig-5/fig-9 *_performance-plots_*.csv (after
collect-stats and plot-performance).

Usage: compare_performance.py NEW_DIR OLD_DIR

Rows are matched by the key columns: those that are not measures (Experiment, Width, Model Size, Method,
Experiment Name). Tables present in one directory only, or with different headers, are reported and skipped. For each table it prints:
- the rows that exist only in one of the runs (counted by model size);
- per column, the number of differing rows and the largest differences; for Time and PAR-2 also the totals over
  the rows set in both runs;
- per method, the relative change of the total #Terms, the numbers of rows up and down, and the rows whose
  %Fixed differs.
"""
import collections
import csv
import glob
import os
import sys

COLS = ['%Features', '%Fixed', '%Dimension', '#Terms', 'Size [MB]', '#Checks', '%Completed', 'Time [s]', 'PAR-2']
TOTALS = ('Time [s]', 'PAR-2')


def load(f):
    """The header and the rows by their key columns."""
    reader = csv.DictReader(open(f))
    header = reader.fieldnames or []
    keys = [c for c in header if c not in COLS]
    return header, {tuple(r[c] for c in keys): r for r in reader}


def num(r, c):
    try:
        return float(r[c])
    except (ValueError, KeyError):
        return None


def compare_columns(a, b, common, header):
    for c in [c for c in COLS if c in header]:
        diffs = []
        for k in common:
            x, y = num(a[k], c), num(b[k], c)
            if x is None or y is None:
                if a[k].get(c) != b[k].get(c):
                    diffs.append((k, a[k].get(c), b[k].get(c), 0))
            elif x != y:
                diffs.append((k, x, y, x - y))
        if not diffs:
            continue
        if c in TOTALS:
            both = [k for k in common if num(a[k], c) is not None and num(b[k], c) is not None]
            sa, sb = sum(num(a[k], c) for k in both), sum(num(b[k], c) for k in both)
            rel = f'{(sa / sb - 1) * 100:+.1f}%' if sb else '-'
            print(f'  {c}: {len(diffs)} differ; set in both {len(both)}; total new {sa:.0f} old {sb:.0f} ({rel})')
            n = 5
        else:
            print(f'  {c}: {len(diffs)} differ')
            n = 6
        for d in sorted(diffs, key=lambda d: (-abs(d[3]), d[0]))[:n]:
            print(f'     {d[0]}: new {d[1]} old {d[2]}')


def compare_methods(a, b, common):
    agg = collections.defaultdict(lambda: [0.0, 0.0, 0, 0, 0, 0])
    for k in common:
        g = agg[a[k].get('Method', '?')]
        if a[k].get('%Fixed') != b[k].get('%Fixed'):
            g[5] += 1
        x, y = num(a[k], '#Terms'), num(b[k], '#Terms')
        if x is None or y is None:
            continue
        g[0] += x; g[1] += y; g[2] += x > y; g[3] += x < y; g[4] += 1
    for m, g in sorted(agg.items()):
        rel = f'{(g[0] / g[1] - 1) * 100:+.1f}%' if g[1] else '-'
        print(f'  method {m}: #Terms {rel} (up {g[2]}, down {g[3]} of {g[4]}); %Fixed differs in {g[5]}')


def main(new, old):
    names = lambda d: {os.path.basename(f) for f in glob.glob(f'{d}/*performance-plots_*.csv')}
    new_names, old_names = names(new), names(old)
    for name in sorted(new_names ^ old_names):
        print('only in', new if name in new_names else old, name)
    for name in sorted(new_names & old_names):
        (ha, a), (hb, b) = load(f'{new}/{name}'), load(f'{old}/{name}')
        if ha != hb:
            print(f'== {name}: different headers, skipped')
            continue
        common = sorted(a.keys() & b.keys())
        print(f'== {name}: rows {len(a)} vs {len(b)}, common {len(common)}')
        # Counted by the model size
        size = lambda k: (k[0].split() + ['?', '?'])[1]
        only = collections.Counter(('new' if k in a else 'old', size(k)) for k in a.keys() ^ b.keys())
        if only:
            print('   only in:', dict(sorted(only.items())))
        compare_columns(a, b, common, ha)
        compare_methods(a, b, common)


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
