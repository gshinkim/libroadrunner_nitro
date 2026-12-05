"""Diff two captures (capture.py): per group, how many entries are bit-identical, how many differ only in
floating-point rounding (largest relative difference), and how many changed outright (an error appeared or
went away, a shape or text changed).

    python compare.py base.json merged.json
"""
import json
import sys
from collections import defaultdict

a, b = (json.load(open(p))['out'] for p in sys.argv[1:3])


def floats(x):
    """Every number in x, in order, as floats (hex strings and plain floats); None if x holds text."""
    out = []
    def walk(v):
        if isinstance(v, dict):
            for k in sorted(v):
                walk(v[k])
        elif isinstance(v, (list, tuple)):
            for w in v:
                walk(w)
        elif isinstance(v, float) or (isinstance(v, int) and not isinstance(v, bool)):
            out.append(float(v))
        elif isinstance(v, str):
            try:
                out.append(float.fromhex(v))
            except ValueError:
                out.append(v)
    walk(x)
    return out


stats = defaultdict(lambda: {'same': 0, 'rounding': 0, 'changed': [], 'worst': (0.0, '')})
for k in sorted(set(a) | set(b)):
    g = stats[k.split('/')[0]]
    if a.get(k) == b.get(k):
        g['same'] += 1
        continue
    fa, fb = floats(a.get(k)), floats(b.get(k))
    nums = len(fa) == len(fb) and all(isinstance(x, float) == isinstance(y, float) and (isinstance(x, float) or x == y) for x, y in zip(fa, fb))
    if not nums:
        g['changed'].append(k)
        continue
    rel = max((abs(x - y) / max(abs(x), abs(y), 1e-300) for x, y in zip(fa, fb) if isinstance(x, float) and x != y
               and not (x != x and y != y)), default=0.0)
    g['rounding'] += 1
    if rel > g['worst'][0]:
        g['worst'] = (rel, k)

print('%-15s %6s %9s %8s  %s' % ('group', 'same', 'rounding', 'changed', 'largest relative difference'))
for name, g in sorted(stats.items()):
    w = '%.2e (%s)' % g['worst'] if g['rounding'] else ''
    print('%-15s %6d %9d %8d  %s' % (name, g['same'], g['rounding'], len(g['changed']), w))
for name, g in sorted(stats.items()):
    for k in g['changed'][:10]:
        print('CHANGED', k, '\n   before:', str(a.get(k))[:200], '\n   after: ', str(b.get(k))[:200])
