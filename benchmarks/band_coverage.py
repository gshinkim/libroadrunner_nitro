"""Coverage of prediction bands (spec: stage 4, item 1 gate): how often the true curve lies inside the 95% band.

Data sets are simulated from the manual's first model (S1 made at k1*X0, removed at k2*S1; k1 = 0.5, k2 = 0.2,
X0 = 10) at the manual's ten times with normal noise of sd 0.8. Each is fitted with fit_model, and the true S1 is
checked against the band at several times. Pointwise coverage near 0.95 passes.

  - linear, sigma known: fit_model(sigma=0.8), linearized bands from the Fisher covariance;
  - linear, sigma estimated: fit_model() estimating the error from the residuals (n = 10, so some undercoverage
    is expected: the band uses z, not Student's t);
  - bootstrap, sigma known: percentile bands of a parametric bootstrap (on fewer data sets: it costs more).

usage: python benchmarks/band_coverage.py [--sets 1000] [--boot-sets 200] [--replicates 500] [--out results.json]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from roadrunner_nitro import fit

MODEL = """
    J1: $X0 -> S1; k1*X0
    J2: S1 -> ;    k2*S1
    X0 = 10; S1 = 0; k1 = 1; k2 = 1
"""
K1, K2, X0, SD = 0.5, 0.2, 10.0, 0.8
T = np.array([0, 2, 4, 6, 8, 10, 15, 20, 25, 30.0])
CHECK = np.array([1.0, 3.0, 6.0, 12.0, 20.0, 30.0])  # times where the band is checked (t = 0 has no width)


def truth(t):
    return K1 * X0 / K2 * (1 - np.exp(-K2 * t))


def inside(b, t_check):
    """Whether the true S1 lies in the band at each check time (bands on a grid holding them)."""
    idx = [int(np.argmin(np.abs(b.x - t))) for t in t_check]
    tv = truth(b.x[idx])
    return (b.lower[idx, 0] <= tv) & (tv <= b.upper[idx, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sets', type=int, default=1000)
    ap.add_argument('--boot-sets', type=int, default=200)
    ap.add_argument('--replicates', type=int, default=500)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--out')
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    points = 31  # grid 0..30 in steps of 1: holds every check time
    hits = {'linear_sigma_known': [], 'linear_sigma_estimated': [], 'bootstrap_sigma_known': []}
    t0 = time.perf_counter()
    for i in range(a.sets):
        y = truth(T) + SD * rng.standard_normal(T.size)
        data = {'time': T, 'S1': y}
        r = fit.fit_model(MODEL, data, ['k1', 'k2'], sigma=SD, n_starts=5, seed=i)
        hits['linear_sigma_known'].append(inside(r.prediction_bands(points=points), CHECK))
        re = fit.fit_model(MODEL, data, ['k1', 'k2'], n_starts=5, seed=i)
        hits['linear_sigma_estimated'].append(inside(re.prediction_bands(points=points), CHECK))
        if i < a.boot_sets:
            hits['bootstrap_sigma_known'].append(
                inside(r.prediction_bands(method='bootstrap', points=points, n_bootstrap=a.replicates, seed=i), CHECK))
        if (i + 1) % 100 == 0:
            print(f'{i + 1} data sets, {time.perf_counter() - t0:.0f} s', flush=True)
    out = {'meta': {'sets': a.sets, 'boot_sets': a.boot_sets, 'replicates': a.replicates, 'seed': a.seed,
                    'model': 'first fit of the manual', 'k1': K1, 'k2': K2, 'sd': SD, 'times': T.tolist(),
                    'check_times': CHECK.tolist(), 'threads': os.environ.get('RAYON_NUM_THREADS', 'all'),
                    'python': sys.version.split()[0], 'seconds': time.perf_counter() - t0}, 'coverage': {}}
    for k, v in hits.items():
        m = np.array(v)
        cov = m.mean(axis=0)
        se = np.sqrt(0.95 * 0.05 / len(m))
        out['coverage'][k] = {'per_time': dict(zip(map(str, CHECK.tolist()), cov.tolist())), 'mean': float(cov.mean()),
                              'n': len(m), 'binomial_se_at_95': se}
        print(f'{k:24s} n={len(m):5d}  mean {cov.mean():.3f}  per time ' + ' '.join(f'{c:.3f}' for c in cov)
              + f'  (+/- {se:.3f} at 0.95)')
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()
