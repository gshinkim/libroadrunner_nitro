"""Least-squares fit time on four PEtab Benchmark Collection problems, same starts and evaluation caps every run:
the before / after measurement of residual-only trial points (commit 5063237). Prints wall time, best objective
and the total residual (nfev) and Jacobian (njev) evaluations per problem.

usage: python benchmarks/trf_speed.py <collection>/problems     (set RAYON_NUM_THREADS to fix the threads)
"""
import os
import sys
import time

from roadrunner_nitro import fit

root = sys.argv[1]
CASES = [('Alkan_SciSignal2018', 4, 60), ('SalazarCavazos_MBoC2020', 4, 0), ('Fujita_SciSignal2010', 10, 0),
         ('Crauste_CellSystems2017', 10, 0)]
for name, starts, cap in CASES:
    p = fit.Problem.from_petab(os.path.join(root, name, 'v1', 'problem.yaml'))
    t = time.perf_counter()
    r = p.fit(n_starts=starts, seed=0, max_nfev=cap)
    s = time.perf_counter() - t
    print(f'{name:26s} {s:8.2f} s  best {r.best_value:.10g}  nfev {int(sum(r.nfev))} njev {int(sum(r.njev))}', flush=True)
