"""The local optimizers side by side on four PEtab Benchmark Collection problems: 10 multistart starts each, the
same seed, every method at its default settings (and Nelder-Mead also at 20000 evaluations per start). Prints the
best objective, how many starts reached the best of the default method (within 1e-3), how many converged, the
evaluations and the time.

usage: python benchmarks/local_methods_compare.py <collection>/problems     (set RAYON_NUM_THREADS to fix the threads)
"""
import os
import sys
import time

from roadrunner_nitro import fit

PROBLEMS = ['Rahman_MBS2016', 'Crauste_CellSystems2017', 'Bruno_JExpBot2016', 'Boehm_JProteomeRes2014']


def main(root):
    for name in PROBLEMS:
        p = fit.Problem.from_petab(os.path.join(root, name, 'v1', 'problem.yaml'))
        ref = p.fit(n_starts=10, seed=0)
        print(f'{name} ({len(p.free_ids)} parameters, least squares {p.least_squares}): default best {ref.best_value:.6f}')
        runs = [('trf', 0), ('lm', 0)] if p.least_squares else [('lbfgsb', 0)]
        runs += [('nelder-mead', 0), ('nelder-mead', 20000)]
        for m, budget in runs:
            t = time.perf_counter()
            r = p.fit(n_starts=10, seed=0, method=m, max_nfev=budget)
            at = sum(1 for v in r.value if v <= ref.best_value + 1e-3)
            print(f'   {m:12s} max_nfev {budget or "default":>7}: best {r.best_value:14.6f}  at the default best {at:2d}/10  '
                  f'converged {sum(r.converged):2d}/10  evaluations {int(sum(r.nfev)):7d}  {time.perf_counter() - t:5.1f} s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
