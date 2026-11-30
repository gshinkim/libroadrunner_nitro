"""A long local fit of one PEtab problem in chunks, each starting where the last stopped, with the point saved
after every chunk: a run stopped or failing partway keeps its progress, and a finished run can be continued.

Each chunk is one local fit (the problem's own method: trust-region least squares or L-BFGS-B) capped at
--max-nfev evaluations. It ends early when a chunk converges (stops for a reason other than the cap). Progress
(evaluations, best objective) is printed every 30 s; after each chunk the output JSON is rewritten with the
point (ids, x on the parameter scales), its objective, and one record per chunk.

usage: python benchmarks/continue_fit.py <problem.yaml> --out run.json [--max-nfev 200] [--chunks 5]
                                         [--x0-file earlier.json]   (default start: the nominal parameters)
--x0-file takes this script's own output (or any JSON with "ids" and "x"); parameters are matched by id.
"""
import argparse
import json
import sys
import time

import numpy as np

from roadrunner_nitro import fit

PROGRESS_EVERY = 30.0


def start_point(p, path):
    """The nominal parameters, or the point saved in `path` (matched by id; ids it lacks keep their nominal)."""
    x = np.array(p.nominal, dtype=float)
    if not path:
        return x, 'nominal'
    d = json.load(open(path))
    saved = dict(zip(d['ids'], d['x']))
    missing = [i for i in p.free_ids if i not in saved]
    if len(missing) == len(p.free_ids):
        sys.exit(f'{path}: none of the problem\'s parameters is in it')
    for k, i in enumerate(p.free_ids):
        if i in saved:
            x[k] = saved[i]
    return x, f'{path} ({len(p.free_ids) - len(missing)} of {len(p.free_ids)} parameters)'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problem', help='PEtab problem.yaml')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-nfev', type=int, default=200, help='evaluations per chunk')
    ap.add_argument('--chunks', type=int, default=5)
    ap.add_argument('--x0-file')
    a = ap.parse_args()
    p = fit.Problem.from_petab(a.problem)
    x, source = start_point(p, a.x0_file)
    rec = {'problem': a.problem, 'start': source, 'max_nfev': a.max_nfev, 'ids': list(p.free_ids),
           'least_squares': p.least_squares, 'value0': p.objective(x), 'chunks': []}
    print(f'start from {source}: objective {rec["value0"]:.6f}', flush=True)
    t_all = time.perf_counter()
    for k in range(a.chunks):
        t0 = time.perf_counter()
        ev = {'n': 0, 'best': float('inf'), 'last': t0}

        def on_eval(start, nfev, value, ev=ev, k=k, t0=t0):
            ev['n'] += 1
            ev['best'] = min(ev['best'], value)
            now = time.perf_counter()
            if now - ev['last'] >= PROGRESS_EVERY:
                ev['last'] = now
                print(json.dumps({'event': 'evals', 'chunk': k, 'evals': ev['n'], 'best': ev['best'], 's': now - t0}), flush=True)
            return False

        r = p.fit(n_starts=1, x0=x, max_nfev=a.max_nfev, on_eval=on_eval)
        s = time.perf_counter() - t0
        x = np.asarray(r.best, dtype=float)
        rec['chunks'].append({'chunk': k, 'value': r.best_value, 's': s, 'nfev': int(r.nfev[0]), 'njev': int(r.njev[0]),
                              'nit': int(r.nit[0]), 'converged': bool(r.converged[0]), 'message': r.message[0]})
        rec.update({'x': x.tolist(), 'value': r.best_value, 's_total': time.perf_counter() - t_all})
        with open(a.out, 'w') as f:
            json.dump(rec, f, indent=1)
        print(f'chunk {k}: objective {r.best_value:.6f} in {s:.0f} s ({r.nfev[0]} evaluations, {r.message[0]})', flush=True)
        if r.converged[0]:
            print('converged', flush=True)
            break


if __name__ == '__main__':
    main()
