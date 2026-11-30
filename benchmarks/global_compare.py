"""Global methods on the PEtab Benchmark Collection (spec: "Optimizers", stage 2, item 7): which particle swarm
and differential evolution variants to use, chosen on the collection.

For every problem that loads (or those given with --only), and each seed:
  - multistart: n_starts Latin hypercube starts, each polished by the local method (the stage 1 method);
  - nominal (only when asked for, once): one local fit started at the nominal (published) parameters, the quick
    check whether the optimizer keeps or improves on the published optimum;
  - pso, de, shade: the global method with its default population and budget, then its n_polish best distinct
    points polished by the same local method.
Recorded per problem: one objective and one gradient at the nominal parameters, timed (objective_s, gradient_s).
Recorded per run: best objective, wall time, objective evaluations of the global stage. A run "reaches the best"
when its best objective is within --tol of the best any run found on that problem, and "reaches the nominal" when
it is within --tol of (or below) the objective at the published parameters.

Each problem runs in a child process stopped at --timeout seconds. The log shows its progress as it goes (each
finished start; a global stage every 30 s; inside the local starts, an "evals" line every 30 s with evaluations
so far, the cap per start if any, and the best objective seen), and the output file is rewritten after every problem. A problem stopped
at the limit keeps its finished runs, and the run it was in is recorded as partial (starts done, best so far).

usage: python benchmarks/global_compare.py <collection>/problems [--only NAME ...] [--seeds 3] [--starts 20]
                                           [--polish 5] [--methods multistart pso de shade] [--max-nfev 0]
                                           [--timeout 3600] [--out results.json]
A timing run (cost of a step before planning a long run): --methods nominal --max-nfev 10.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from roadrunner_nitro import fit

METHODS = ['multistart', 'pso', 'de', 'shade']
CHOICES = METHODS + ['nominal']


PROGRESS_EVERY = 30.0  # seconds between progress lines of one run (a finished start is always reported)


def emit(kind, **d):
    """One event of the child process, a JSON line on stdout: 'info' (the problem), 'progress', 'run' (one
    finished method and seed) or 'done'. The parent keeps them, so a run stopped at the time limit still leaves
    its finished runs and the progress of the unfinished one."""
    print(json.dumps({'event': kind, **d}), flush=True)


def run_problem(name, root, seeds, starts, polish, methods=METHODS, max_nfev=0):
    p = fit.Problem.from_petab(os.path.join(root, name, 'v1', 'problem.yaml'))
    info = {'problem': name, 'n_free': len(p.free_ids), 'least_squares': p.least_squares, 'ids': list(p.free_ids)}
    try:
        # one objective and one gradient at the nominal parameters, timed: the measured cost of a step
        t = time.perf_counter()
        info['nominal'] = p.objective(p.nominal)
        info['objective_s'] = time.perf_counter() - t
        t = time.perf_counter()
        p.gradient(p.nominal)
        info['gradient_s'] = time.perf_counter() - t
    except Exception as e:  # noqa: BLE001
        info['nominal'] = None
        info['nominal_error'] = str(e)
    emit('info', **info)
    print(f"  {name}: objective {info.get('objective_s', float('nan')):.3f} s, gradient "
          f"{info.get('gradient_s', float('nan')):.3f} s at the nominal parameters", file=sys.stderr, flush=True)
    for m in methods:
        for s in range(1 if m == 'nominal' else seeds):
            t = time.perf_counter()
            last = [0.0, -1]  # time of the last progress line, finished count then

            def progress(done, total, best, m=m, s=s, t=t, last=last):
                # multistart: done = finished starts; a global stage: done = evaluations of its budget
                now = time.perf_counter()
                if done != last[1] and (now - last[0] >= PROGRESS_EVERY or m == 'multistart' or done == total):
                    last[0], last[1] = now, done
                    emit('progress', method=m, seed=s, done=done, total=total, best=best, s=now - t)
                return False

            ev = {'n': 0, 'best': float('inf'), 'last': 0.0}  # evaluations of the local starts, all starts together

            def on_eval(start, nfev, value, m=m, s=s, t=t, ev=ev):
                # inside the local starts: evaluations so far and the best objective seen, every PROGRESS_EVERY s
                ev['n'] += 1
                ev['best'] = min(ev['best'], value)
                now = time.perf_counter()
                if now - ev['last'] >= PROGRESS_EVERY:
                    ev['last'] = now
                    emit('evals', method=m, seed=s, evals=ev['n'], cap_per_start=max_nfev or None,
                         best=ev['best'] if ev['best'] < float('inf') else None, s=now - t)
                return False

            emit('progress', method=m, seed=s, done=0, total=starts if m == 'multistart' else None, best=None, s=0.0)
            try:
                if m == 'nominal':
                    r = p.fit(n_starts=1, seed=s, x0=p.nominal, max_nfev=max_nfev, callback=progress, on_eval=on_eval)
                elif m == 'multistart':
                    r = p.fit(n_starts=starts, seed=s, max_nfev=max_nfev, callback=progress, on_eval=on_eval)
                else:
                    r = p.fit(n_starts=polish, seed=s, global_method=m, max_nfev=max_nfev, callback=progress,
                              on_eval=on_eval)
                g = r.global_stage or {}
                emit('run', method=m, seed=s, best=r.best_value, s=time.perf_counter() - t,
                     global_best=g.get('best'), global_nfev=g.get('nfev'), global_generations=g.get('generations'),
                     global_message=g.get('message'), local_nfev=int(sum(r.nfev)), local_njev=int(sum(r.njev)),
                     x=[float(v) for v in r.best])  # the best point, on the parameter scales (order: info's ids)
            except Exception as e:  # noqa: BLE001
                emit('run', method=m, seed=s, error=str(e), s=time.perf_counter() - t)
    emit('done')


def run_child(cmd, timeout, name):
    """Run one problem in a child process, echoing its progress and run lines to the log as they come (with the
    problem's name), and stop it at `timeout` seconds. Returns (its output lines, whether it was stopped)."""
    import threading
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []

    def read():
        for line in proc.stdout:
            line = line.rstrip('\n')
            lines.append(line)
            if line.startswith(('{"event": "progress"', '{"event": "run"', '{"event": "evals"')):
                print(f'  {name}: {line}', flush=True)
            elif line and not line.startswith('{'):
                print(f'  {name} (stderr): {line}', flush=True)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        proc.wait(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        timed_out = True
    reader.join(10)
    return lines, timed_out


def collect(name, lines, timed_out, timeout):
    """The result of one problem from its child's event lines: the finished runs, and when the child was stopped
    at the time limit, the last progress of the run it was in (marked partial, its best not counted as reached)."""
    r = {'problem': name, 'runs': []}
    last_progress, done = None, False
    for line in lines:
        try:
            ev = json.loads(line)
        except ValueError:
            continue
        kind = ev.pop('event', None)
        if kind == 'info':
            r.update(ev)
        elif kind == 'run':
            r['runs'].append(ev)
            last_progress = None
        elif kind == 'progress':
            last_progress = ev
        elif kind == 'done':
            done = True
    if timed_out:
        r['error'] = f'over the {timeout:.0f} s limit'
        if last_progress is not None:
            lp = last_progress
            r['runs'].append({'method': lp['method'], 'seed': lp['seed'], 'partial': True, 'best_so_far': lp['best'],
                              'done': lp['done'], 'total': lp['total'], 's': lp['s']})
    elif not done:
        r['error'] = 'stopped before the end (see the log)'
    return r


def summarize(r, tol):
    ok = [x['best'] for x in r['runs'] if 'best' in x and x['best'] == x['best']]
    best = min(ok) if ok else float('inf')
    nom = r.get('nominal')
    r['best_known'] = best
    for x in r['runs']:
        if 'best' in x:
            x['reaches_best'] = x['best'] <= best + tol
            x['reaches_nominal'] = nom is not None and x['best'] <= nom + tol
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('problems')
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--skip', nargs='*', default=['Chen_MSB2009'])
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--starts', type=int, default=20)
    ap.add_argument('--polish', type=int, default=5)
    ap.add_argument('--methods', nargs='*', default=METHODS, choices=CHOICES)
    ap.add_argument('--tol', type=float, default=1e-3)
    ap.add_argument('--timeout', type=float, default=3600)
    ap.add_argument('--max-nfev', type=int, default=0,
                    help='evaluations per local start (0: the library default); small values give a timing run')
    ap.add_argument('--out')
    ap.add_argument('--one', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.one:
        run_problem(a.one, a.problems, a.seeds, a.starts, a.polish, a.methods, a.max_nfev)
        return
    names = sorted(n for n in os.listdir(a.problems) if os.path.isdir(os.path.join(a.problems, n, 'v1')))
    if a.only:
        names = [n for n in names if n in a.only]
    names = [n for n in names if n not in (a.skip or [])]
    results = []
    meta = {'methods': a.methods, 'seeds': a.seeds, 'starts': a.starts, 'polish': a.polish, 'tol': a.tol,
            'timeout': a.timeout, 'max_nfev': a.max_nfev, 'threads': os.environ.get('RAYON_NUM_THREADS', 'all'), 'python': sys.version.split()[0]}

    def save():  # after every problem, so a stopped or crashed run keeps what it has
        if a.out:
            with open(a.out, 'w') as f:
                json.dump({'meta': meta, 'problems': results}, f, indent=1)

    for n in names:
        try:
            fit.Problem.from_petab(os.path.join(a.problems, n, 'v1', 'problem.yaml'))
        except Exception:  # noqa: BLE001  (refused: not part of the comparison)
            continue
        cmd = [sys.executable, os.path.abspath(__file__), a.problems, '--one', n, '--seeds', str(a.seeds),
               '--starts', str(a.starts), '--polish', str(a.polish), '--max-nfev', str(a.max_nfev),
               '--methods', *a.methods]
        lines, timed_out = run_child(cmd, a.timeout, n)
        r = summarize(collect(n, lines, timed_out, a.timeout), a.tol)
        results.append(r)
        save()
        cells = []
        for m in a.methods:
            rs = [x for x in r['runs'] if x['method'] == m]
            hit = sum(1 for x in rs if x.get('reaches_best'))
            t = sum(x['s'] for x in rs) / max(1, len(rs))
            cells.append(f'{m} {hit}/{len(rs)} {t:6.1f}s')
        print(f"{n:36s} best {r.get('best_known', float('nan')):14.6f} nominal {r.get('nominal') or float('nan'):14.6f}  " + '  '.join(cells), flush=True)
    print()
    for m in a.methods:
        rs = [x for r in results for x in r['runs'] if x['method'] == m]
        hit = sum(1 for x in rs if x.get('reaches_best'))
        nom = sum(1 for x in rs if x.get('reaches_nominal'))
        t = sum(x['s'] for x in rs)
        print(f'{m:10s} reaches best {hit}/{len(rs)}, reaches nominal {nom}/{len(rs)}, total {t:.0f} s')
    save()


if __name__ == '__main__':
    main()
