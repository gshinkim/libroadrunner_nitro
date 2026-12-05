"""Solver census over the BioModels: time and accuracy of default time courses against COPASI references
(benchmarks/copasi_references.py), one engine per run.

    python benchmarks/solver_census.py run REFS.json OUT.json [nitro|libroadrunner]
    python benchmarks/solver_census.py summary OUT1.json OUT2.json ...

run: for each model with a reference, simulate(0, 100, 101) of the species COPASI integrates, with the engine's
default integrator settings (roadrunner_nitro: BDF at rtol 1e-6, atol 1e-12; libroadrunner: CVODE likewise); the
time is the best of 3 (loading not timed). Error per model: the largest |x - ref| / s over times and species,
with s per species the larger of its own largest |ref| and 1e-6 of the model's largest |ref| (a species that stays
at ~0 is not scaled by its own rounding noise). Each model runs in a worker with a 120 s limit; a Rust panic counts
as a failure ('PANIC ...'); OUT.json is saved after every model and a rerun resumes. Which solver the build uses is
the build's business: set RAYON_NUM_THREADS as for any timing, and, for the diffsol comparison, use a build with
benchmarks/experiments' diffsol switch and RRN_DIFFSOL=bdf|tr_bdf2|esdirk34.

summary: per file, models run (panics, timeouts), total time and the error distribution on the models all files
ran, then the models off by more than 1e-2 in one file but within 1e-3 in another.
OUT.json: {model: [time s | null, error | null, message | null]}.
"""
import json
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BIO = os.path.join(HERE, '..', 'tests', 'models', 'biomodels')


def worker(q_in, q_out, refs, engine):
    import warnings
    warnings.filterwarnings('ignore')
    import numpy as np
    rr = __import__('roadrunner_nitro' if engine == 'nitro' else 'roadrunner')
    while True:
        m = q_in.get()
        if m is None:
            return
        ref = refs[m]
        try:
            r = rr.RoadRunner(os.path.join(BIO, m + '.xml'))
            fl = set(r.model.getFloatingSpeciesIds())
            cols = [c for c in ref['cols'][1:] if c[1:-1] in fl]
            best = float('inf')
            for _ in range(3):
                r.resetAll()
                t0 = time.perf_counter()
                y = np.asarray(r.simulate(0, 100, 101, ['time'] + cols), float)
                best = min(best, time.perf_counter() - t0)
            R = np.asarray(ref['data'], float)[:, [ref['cols'].index(c) for c in cols]]
            err = 0.0
            if cols:
                s = np.maximum(np.abs(R).max(axis=0), 1e-6 * np.abs(R).max())
                s[s == 0] = 1.0
                err = float(np.max(np.abs(y[:, 1:] - R) / s)) if np.isfinite(y).all() else float('inf')
            q_out.put((m, best, err, None))
        except BaseException as e:  # a Rust panic arrives as pyo3's PanicException, a BaseException
            q_out.put((m, None, None, ('PANIC ' if 'Panic' in type(e).__name__ else '') + str(e)[:100]))


def run(refs_path, out, engine):
    refs = {k: v for k, v in json.load(open(refs_path)).items() if isinstance(v, dict)}
    res = json.load(open(out)) if os.path.exists(out) else {}
    q_in, q_out = mp.Queue(), mp.Queue()
    p = mp.Process(target=worker, args=(q_in, q_out, refs, engine)); p.start()
    for m in sorted(refs):
        if m in res:
            continue
        q_in.put(m)
        try:
            _, t, err, msg = q_out.get(timeout=120)
        except Exception:
            p.terminate(); p.join()
            q_in, q_out = mp.Queue(), mp.Queue()
            p = mp.Process(target=worker, args=(q_in, q_out, refs, engine)); p.start()
            t, err, msg = None, None, 'timeout'
        res[m] = [t, err, msg]
        json.dump(res, open(out + '.tmp', 'w'))
        os.replace(out + '.tmp', out)
    q_in.put(None); p.join(5)
    ok = [v for v in res.values() if v[0] is not None]
    print('%d models; %d ran; total %.2f s' % (len(res), len(ok), sum(v[0] for v in ok)))


def summary(paths):
    import numpy as np
    runs = {os.path.basename(p)[:-5]: json.load(open(p)) for p in paths}
    models = sorted(set.intersection(*(set(r) for r in runs.values())))
    common = [m for m in models if all(r[m][0] is not None for r in runs.values())]
    print('models: %d with references in every file, %d run by all' % (len(models), len(common)))
    print('%-28s %5s %6s %6s %9s %9s %9s %7s %7s %7s' % ('run', 'ran', 'panic', 'tmout', 'time s', 'median', '90%', '>1e-3', '>1e-2', '>0.1'))
    for k, r in runs.items():
        e = np.array([r[m][1] for m in common])
        t = sum(r[m][0] for m in common)
        print('%-28s %5d %6d %6d %9.2f %9.1e %9.1e %7d %7d %7d' % (
            k, sum(r[m][0] is not None for m in models), sum(1 for m in models if (r[m][2] or '').startswith('PANIC')),
            sum(1 for m in models if r[m][2] == 'timeout'), t, np.median(e), np.quantile(e, 0.9),
            (e > 1e-3).sum(), (e > 1e-2).sum(), (e > 0.1).sum()))
    for a in runs:
        for b in runs:
            if a != b:
                d = [m for m in common if runs[a][m][1] > 1e-2 and runs[b][m][1] < 1e-3]
                if d:
                    print('%s > 1e-2 where %s < 1e-3: %s' % (a, b, ', '.join('%s (%.1e / %.1e)' % (m, runs[a][m][1], runs[b][m][1]) for m in d)))


if __name__ == '__main__':
    if sys.argv[1] == 'run':
        run(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else 'nitro')
    else:
        summary(sys.argv[2:])
