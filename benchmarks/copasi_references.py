"""COPASI reference time courses for the BioModels (tests/models/biomodels, benchmarks/biomodels_download.py):
simulate 0..100 with 101 points at rtol 1e-10, atol 1e-14, concentrations of the species COPASI integrates, by SBML
id. Each model runs in a worker process with a time limit; the output is saved after every model and a rerun
resumes from it. Models listed in SKIP (comma-separated ids) are not attempted.

    python benchmarks/copasi_references.py OUT.json [limit seconds, default 120]
    SKIP=BIOMD0000000316 python benchmarks/copasi_references.py OUT.json

OUT.json: {model: {'cols': ['time', '[S1]', ...], 'data': [[t, ...], ...]} | 'error: ...' | 'timeout' | 'skipped'}.
About 40 minutes for the 1075 models; BIOMD0000000316 runs for hours at this tolerance (skip it).
Needs copasi-basico (PyPI `basico` is an unrelated package).
"""
import glob
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BIO = os.path.join(HERE, '..', 'tests', 'models', 'biomodels')


def worker(q_in, q_out):
    import warnings
    warnings.filterwarnings('ignore')
    import basico
    while True:
        m = q_in.get()
        if m is None:
            return
        try:
            dm = basico.load_model(os.path.join(BIO, m + '.xml'))
            df = basico.run_time_course(duration=100, intervals=100, r_tol=1e-10, a_tol=1e-14, max_steps=10 ** 7,
                                        use_sbml_id=True, model=dm)
            sp = basico.get_species(model=dm)
            kind = dict(zip(sp['sbml_id'], sp['type']))
            ids = [i for i in sp['sbml_id'] if i in df.columns and kind[i] in ('reactions', 'ode')]
            data = [[float(t)] + [float(df.loc[t, i]) for i in ids] for t in df.index]
            basico.remove_datamodel(dm)
            q_out.put((m, {'cols': ['time'] + ['[%s]' % i for i in ids], 'data': data}))
        except Exception as e:
            q_out.put((m, 'error: %s' % str(e)[:200]))


def main():
    out, limit = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 120.0
    res = json.load(open(out)) if os.path.exists(out) else {}
    for m in filter(None, os.environ.get('SKIP', '').split(',')):
        res.setdefault(m, 'skipped')
    todo = [m for m in (os.path.basename(f)[:-4] for f in sorted(glob.glob(os.path.join(BIO, '*.xml')))) if m not in res]
    q_in, q_out = mp.Queue(), mp.Queue()
    p = mp.Process(target=worker, args=(q_in, q_out)); p.start()
    for m in todo:
        q_in.put(m)
        try:
            _, r = q_out.get(timeout=limit)
        except Exception:  # over the limit: a fresh worker for the next model
            p.terminate(); p.join()
            q_in, q_out = mp.Queue(), mp.Queue()
            p = mp.Process(target=worker, args=(q_in, q_out)); p.start()
            r = 'timeout'
        res[m] = r
        print(m, 'ok' if isinstance(r, dict) else r[:60], flush=True)
        json.dump(res, open(out + '.tmp', 'w'))
        os.replace(out + '.tmp', out)
    q_in.put(None); p.join(5)


if __name__ == '__main__':
    main()
