"""Record numbers from the installed roadrunner_nitro, to compare two builds (develop vs the merge with Gio's main).

    python capture.py out.json
Every value is stored as float.hex (exact) or a string; compare.py diffs two captures.
"""
import glob
import json
import os
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
import roadrunner_nitro as rn
from roadrunner_nitro import bifurcation, fit

REPO = 'D:/Documents/Rust/libroadrunner_nitro'
BMP = 'C:/Users/hsauro/AppData/Local/Temp/claude/3a46bacf0f28c36a/52f6bd5c-b283-42ab-b2f2-0e14eee10fee/scratchpad/bmp/problems'
sys.path.insert(0, os.path.join(REPO, 'tests'))
import sts_cases  # noqa: E402

out, times = {}, {}



def h(x):
    return [float(v).hex() for v in np.asarray(x, dtype=float).ravel()]


def rec(key, f):
    t = time.perf_counter()
    try:
        out[key] = f()
    except Exception as e:  # noqa: BLE001
        out[key] = 'error: %s: %s' % (type(e).__name__, str(e)[:200])
    times[key.split('/')[0]] = times.get(key.split('/')[0], 0) + time.perf_counter() - t


if len(sys.argv) > 2 and sys.argv[1] == '--ss-worker':
    # steady state of each model: concentrations (hex) and the rates-of-change norm, or the error
    for p in sys.argv[2:]:
        try:
            r = rn.RoadRunner(p)
            tol = r.steadyState()
            o = {'x': h(r.model.getFloatingSpeciesConcentrations()), 'norm': float(tol).hex()}
        except Exception as e:  # noqa: BLE001
            o = 'error: %s: %s' % (type(e).__name__, str(e)[:160])
        print(json.dumps({'model': os.path.basename(p), 'out': o}), flush=True)
    sys.exit(0)

# 1. the 20 regression models: time course, Jacobian at the initial state, steady state + control coefficients
for p in sorted(glob.glob(os.path.join(REPO, 'tests/models/biomodels_regression/*.xml'))):
    m = os.path.basename(p)[:-4]
    def tc(p=p):
        r = rn.RoadRunner(p)
        r.integrator.relative_tolerance, r.integrator.absolute_tolerance = 1e-8, 1e-12
        return h(r.simulate(0, 100, 101))
    def jac(p=p):
        return h(rn.RoadRunner(p).getFullJacobian())
    def ss(p=p):
        r = rn.RoadRunner(p)
        r.steadyState()
        return {'x': h(r.model.getFloatingSpeciesConcentrations()), 'cc': h(r.getScaledConcentrationControlCoefficientMatrix()),
                'fcc': h(r.getScaledFluxControlCoefficientMatrix())}
    rec('regression_tc/' + m, tc)
    rec('regression_jac/' + m, jac)
    rec('regression_ss/' + m, ss)

# 2. every sixth SBML Test Suite case: the simulated time course
for cid in sts_cases.case_ids():
    d = os.path.join(sts_cases.SEMANTIC, cid)
    def case(cid=cid, d=d):
        types = sts_cases.tags(os.path.join(d, cid + '-model.m')).get('testType', [])
        if 'TimeCourse' not in types:
            return 'skip'
        lv = next((l for l in sts_cases.LEVELS if os.path.exists(os.path.join(d, '%s-sbml-%s.xml' % (cid, l)))), None)
        if lv is None:
            return 'skip'
        st = sts_cases.settings(os.path.join(d, cid + '-settings.txt'))
        r = rn.RoadRunner(os.path.join(d, '%s-sbml-%s.xml' % (cid, lv)))
        r.integrator.relative_tolerance, r.integrator.absolute_tolerance = sts_cases.RTOL, sts_cases.ATOL
        sel = ['[%s]' % v if v in st['concentration'] else v for v in st['variables']]
        return h(r.simulate(st['start'], st['start'] + st['duration'], st['steps'] + 1, sel))
    rec('sts/' + cid, case)

# 3. bifurcation: the recipe and gate models
BIF = {
    'switch': ("J0: -> x; k0 + k1*x^4/(K^4 + x^4)\n J1: x -> ; k2*x\n k0 = 0.1; k1 = 2; K = 1; k2 = 1; x = 0.1", 'k2', (0.2, 3), {}),
    'brusselator': ("J0: -> X; A\n J1: X -> Y; B*X\n J2: 2X + Y -> 3X; X^2*Y\n J3: X -> ; X\n A = 1; B = 1.2; X = 1; Y = 1.2", 'B', (1, 4), {}),
    'pp2': ("J0: -> fish; p2*fish*(1 - fish) - fish*sharks - p1*(1 - exp(-p3*fish))\n J1: -> sharks; -sharks + p4*fish*sharks\n"
            " p1 = 0; p2 = 3; p3 = 5; p4 = 3; fish = 0; sharks = 0", 'p1', (0, 1), dict(switch=True, step=0.01, max_step=0.02, max_points=600)),
    'cycle': ("J0: S1 -> S2; k1*S1\n J1: S2 -> S1; k2*S2\n k1 = 1; k2 = 3; S1 = 3; S2 = 1", '_CSUM0', (1, 10), {}),
}
for k, (ant, par, rng, kw) in BIF.items():
    def bif(ant=ant, par=par, rng=rng, kw=kw):
        d = bifurcation.diagram(ant, par, rng, **kw)
        return {'bif': [(b.kind, float(b.value).hex(), sorted((c, float(v).hex()) for c, v in b.coefficients.items())) for b in d.bifurcations],
                'branches': [h(b.states) + h(b.values) for b in d.branches]}
    rec('bifurcation/' + k, bif)

# 4. fitting: the recipes' setup and a fit_model with a fixed seed; objective and gradient of a Problem
MODEL = "J1: $X0 -> S1; k1*X0\n J2: S1 -> S2; k2*S1\n J3: S2 -> ; k3*S2\n X0 = 10; S1 = 0; S2 = 0\n k1 = 0.5; k2 = 0.5; k3 = 0.5"
r = rn.RoadRunner(rn.antimony_to_sbml(MODEL))
r.k1, r.k2, r.k3 = 0.8, 0.4, 0.15
sim = np.asarray(r.simulate(0, 30, 16, ['time', 'S1', 'S2']))
g = np.random.default_rng(1)
data = {'time': sim[:, 0], 'S1': sim[:, 1] + g.normal(0, 0.5, 16), 'S2': sim[:, 2] + g.normal(0, 0.5, 16)}
def fm():
    f = fit.fit_model(MODEL, data, ['k1', 'k2', 'k3'], seed=3, threads=10)
    return {k: float(v).hex() for k, v in f.values.items()}
rec('fit/fit_model', fm)

# 5. PEtab: nominal objective and gradient of a few problems
for name in sorted(n for n in os.listdir(BMP) if os.path.isdir(os.path.join(BMP, n, 'v1')) and n not in ('Chen_MSB2009', 'Froehlich_CellSystems2018')):
    def pe(name=name):
        y = glob.glob(os.path.join(BMP, name, 'v1', '*.yaml'))
        p = fit.Problem.from_petab(y[0])
        th = p.nominal
        f, gr = p.gradient(th)
        return {'f': float(f).hex(), 'g': h(gr)}
    rec('petab/' + name, pe)

# 6. stochastic: one seeded Gillespie run
def ssa():
    r = rn.RoadRunner(rn.antimony_to_sbml("J0: -> S; k0\n J1: S -> ; k1*S\n k0 = 10; k1 = 0.1; S = 0"))
    r.setIntegrator('gillespie')
    r.integrator.seed = 42
    return h(r.simulate(0, 50, 51))
rec('ssa/one', ssa)

# 7. every BioModel: time course and Jacobian, in the BioModels benchmark's worker processes (with timeouts)
sys.path.insert(0, os.path.join(REPO, 'benchmarks'))
import biomodels_compare as bc  # noqa: E402
t = time.perf_counter()
paths = sorted(glob.glob(os.path.join(REPO, 'tests/models/biomodels/*.xml')))
import concurrent.futures
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    for got in pool.map(lambda b: bc.run_batch('nitro', b, 120), [paths[k:k + 10] for k in range(0, len(paths), 10)]):
        for m, o in got.items():
            o.pop('time', None)
            out['biomodels/' + m] = o
times['biomodels'] = time.perf_counter() - t

# 8. every BioModel: the steady state from its initial values, in worker processes with a time limit per batch
import subprocess  # noqa: E402
def ss_batch(paths, budget):
    try:
        o = subprocess.run([sys.executable, os.path.abspath(__file__), '--ss-worker', *paths], capture_output=True, text=True,
                           timeout=budget).stdout
    except subprocess.TimeoutExpired as e:
        o = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or '')
    got = {}
    for line in o.splitlines():
        if line.startswith('{"model"'):
            d = json.loads(line)
            got[d['model']] = d['out']
    missing = [p for p in paths if os.path.basename(p) not in got]
    if len(paths) == 1 and missing:
        return {os.path.basename(paths[0]): 'timeout or crash'}
    for p in missing:
        got.update(ss_batch([p], 60))
    return got
t = time.perf_counter()
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    for got in pool.map(lambda b: ss_batch(b, 60 + 10 * len(b)), [paths[k:k + 10] for k in range(0, len(paths), 10)]):
        for m, o in got.items():
            out['biomodels_ss/' + m] = o
times['biomodels_ss'] = time.perf_counter() - t

with open(sys.argv[1], 'w') as f:
    json.dump({'version': rn.__version__, 'out': out, 'times': times}, f)
print({k: round(v, 1) for k, v in times.items()}, 'total %.1f s' % sum(times.values()))
