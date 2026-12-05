"""Steady states of the given BioModels with one engine: python ss3.py nitro|lrr out.json model..."""
import json, os, subprocess, sys, concurrent.futures
MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests', 'models', 'biomodels')
def one(engine, path):
    import warnings; warnings.filterwarnings('ignore')
    rr = __import__('roadrunner_nitro' if engine == 'nitro' else 'roadrunner')
    try:
        r = rr.RoadRunner(path)
        r.steadyState()
        ids = list(r.model.getFloatingSpeciesIds())
        x = [float(v) for v in r.model.getFloatingSpeciesConcentrations()]
        rates = [float(v) for v in r.model.getFloatingSpeciesConcentrationRates()] if hasattr(r.model, 'getFloatingSpeciesConcentrationRates') else []
        return {'ids': ids, 'x': x, 'rates': rates}
    except Exception as e:
        return 'error: ' + str(e)[:120]
if sys.argv[1] == '--worker':
    for p in sys.argv[3:]:
        print(json.dumps({'m': os.path.basename(p), 'o': one(sys.argv[2], p)}), flush=True)
    sys.exit()
engine, out, names = sys.argv[1], sys.argv[2], sys.argv[3:]
def batch(ps, budget):
    try:
        o = subprocess.run([sys.executable, __file__, '--worker', engine, *ps], capture_output=True, text=True, timeout=budget).stdout
    except subprocess.TimeoutExpired as e:
        o = e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or '')
    got = {json.loads(l)['m']: json.loads(l)['o'] for l in o.splitlines() if l.startswith('{"m"')}
    miss = [p for p in ps if os.path.basename(p) not in got]
    if len(ps) == 1 and miss: return {os.path.basename(ps[0]): 'timeout'}
    for p in miss: got.update(batch([p], 120))
    return got
paths = [os.path.join(MODELS, n) for n in names]
res = {}
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    for g in pool.map(lambda b: batch(b, 60 + 15 * len(b)), [paths[k:k+8] for k in range(0, len(paths), 8)]):
        res.update(g)
json.dump(res, open(out, 'w'))
print(len(res), 'models')
