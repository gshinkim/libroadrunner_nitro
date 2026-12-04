"""From a found steady state, simulate to t = 100: how far does the state drift? python drift.py states.json model..."""
import json, os, sys, numpy as np, warnings
warnings.filterwarnings('ignore')
import roadrunner_nitro as rn
S = json.load(open(sys.argv[1]))
for m in sys.argv[2:]:
    st = S[m]
    if isinstance(st, str): print(json.dumps({'m': m, 'r': 'no state'})); continue
    try:
        r = rn.RoadRunner(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests', 'models', 'biomodels', m))
        r.steadyState()                      # the state found (this build), left in the model
        x0 = np.array(r.model.getFloatingSpeciesConcentrations())
        r.integrator.relative_tolerance, r.integrator.absolute_tolerance = 1e-10, 1e-14
        r.simulate(0, 100, 2)
        x1 = np.array(r.model.getFloatingSpeciesConcentrations())
        sc = max(np.abs(x0).max(), 1e-300)
        print(json.dumps({'m': m, 'drift': float(np.abs(x1 - x0).max() / sc), 'xmin': float(x0.min()) if len(x0) else 0.0, 'xmax': float(sc)}))
    except Exception as e:
        print(json.dumps({'m': m, 'r': 'error ' + str(e)[:80]}))
