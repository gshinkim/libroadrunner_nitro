"""Profiles of Boehm_JProteomeRes2014 for the 7 parameters of Boehm et al. 2014, SI Figure S5C.
usage: python boehm_prof.py <petab problem.yaml> <minimal-model problem.yaml> <out.json>"""
import json, sys
import numpy as np
from roadrunner_nitro import fit

IDS = ['Epo_degradation_BaF3', 'k_exp_homo', 'k_imp_hetero', 'k_phos', 'sd_pSTAT5A_rel', 'sd_pSTAT5B_rel', 'sd_rSTAT5A_rel']
out = {}
for tag, y in [('petab', sys.argv[1]), ('minimal', sys.argv[2])]:
    p = fit.Problem.from_petab(y)
    f = p.fit(n_starts=50, seed=0, threads=10)
    th = f.x[0]
    print(tag, 'best', f.best_value, 'nominal', p.objective(p.nominal), 'n_at_best', f.n_at_best(), flush=True)
    r = p.profile(th, level=0.95, params=IDS, threads=10)
    print(tag, 'threshold', r.threshold, 'f_opt', r.f_opt, 'better', None if r.better is None else r.better[0], flush=True)
    res = {'f_opt': r.f_opt, 'threshold': r.threshold, 'x_opt': dict(zip(p.free_ids, map(float, r.x_opt))), 'profiles': {}}
    for i in IDS:
        q = r.profiles[i]
        print(f'  {i:22s} opt {res["x_opt"][i]:8.4f}  CI [{q["lower"]}, {q["upper"]}]', flush=True)
        res['profiles'][i] = q
    out[tag] = res
json.dump(out, open(sys.argv[3], 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o), indent=1)
