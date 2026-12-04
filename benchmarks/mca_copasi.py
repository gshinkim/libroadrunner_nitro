"""Metabolic control analysis: roadrunner_nitro against COPASI (and the MCA theorems on nitro's own matrices).

For each SBML model, both tools find a steady state from the initial values; where they agree on it (species to
1e-6 relative), compare
  - scaled elasticities, concentration and flux control coefficients (COPASI's MCA task: finite differences with
    its modulation factor, 1e-9 by default);
  - getCC(variable, parameter) for every floating species and reaction against every global parameter (COPASI's
    sensitivities task, steady-state subtask: one-sided finite differences with delta factor DELTA);
  - getEE(reaction, parameter) at the initial state (sensitivities task, evaluation subtask);
and on nitro's unscaled matrices the theorems C^S v = 0, C^J v = v (summation: only where N v = 0 is resolved
against the fluxes, not at zero-flux steady states), C^S E C^S = -C^S, C^J E C^S = 0 (connectivity), each relative to
the size of the terms that cancel.
COPASI's finite differences limit agreement to ~1e-6 (MCA) and ~DELTA (sensitivities); the theorems hold to
rounding. Differences are reported per model as the largest |nitro - COPASI| / max(1, |COPASI|).

    python benchmarks/mca_copasi.py OUT.json [model.xml ...]     (default: tests/models/biomodels/*.xml)

Needs copasi-basico (PyPI `basico` is an unrelated package).
"""
import glob
import json
import os
import re
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings('ignore')
import basico  # noqa: E402
import roadrunner_nitro as rn  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DELTA = 1e-7  # COPASI sensitivities: relative perturbation (one-sided difference: error ~DELTA)
SS_RES = (1e-12, 1e-9)  # COPASI steady-state resolutions tried in turn


def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return None
    return float(np.max(np.abs(a[ok] - b[ok]) / np.maximum(1.0, np.abs(b[ok]))))


def worst(d, a, b, key):
    r = rel(a, b)
    if r is not None:
        d[key] = max(d.get(key, 0.0), r)


def nitro_side(path):
    r = rn.RoadRunner(path)
    r.steadyState()
    out = {'ss': {s: r.getValue('[%s]' % s) for s in r.model.getFloatingSpeciesIds()}}
    for key, f in (('E', r.getScaledElasticityMatrix), ('CS', r.getScaledConcentrationControlCoefficientMatrix),
                   ('CJ', r.getScaledFluxControlCoefficientMatrix)):
        m = f()
        out[key] = (list(m.rownames), list(m.colnames), np.asarray(m))
    # theorems on the unscaled matrices
    CS = r.getUnscaledConcentrationControlCoefficientMatrix()
    CJ = r.getUnscaledFluxControlCoefficientMatrix()
    E = r.getUnscaledElasticityMatrix()
    sp, rx = list(CS.rownames), list(CS.colnames)
    E = np.asarray(E)[[list(E.rownames).index(j) for j in rx]][:, [list(E.colnames).index(s) for s in sp]]
    CJ = np.asarray(CJ)[[list(CJ.rownames).index(j) for j in rx]][:, [list(CJ.colnames).index(j) for j in rx]]
    CS = np.asarray(CS)
    v = np.asarray([r.getValue(j) for j in rx])
    # residuals relative to the size of the terms they cancel (the rounding scale): |A x| against |A| |x|
    rel_to = lambda res, size: float(np.abs(res).max(initial=0) / max(np.abs(size).max(initial=0), 1e-300))
    aCS, aE = np.abs(CS), np.abs(E)
    aCJ = np.eye(len(rx)) + aE @ aCS  # C^J = I + E C^S: its rounding scale, not |C^J| (which cancels)
    out['theorems'] = {
        'CS E CS + CS': rel_to(CS @ E @ CS + CS, aCS @ aE @ aCS + aCS),
        'CJ E CS': rel_to(CJ @ E @ CS, aCJ @ aE @ aCS),
    }
    # summation needs N v = 0 well resolved against the fluxes: not at steady states whose fluxes are ~0 (v is then
    # rounding noise and N v is as large as |N| |v|)
    N = r.getFullStoichiometryMatrix()
    Nv = np.asarray(N) @ np.asarray([r.getValue(j) for j in N.colnames])
    if rel_to(Nv, np.abs(np.asarray(N)) @ np.abs(np.asarray([r.getValue(j) for j in N.colnames]))) < 1e-8:
        out['theorems']['CS v'] = rel_to(CS @ v, aCS @ np.abs(v))
        out['theorems']['CJ v - v'] = rel_to(CJ @ v - v, aCJ @ np.abs(v) + np.abs(v))
    pars = list(r.model.getGlobalParameterIds())
    cc = {}
    for p in pars:
        for x in sp + rx:
            try:
                cc[(x, p)] = r.getCC(x, p)
            except Exception:
                pass
    out['cc'] = cc
    r0 = rn.RoadRunner(path)  # elasticities to parameters at the initial state
    ee = {}
    for j in r0.model.getReactionIds():
        for p in pars:
            try:
                ee[(j, p)] = r0.getEE(j, p)
            except Exception:
                pass
    out['ee'] = ee
    return out


def gq(c):
    """Global quantity of a COPASI label 'Values[k]' or 'Values[k].InitialValue' (None for local parameters)."""
    m = re.fullmatch(r'Values\[(.*)\](\.InitialValue)?', str(c))
    return m and m.group(1)


def strip(s):
    s = str(s)
    return s[1:-1] if s.startswith('(') and s.endswith(')') else s


def copasi_side(path):
    dm = basico.load_model(path)
    try:
        sp = basico.get_species(model=dm)
        rxn = basico.get_reactions(model=dm)
        pars = basico.get_parameters(model=dm)
        spid = dict(zip(sp.index, sp['sbml_id'])) if sp is not None else {}
        rxid = dict(zip(rxn.index, rxn['sbml_id'])) if rxn is not None else {}
        pid = dict(zip(pars.index, pars['sbml_id'])) if pars is not None else {}
        for res in SS_RES:  # COPASI's solver rejects the tightest resolutions on many models
            basico.set_task_settings(basico.T.STEADY_STATE, {'method': {'Resolution': res}}, model=dm)
            if basico.run_steadystate(model=dm) == 1:
                break
        else:
            return {'error': 'COPASI: no steady state'}
        sp = basico.get_species(model=dm)
        out = {'resolution': res, 'ss': {spid[n]: float(c) for n, c in zip(sp.index, sp['concentration']) if sp.loc[n, 'type'] == 'reactions'}}
        basico.run_mca(model=dm)
        name = lambda n: spid.get(strip(n), rxid.get(strip(n), strip(n)))
        for key, k in (('E', 'elasticities'), ('CS', 'concentration_control_coefficients'), ('CJ', 'flux_control_coefficients')):
            m = basico.get_mca_matrix(k, scaled=True, model=dm)
            if m is None:
                continue
            m = m[[c for c in m.columns if 'Summation' not in str(c)]]
            out[key] = ([name(i) for i in m.index], [name(c) for c in m.columns], m.to_numpy(float))
        # getCC: steady-state sensitivities of concentrations and fluxes to global quantities
        cc = {}
        for effect in ('Non-Constant Concentrations of Species', 'Concentration Fluxes of Reactions'):
            basico.set_sensitivity_settings({'sub_task': 'Steady State', 'effect': effect, 'cause': 'All Parameter Values',
                                             'secondary_cause': 'Not Set',
                                             'method': {'Delta factor': DELTA, 'Delta minimum': 1e-14}}, model=dm)
            basico.run_sensitivities(model=dm)
            s = basico.get_scaled_sensitivities(model=dm)
            if s is None:
                continue
            for i in s.index:
                x = str(i)
                x = rxid.get(strip(x[:-5])) if x.endswith('.Flux') else spid.get(x.strip('[]'))
                for c in s.columns:
                    p = pid.get(gq(c))
                    if x and p:
                        cc[(x, p)] = float(s.loc[i, c])
        out['cc'] = cc
        basico.set_sensitivity_settings({'sub_task': 'Evaluation', 'effect': 'Concentration Fluxes of Reactions',
                                         'cause': 'All Parameter Values'}, model=dm)
        basico.run_sensitivities(model=dm)
        s = basico.get_scaled_sensitivities(model=dm)
        ee = {}
        if s is not None:
            for i in s.index:
                j = rxid.get(strip(str(i)[:-5]))
                for c in s.columns:
                    p = pid.get(gq(c))
                    if j and p:
                        ee[(j, p)] = float(s.loc[i, c])
        out['ee'] = ee
        return out
    finally:
        basico.remove_datamodel(dm)


def compare(path):
    try:
        a = nitro_side(path)
    except Exception as e:
        return {'skip': 'nitro: %s' % str(e)[:150]}
    try:
        b = copasi_side(path)
    except Exception as e:
        return {'skip': 'COPASI: %s' % str(e)[:150]}
    if 'error' in b:
        return {'skip': b['error']}
    res = {'theorems': a['theorems'], 'copasi_resolution': b['resolution']}
    common = [s for s in a['ss'] if s in b['ss']]
    if not common:
        return dict(res, skip='no common species')
    x, y = np.asarray([a['ss'][s] for s in common]), np.asarray([b['ss'][s] for s in common])
    d = np.abs(x - y) / np.maximum(np.abs(y), 1e-9)
    if d.max() > 1e-6:
        return dict(res, skip='different steady states (%.1e)' % d.max())
    diff = {}
    for key in ('E', 'CS', 'CJ'):
        if key not in a or key not in b:
            continue
        (ra, ca, ma), (rb, cb, mb) = a[key], b[key]
        pa, pb = [], []
        for i, ri in enumerate(rb):
            if ri not in ra:
                continue
            for j, cj in enumerate(cb):
                if cj in ca:
                    pa.append(ma[ra.index(ri), ca.index(cj)])
                    pb.append(mb[i, j])
        if pa:
            worst(diff, pa, pb, key)
            res['n_' + key] = len(pa)
    for key in ('cc', 'ee'):
        ks = [k for k in b[key] if k in a[key]]
        if ks:
            worst(diff, [a[key][k] for k in ks], [b[key][k] for k in ks], key)
            res['n_' + key] = len(ks)
            if key in diff and diff[key] > 1e-4:
                k = max(ks, key=lambda k: abs(a[key][k] - b[key][k]) / max(1.0, abs(b[key][k])))
                res['worst_' + key] = [k[0], k[1], a[key][k], b[key][k]]
    res['diff'] = diff
    return res


def main():
    out = sys.argv[1]
    files = sys.argv[2:] or sorted(glob.glob(os.path.join(HERE, '..', 'tests', 'models', 'biomodels', '*.xml')))
    results = {}
    for f in files:
        t = time.time()
        name = os.path.splitext(os.path.basename(f))[0]
        results[name] = compare(f)
        results[name]['seconds'] = round(time.time() - t, 2)
        r = results[name]
        print(name, r.get('skip') or ' '.join('%s %.1e' % kv for kv in r['diff'].items()), flush=True)
        json.dump(results, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main()
