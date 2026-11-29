"""The PEtab v2 test suite (PEtab-dev/petab_test_suite, petabtests/cases/v2.0.0/sbml) against roadrunner_nitro.fit.

Each case is loaded, evaluated at its parameters' nominal values, and compared with its solution file: the
log-likelihood (llh), chi2, the log prior summed over the parameters, the unnormalized log posterior, and every
simulated value (absolute differences, within each case's own tolerances). A case refused with an error message
is reported as refused, with the message.

usage: python benchmarks/petab_v2_suite.py <petab_test_suite>/petabtests/cases/v2.0.0/sbml [--out results.json]
"""
import argparse
import json
import os
import re
import sys

import numpy as np

from roadrunner_nitro import fit


def yaml_flat(path):
    """{key: value} of a solution file's scalars and the log_prior entries (a flat YAML)."""
    out, prior, in_prior = {}, {}, False
    for line in open(path, encoding='utf-8'):
        if not line.strip():
            continue
        m = re.match(r'^(\s*)([\w.]+):\s*(.*)$', line.rstrip())
        if not m:
            continue
        ind, k, v = m.groups()
        if not ind:
            in_prior = k == 'log_prior'
            if v and not v.startswith('- '):
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
        elif in_prior and v:
            prior[k] = float(v)
    out['log_prior'] = prior
    return out


def read_tsv(path):
    rows = [l.rstrip('\n').split('\t') for l in open(path, encoding='utf-8-sig') if l.strip()]
    return [dict(zip(rows[0], r)) for r in rows[1:]]


def run_case(d):
    case = os.path.basename(d)
    yaml = os.path.join(d, f'_{case}.yaml')
    sol = yaml_flat(os.path.join(d, f'_{case}_solution.yaml'))
    r = {'case': case}
    try:
        p = fit.Problem.from_petab(yaml)
        th = p.nominal
        lik, prior = p.objective_parts(th)
        sim = np.asarray(p.simulate(th))
        z = np.asarray(p.residual_table(th)['standardized_residual']) if 'chi2' in sol else None
    except Exception as e:  # noqa: BLE001
        r.update(status='refused' if 'not supported' in str(e) else 'error', message=str(e).splitlines()[0])
        return r
    checks = {}
    if 'llh' in sol:
        checks['llh'] = (-lik, sol['llh'], sol.get('tol_llh', 1e-3))
    if 'chi2' in sol:
        checks['chi2'] = (float(np.sum(z ** 2)), sol['chi2'], sol.get('tol_chi2', 1e-3))
    if sol['log_prior']:
        checks['log_prior'] = (-prior, sum(sol['log_prior'].values()), max(sol.get('tol_log_prior', 1e-12), 1e-12))
    if 'unnorm_log_posterior' in sol:
        checks['unnorm_log_posterior'] = (-(lik + prior), sol['unnorm_log_posterior'], sol.get('tol_unnorm_log_posterior', 1e-3))
    ref = np.array([float(x['simulation']) for x in read_tsv(os.path.join(d, '_simulations.tsv'))])
    if len(ref) == len(sim):
        checks['simulations'] = (float(np.max(np.abs(sim - ref))) if len(ref) else 0.0, 0.0, sol.get('tol_simulations', 1e-3))
    else:
        checks['simulations'] = (float('nan'), 0.0, 0.0)
    r['checks'] = {k: {'ours': a, 'expected': b, 'diff': abs(a - b), 'tol': t} for k, (a, b, t) in checks.items()}
    r['status'] = 'pass' if all(abs(a - b) <= t for a, b, t in checks.values()) else 'fail'
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cases')
    ap.add_argument('--out')
    a = ap.parse_args()
    out = []
    for c in sorted(os.listdir(a.cases)):
        d = os.path.join(a.cases, c)
        if not (os.path.isdir(d) and c.isdigit()):
            continue
        r = run_case(d)
        out.append(r)
        detail = r.get('message') or ', '.join(f"{k} {v['diff']:.1e}" for k, v in r['checks'].items())
        print(f"{c}  {r['status']:8s} {detail}", flush=True)
    n = {s: sum(1 for r in out if r['status'] == s) for s in ('pass', 'fail', 'refused', 'error')}
    print(f"\n{n['pass']} pass, {n['fail']} fail, {n['refused']} refused, {n['error']} error of {len(out)}")
    if a.out:
        with open(a.out, 'w') as f:
            json.dump({'python': sys.version.split()[0], 'cases': out}, f, indent=1)


if __name__ == '__main__':
    main()
