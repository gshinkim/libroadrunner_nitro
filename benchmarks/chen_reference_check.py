"""Chen_MSB2009: why our objective at the nominal parameters (130591.75) differs from AMICI's listed reference
(llh -115700.12, "benchmark collection reference ignores factor 1/2"). Run with libroadrunner, pandas and
roadrunner_nitro installed.

1. The standard normal likelihood with the collection's own simulated values (simulations.tsv): 130669.49, near
   ours; no standard form of the likelihood gives 115700 from the problem's data.
2. The decisive points: AKT_PP at t = 1950 in model1_data1 and model1_data4 (measured 0.0, sigma 0.1: together
   about 126 000 of the objective). libroadrunner (an independent engine, rtol 1e-10, atol 1e-14) against
   roadrunner_nitro and simulations.tsv: the two engines agree to all printed digits; simulations.tsv differs
   from both by up to 3e-3.

usage: python benchmarks/chen_reference_check.py <collection>/problems/Chen_MSB2009/v1
"""
import os
import sys

import numpy as np
import pandas as pd


def main(d):
    meas = pd.read_csv(os.path.join(d, 'measurements.tsv'), sep='\t')
    sim = pd.read_csv(os.path.join(d, 'simulations.tsv'), sep='\t')
    par = pd.read_csv(os.path.join(d, 'parameters.tsv'), sep='\t')
    cond = pd.read_csv(os.path.join(d, 'conditions.tsv'), sep='\t')
    s = pd.to_numeric(meas['noiseParameters']).values
    r = meas['measurement'].values - sim['simulation'].values
    print(f'normal likelihood with simulations.tsv: {0.5 * np.sum((r / s) ** 2) + 0.5 * np.sum(np.log(2 * np.pi * s ** 2)):.4f}'
          '  (AMICI reference: 115700.1193)')

    from roadrunner_nitro import fit
    p = fit.Problem.from_petab(os.path.join(d, 'problem.yaml'))
    print(f'roadrunner_nitro objective at the nominal parameters: {p.objective(p.nominal):.4f}')
    ours = p.residual_table(p.nominal)

    import roadrunner
    rr = roadrunner.RoadRunner(os.path.join(d, 'model.xml'))
    rr.integrator.relative_tolerance, rr.integrator.absolute_tolerance = 1e-10, 1e-14
    gp = set(rr.model.getGlobalParameterIds())
    vals = {row.parameterId: row.nominalValue for row in par.itertuples()}
    for _, c in cond.iterrows():
        rr.resetAll()
        for k, v in vals.items():
            if k in gp:
                rr[k] = v
        for k in cond.columns[2:]:
            rr[k] = c[k]
        rr.reset()
        res = rr.simulate(0, 1950, 3, selections=['time', '[c472]', '[c484]', '[c497]', '[c498]'])
        y_rr = sum(res[-1, 1:]) / vals['AKT_t']
        pick = lambda t: t[(t.observableId == 'AKT_PP') & (t.time == 1950) & (t.simulationConditionId == c.conditionId)]
        y_ours = pick(ours).simulation.values[0]
        y_tsv = pick(sim).simulation.values[0]
        print(f'{c.conditionId}: AKT_PP(1950) libroadrunner {y_rr:.6f}  roadrunner_nitro {y_ours:.6f}  simulations.tsv {y_tsv:.6f}')


if __name__ == '__main__':
    main(sys.argv[1])
