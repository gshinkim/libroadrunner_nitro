# Metabolic control analysis: roadrunner_nitro against COPASI (BioModels)

2026-12-04. roadrunner_nitro develop e3398e0 (exact getCC/getuCC by the implicit function theorem), COPASI 4.49
(copasi-basico), libroadrunner 2.11.0 as a third opinion. Script: `benchmarks/mca_copasi.py`; raw per-model results:
`2026-12-04_mca_vs_copasi.json`.

## What was compared

For each of the 1075 curated BioModels both tools find a steady state from the initial values. Where they agree on
it (every species within 1e-6 relative), the script compares

- the scaled elasticities, concentration and flux control coefficients (COPASI's MCA task, finite differences with
  modulation factor 1e-9, steady-state resolution 1e-12, or 1e-9 where COPASI rejects 1e-12);
- `getCC(variable, parameter)` for every floating species and reaction against every global parameter (COPASI's
  sensitivities task, steady-state subtask, one-sided differences, delta factor 1e-7);
- `getEE(reaction, parameter)` at the initial state (sensitivities task, evaluation subtask);
- on nitro's own unscaled matrices the summation and connectivity theorems.

Differences are |nitro - COPASI| / max(1, |COPASI|).

## Coverage

269 models compared. Not compared: 306 with events or time-dependent rates (no steady state for MCA), 192 where
COPASI finds no steady state, 120 where nitro's Newton finds none from the initial values, 113 with a singular
Jacobian at the steady state, 59 where the tools reach different steady states (multistationarity), 16 others
(9 a pandas error in the script's COPASI side, 4 dependent fast reactions, 2 an SBML function nitro does not know,
1 a species with a rate rule).

## Agreement

Median per-model largest difference: elasticities 1.4e-7, concentration control coefficients 2.0e-7, flux control
coefficients 3.2e-7, getCC 5.5e-7, getEE 2.5e-8: COPASI's finite differences are the limit.

The theorems hold on nitro's matrices to rounding: C^S E C^S = -C^S and C^J E C^S = 0 on every model (largest
3e-10, an ill-conditioned model, relative to the size of the terms that cancel); C^S v = 0 and C^J v = v wherever
N v = 0 is resolved against the fluxes (at steady states whose fluxes are ~1e-20 the fluxes are rounding noise and
summation cannot be tested). The theorem values stored in the JSON were computed with the script's first
normalisation, which misreported exactly those cases; the committed script measures them as above.

## The tail: every difference explained, none a nitro error

120 models have some entry differing by more than 1e-5. Every differing entry (rerun in both tools) was classified:

| Cause | Entries | Verdict |
| --- | --- | --- |
| zero flux or zero concentration in the scaling (v_i, v_j or [S] below 1e-9 of the largest) | 22 195 | undefined there; the tools use different conventions (nitro: scaled rows of fluxes below the flux threshold are 0) |
| COPASI reports exactly 0 | 5 116 | parameters set by initial assignments: COPASI re-evaluates initial assignments when it perturbs a parameter, so a perturbed assignment target snaps back (getEE 0) and a parameter used only in initial assignments moves other values (getCC nonzero); nitro, like libroadrunner, perturbs the value itself |
| other | 5 911 | below |

The "other" entries, checked against central differences of steady states (or of the rates) and libroadrunner:

- BIOMD0000000347 / 861 (709 flux and 504 concentration control coefficients): a whole column, reaction_17 (a
  source), where nitro has C^J = 1 over the downstream reactions and COPASI -0.096. Multiplying reaction_17's rate by
  a new parameter e17 = 1: nitro's getCC, nitro's matrix entry, a central difference of steady states and
  libroadrunner's getCC all give 1.000000. COPASI's MCA is wrong here; BIOMD0000000576 (re7) is the same pattern.
- getCC where nitro gives exactly 0 and COPASI an O(1) value (504 entries, 11 models): in 8 the parameter appears in
  no rate law, only in initial assignments (definition, as above); in BIOMD0000000365 and 569 the variable is ~1e-10
  and the central difference is 5e-19 and 0; in BIOMD0000000796 the flux does not depend on the parameter (central
  difference exactly 0) and COPASI reports 6.8e5.
- getEE (414 entries at nonzero flux): nitro equals its exact uEE * p / v in every one; the example BIOMD0000000246
  (net rate V1_P P_C / (K_p + P_C) - V2_P ..., elasticity 2.127168 to V1_P) agrees with a central difference of the
  rate and with libroadrunner; COPASI's 0 is the initial-assignment snap-back (V1_P = V_phos).
- the rest: 1e-4 to 1e-3 relative differences on ill-conditioned models (BIOMD0000000446, 518, 030, 448, 449, 015),
  COPASI's one-sided finite differences.

## The near-zero cases (libroadrunner bug report)

libroadrunner 2.12's getuEE returns -591.11 for 1400 at a concentration of 0 (its finite difference falls back to the
diff step 0.02 as an absolute step); nitro's getuEE and uec() are exact derivatives of the rate laws (1400 to 1e-14).
nitro's getuCC had the same fallback (a pole at p = -0.02 made it fail at p = 0); it is now exact
(tests/test_mca_exact.py: closed forms to 1e-10 at p = 0, 1e-14, 1e-6, 1e-2, 1).
