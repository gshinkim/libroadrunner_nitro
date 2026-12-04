# Solver census: nitro's BDF against libroadrunner's CVODE and diffsol on the BioModels

2026-12-04. Default time courses (simulate 0..100, 101 points, each engine's default integrator: roadrunner_nitro
BDF at rtol 1e-6, atol 1e-12; libroadrunner 2.11.0 CVODE likewise; diffsol 0.20's BDF, TR-BDF2 and ESDIRK34 at the
same tolerances, dense nalgebra matrices, through nitro's model equations and exact Jacobian) against COPASI 4.49
(LSODA at rtol 1e-10, atol 1e-14) for the 1034 BioModels COPASI simulates (of 1075: errors in COPASI, one timeout,
BIOMD0000000316 skipped: hours at that tolerance). Raw per-model results (time, error, message) in
`2026-12-04_solver_census/`, the summary as printed in `summary.txt`.

Scripts: `benchmarks/copasi_references.py` (references, ~40 min), `benchmarks/solver_census.py run` (one engine,
~3 min for nitro) and `summary`. The diffsol rows need a build with the diffsol switch of
`benchmarks/experiments/2026-12-04_bdf_jacobian_staleness_and_diffsol_switch.patch` (its dae.rs and simulate.rs parts)
and RRN_DIFFSOL=bdf|tr_bdf2|esdirk34. Desktop, 10 threads, runs one after another.

Error per model: the largest |x - ref| / s over the 101 times and the species COPASI integrates, with s per species
the larger of its own largest |ref| and 1e-6 of the model's largest |ref| (without that floor a species that stays at
~1e-30 turns an absolute 1e-14 into an "error" of 1e16). Time: integration only (best of 3), loading not timed.

## Results (964 models run by all six)

| Run | Ran (of 1034) | Crashes | Time | Median error | 90% | > 1e-3 | > 1e-2 | > 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nitro f3c7621 | 1004 | 0 | 2.02 s | 2.7e-6 | 7.5e-5 | 31 | 13 | 9 |
| nitro e3398e0 (before the LU fix) | 1004 | 0 | 1.95 s | 2.7e-6 | 7.3e-5 | 32 | 13 | 9 |
| libroadrunner 2.11.0 | 997 | 0 | 4.76 s | 5.5e-6 | 1.2e-4 | 36 | 18 | 9 |
| diffsol 0.20 BDF | 975 | 6 | 9.08 s | 2.4e-6 | 9.0e-5 | 37 | 22 | 15 |
| diffsol 0.20 TR-BDF2 | 974 | 6 | 12.61 s | 1.5e-5 | 4.1e-4 | 74 | 31 | 18 |
| diffsol 0.20 ESDIRK34 | 972 | 6 | 11.52 s | 3.8e-6 | 1.1e-4 | 38 | 24 | 18 |

- nitro's BDF is at least as accurate as libroadrunner's CVODE on the BioModels, runs more of them, and is 2.4x faster
  in integration. No model is off by more than 1e-2 in nitro and within 1e-3 in libroadrunner.
- diffsol (as wired in: dense matrices) is 4.5-6x slower than nitro, no more accurate, and panics on 6 models
  (nalgebra "Matrix slicing out of bounds", all three methods). Two models are off in nitro but within 1e-3 for one
  diffsol method: BIOMD0000000435 (also off in libroadrunner: 5.5) and BIOMD0000000609 (1.7e-2).
- Models off in every engine (BIOMD0000000111, 183, 437 and others) point at the reference or at the model.
- The two nitro rows differ little on these 964 because the models the LU fix (f3c7621) repaired, 338, 339, 918, are
  mostly among those diffsol does not run; on all 1004 nitro runs the fix changed errors 1.5e12 -> 1.1e-5 (338),
  1.6e12 -> 2.8e-5 (339), 1.8e27 -> 1.6e-6 (918), 2.75 -> 3.7e-6 (340), 4.8e-2 -> 1.7e-6 (474) and nothing for the worse.

## The model reported from Hwacha

S1 -> S2 with rate (k1 S1 - k_1 S2)(1 + c S2^q): for q from about 10 the stiff eigenvalue sweeps from -5e8 to -1e4
within one time unit, and every Jacobian-reusing BDF drifts off the slow manifold between Jacobian refreshes and jumps
back (nitro's, CVODE's, diffsol's). Default settings, error after the switch: q = 13.75 (the report) nitro 4.6e-3,
libroadrunner 0.46; q = 15 nitro 1.3e-4, libroadrunner fails (CV_ERR_FAILURE). At rtol 1e-8 nitro's error is 5e-7. A
Jacobian staleness check (refresh when the simplified Newton contraction exceeds 0.5) fixes the report's c sweep but
costs 10-17% and changes no BioModel for the better; it is kept as a patch in benchmarks/experiments, not applied.
