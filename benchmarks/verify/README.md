# Verifying that a change leaves the numbers alone

Used for the merges with Gio's main and the steady-state convergence change
(`benchmarks/results/2026-12-03_steady_state_convergence.md`).

1. Install each build in its own venv (with libroadrunner==2.11.0 in one of them for step 3).
2. `python capture.py out.json` with each venv's python: every number (as exact hex floats) from the 20
   regression models, all BioModels (time course, Jacobian, steady state from the initial values, in worker
   processes with time limits), the PEtab collection at the nominal parameters (objective and gradient; set
   `PETAB_COLLECTION` to its `problems` folder; Chen and Froehlich skipped), the bifurcation and fitting examples,
   a seeded Gillespie run and every SBML Test Suite case. About 90 s. Then `python compare.py a.json b.json`:
   per group, identical / rounding (largest relative difference) / changed. Two captures of the same build differ
   only in 15 SBML Test Suite cases at 1e-15 (the noise floor).
3. For BioModels whose steady state changed: `python steady_states.py nitro|lrr out.json BIOMD....xml ...` with
   each build and with libroadrunner, then compare by species id (agreement: within 1e-6 of the largest
   concentration).
4. `python drift.py states.json BIOMD....xml ...`: simulate from the found steady state to t = 100; a steady state
   stays put (drift < 1e-6 of the largest concentration).

The BioModels are in `tests/models/biomodels` (`benchmarks/biomodels_download.py`).
