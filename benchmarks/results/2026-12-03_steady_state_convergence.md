# Steady-state convergence: judging Newton on the rates of change

December 2026. Change: commit `0a637cd` (`src/model/steady.rs`), against develop `bc300f9`. Per-model data:
`2026-12-03_steady_state_convergence.json`.

## Summary

The engine's Newton solver measured the rates of change of the species, but accepted them as converged only when
they were below 1e-14 of the largest single reaction term (or 1e-8 of it after a small step). Where a model writes
each species' rate of change as one "reaction" (the Antimony idiom `-> x; <right-hand side>`) or as a rate rule,
that term IS the rate of change, so the test reduced to |f| <= 1e-14 |f| and could never be met: Newton reached the
steady state and reported failure.

The stopping test now uses only the rates of change and their Jacobian, as libroadrunner and COPASI do. On 1075
BioModels, 45 models whose steady state was not found (or was wrong) now agree with libroadrunner 2.11, and no model
that agreed before fails now. Time courses, Jacobians, the SBML Test Suite, the regression models' steady states and
control coefficients, bifurcation and fitting results are unchanged.

## The problem

MatCont's catalytic oscillator (MatCont manual, section 8.1.5), as it was written for the bifurcation tests:

```
J0: -> x; 2*q1*z^2 - 2*q5*x^2 - q3*x*y
J1: -> y; q2*z - q6*y - q3*x*y
J2: -> s; q4*z - k*q4*s
z := 1 - x - y - s
q1 = 2.5; q2 = 2.204678; q3 = 10; q4 = 0.0675; q5 = 1; q6 = 0.1; k = 0.4
x = 0.001137; y = 0.891483; s = 0.062345
```

A simulation settles at x = 0.0010709, y = 0.849607, s = 0.106659, but `steadyState()` failed, even started from
that settled point: each "reaction" rate is the whole rate of change, so the reaction-term scale vanished with the
residual.

## What libroadrunner and COPASI do

- **libroadrunner** (`source/rrNLEQ2Interface.cpp`, develop): NLEQ2 solves F(x) = 0 with F the model's rates of
  change (`getStateVectorRate`, line 290) and decides convergence itself, when the scaled Newton correction is below
  the relative tolerance (1e-12 by default). Afterwards it reports the norm of the rates of change
  (`computeSumsOfSquares`, lines 509-520).
- **COPASI** (`copasi/steadystate/CNewtonMethod.cpp`, develop): by default ("DistanceAndRate") a steady state is
  accepted when both are at most the resolution (1e-9): the rate criterion, max_i |dx_i/dt| / max(|x_i|, atol_i)
  (and |dx_i/dt| itself), and the distance criterion, the Newton step from a least-squares solve, relative and
  absolute.

Neither looks at reaction rates. (COPASI's `isEquilibrium`, which does, decides whether every flux is zero, a
different question.)

## The new test

Converged when either

1. every state's Newton step is at most 1e-12 of it, |dx_i| <= 1e-12 max(|x_i|, 1e-6 max|x|) (the distance, as NLEQ2
   and COPASI), and every rate of change is at most 1e-9 of the precision it can be computed to; or
2. every rate of change is at most 1e-12 of that precision, before a Newton step (so a converged state with a singular
   Jacobian, at a fold, is accepted) or after a full step of at most 1e-6 of each state (by quadratic convergence the
   error left is about 1e-12); or the rates of change are exactly zero, or below `func_norm_tol` when that is set.

The precision a rate of change can be computed to is R_i = sum_j |df_i/dx_j| |x_j|, floored at 1e-6 of the largest
R_i: rounding the state to double precision moves f_i by about 1e-16 R_i. A test relative to the state alone does
not work: in fast networks the rates of change at a state libroadrunner accepts are far from small (2.7e-2 in
Nyman 2011, 2.3e-6 in Poolman's Calvin cycle), because fast reactions amplify the rounding of the state.

## How the test was arrived at

Each version was compared with develop and with libroadrunner on all BioModels; what each comparison showed decided
the next version.

| Version | Test | Against libroadrunner | What went wrong |
|---|---|---|---|
| 1 | step <= 1e-12 of the state, rates <= 1e-9 of each state | 40 better, 11 worse | rejected stiff metabolic networks (rounding exceeds 1e-9 of tiny species); accepted a state with a species at 6e17 (Yi 2003 G-protein cycle) |
| 2 | rates against their own precision R_i | 42 better, 5 worse | rejected species at or decaying to zero (rate as small as the species, negligible for the system) |
| 3 | per-state step; R_i floored at 1e-6 of the largest | 45 better, 0 lost | one libroadrunner test with Newton limited to one iteration needed a longer presimulation |
| 4 | negligible rates also accepted right after a step | | accepted near-zero non-steady states after large steps (3 models) |
| 5 (final) | that acceptance only after a full step of at most 1e-6 of each state | 45 better, 0 lost | none found |

## Verification of the final version

**Against develop (bc300f9), everything the capture records:**

| | Unchanged | Rounding (< 1e-14) | Changed |
|---|---|---|---|
| Time courses and Jacobians, 1075 BioModels | 1075 | | |
| SBML Test Suite, 1823 cases | 1808 | 15 (as between two runs of the same build) | |
| Regression models: time course, Jacobian, steady state, control coefficients | 60 | | |
| Bifurcation (4 diagrams), fitting, seeded Gillespie | 6 | | |
| PEtab objectives and gradients, 33 problems | 32 | 1 (Brannmark: objective 8e-10; one gradient component 4e-4 of the gradient's size, within the noise of its pre-equilibration) | |
| BioModels steady states from their initial values | 812 | 165 (< 1e-6 relative) | 98 |

**The 263 BioModels whose steady state changed at all, judged against libroadrunner 2.11.0** (agrees: within 1e-6 of
the largest concentration):

| Before | After | Models |
|---|---|---|
| agrees | agrees | 87 |
| fails | agrees | **42** |
| differs | agrees | **3** |
| libroadrunner fails | libroadrunner fails | 48 |
| fails | state found, libroadrunner fails | 38 |
| differs | differs | 20 |
| fails | fails | 15 |
| fails | differs | 8 |
| agrees | differs | 1 (Panteleev 2002 TFPI: libroadrunner's state has TFPI = -168, a negative concentration; ours is positive) |
| differs | fails | 1 |

**New states libroadrunner cannot confirm:** each was checked by simulating from it to t = 100. All 43 with floating
species stay put (largest change below 1e-6 of the largest concentration, most below 1e-14); the other 4 have no
floating species (rate-rule models). Three of them have clearly negative values (BIOMD 332, 333, 397), as stationary
solutions of their equations; libroadrunner fails on all three.

**The models gained** are mostly ODE models written as rate rules, which the old test could never accept:
Hodgkin-Huxley (1952), FitzHugh (1961), Plant (1981), Chay (1997), Bertram (2000, 2007), Tolic (2000), Larsen (2004),
Dalla Man (2007), Fridlyand (2010), Sturis (1991), Leloup (1999), Voit (2003), Koschorreck (2008) and others; and
reaction networks with very wide concentration ranges (Liu 2011 complement, 4e-25 to 5e3; Lai 2014 MWC, 194 species;
Koo 2013; Ota 2015).

**Tests:** Rust 897, Python 4765, the ported libroadrunner suite 424 and the C API suite 27 pass. A new engine test,
`model::steady::tests::net_rate_reactions_converge` (the catalytic oscillator), fails on the old stopping test and
passes on the new one.

## Open points

- **Panteleev 2002 TFPI and Lei 2001 yeast (earlier versions):** different steady states from libroadrunner's; in
  the TFPI case libroadrunner's is negative. Models with several steady states can legitimately give different
  answers from different solvers.
- **The 8 models where the new state differs from libroadrunner's** (BIOMD 119, 147, 150, 500, 501, 692, 713, 747):
  in two (Aston 2018, Liebal 2012) libroadrunner's state is negative; Golomb 2006 and Morris 2002 have more than one
  steady state; all stay put when simulated.
- **PEtab Brannmark 2010:** its objective is only reproducible to about 1e-7 and 9e-5 from AMICI's, before and after
  this change; the small gradient change in `km2` is within that.

## Method

A capture script recorded every number (as exact hex floats) from each build: the regression models, all BioModels
(time course, Jacobian at the initial state, and the steady state from the initial values, in worker processes with a
time limit), the PEtab collection's objectives and gradients at the nominal parameters, the bifurcation and fitting
examples, a seeded Gillespie run and the SBML Test Suite. Two captures of the same build agree except for 15 SBML
Test Suite cases at 1e-15, the noise floor. Each changed BioModel was then solved by libroadrunner 2.11.0 and the
species compared by name; new states libroadrunner could not confirm were checked by simulation.
