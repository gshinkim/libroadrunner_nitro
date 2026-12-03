/**
 * \file rrc_bif.h
 * \brief Bifurcation analysis in roadrunner_nitro: how a model's steady states and periodic orbits change with its
 * parameters.
 *
 * \note Provisional in 1.0: this API may still change in 1.x releases while it gains more use. The
 * libroadrunner-compatible API (rrc_api.h, rrc_utilities.h) is stable.
 *
 * Not part of libroadrunner: this header is roadrunner_nitro's own, and every function here is prefixed `bif` so it
 * never clashes with libroadrunner's names.
 *
 * What it does. The methods are those of bifurcata (https://github.com/sys-bio/bifurcata-rs), run on the model's
 * exact Jacobian. Five analyses, each one call that returns a result handle:
 *  - bifRun: the curve of steady states in one parameter, followed by pseudo-arclength continuation (so it is
 *    traced round folds) both ways from the steady state at the model's current values until it leaves the range.
 *    Every point gets its stability (the number of eigenvalues of the Jacobian with positive real part). Folds
 *    (limit points, saddle-nodes), branch points and Hopf points are located (to about eight significant figures)
 *    and classified: the fold coefficient a, and for a Hopf point the first Lyapunov coefficient l1, which says
 *    whether it is supercritical (a stable limit cycle is born) or subcritical (an unstable one). Optionally the
 *    other branch through each branch point is followed too ("switch").
 *  - bifRunCurve: a curve of folds or of Hopf points in two parameters, the boundary in the parameter plane between
 *    regions of different behaviour. On it, the codimension-2 points: cusp, Bogdanov-Takens, zero-Hopf, Bautin
 *    (generalised Hopf) and double Hopf, with their normal-form coefficients.
 *  - bifRunCycles: the branch of periodic orbits (limit cycles) in one parameter, grown from a Hopf point or found
 *    by simulation, computed by orthogonal collocation. Each point has the orbit's period and each state's range
 *    over the orbit. Its bifurcations, from the Floquet multipliers: folds of cycles, period doublings,
 *    Neimark-Sacker (torus) points and branch points of cycles.
 *  - bifRunCycleCurve: a curve of folds of cycles, period doublings or Neimark-Sacker points in two parameters,
 *    with the codimension-2 points of cycles on it.
 *  - bifRunDiagram: the automatic diagram in one parameter: every branch point switched at to a depth, and
 *    optionally the periodic orbits from every Hopf point, within budgets of branches, points and time.
 *
 * Parameters that can be varied (bifGetParameterIds): global parameters not set by rules, boundary species (their
 * concentrations) and conserved moiety totals `_CSUM0`, `_CSUM1`, ... (amounts, as libroadrunner defines them,
 * whether or not conserved moiety analysis is switched on). The model's values are not changed by a run.
 *
 * Refused with an error: models with events, delays, algebraic rules or rates that depend on time.
 *
 * Conventions (as rrc_api.h):
 *  - Opaque handles (BifOptionsHandle, BifResultHandle), each freed by its bifFree* function.
 *  - Vectors, matrices, string arrays and text returned here are owned by the caller and freed with
 *    freeVector / freeMatrix / freeStringArray / freeText (rrc_utilities.h). Matrices are row-major.
 *  - Errors: functions return false, NULL or -1; the message is in getLastError() (rrc_api.h).
 *  - Indices (branches, bifurcations) start at 0.
 *
 * A first diagram:
 * ~~~{.c}
 * RRHandle rr = createRRInstance();
 * loadSBMLFromFile(rr, "model.xml");
 * BifResultHandle r = bifRun(rr, "k1", 0.0, 10.0, NULL);         // NULL: default options
 * if (!r) { printf("%s\n", getLastError()); return 1; }
 * for (int k = 0; k < bifGetNumBifurcations(r); k++) {
 *     double value; int branch;
 *     char* kind = bifGetBifurcation(r, k, &value, &branch);    // "Fold", "Hopf", ...
 *     char* cls = bifGetBifurcationClassification(r, k);        // "supercritical", ...
 *     printf("%s at k1 = %g %s\n", kind, value, cls);
 *     freeText(kind); freeText(cls);
 * }
 * bifFreeResult(r);
 * ~~~
 * The complete, tested program is capi/examples/bif.c in the repository.
 */
#ifndef rrc_bifH
#define rrc_bifH

#include "rrc_exporter.h"
#include "rrc_types.h"

#if defined(__cplusplus)
namespace rrc
{
extern "C"
{
#endif

typedef void* BifOptionsHandle;  /*!< settings of a run */
typedef void* BifResultHandle;   /*!< the result of a run */

/** \defgroup bif_run Running an analysis
 *  Choose the parameters and settings, and run one of the five analyses.
 *  @{ */

/** The ids of the parameters a bifurcation analysis of the model loaded in `rr` can vary: global parameters (not
 *  set by rules), boundary species, and conserved moiety totals `_CSUMk`. NULL on error. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetParameterIds(RRHandle rr);

/** Default settings for every analysis: both directions, no branch switching, at most 1000 points per branch (200
 *  on periodic orbits), steps scaled to the range, bifurcations detected and classified; orbits grown from a Hopf
 *  point on a mesh of 20 intervals with 4 collocation points; an automatic diagram to depth 3 without orbits. */
C_DECL_SPEC BifOptionsHandle rrcCallConv bifCreateOptions(void);

/** Change a setting. False (and getLastError) for an unknown name or a value out of range.
 *
 *  Every analysis:
 *  - "direction": 0 both ways from the current value (default), 1 increasing the parameter only, -1 decreasing it.
 *    For a curve in two parameters: the curve's two directions.
 *  - "maxPoints": points per branch at most (default 1000; 200 on periodic orbits).
 *  - "initialStep", "maxStep", "minStep": arclength steps, measured in the parameters and the independent states
 *    together (on an orbit, in every mesh value). By default the first step is max(0.01, width / 1000) and the
 *    largest max(0.1, width / 100), where width = upper - lower; a smaller "maxStep" gives a finer curve.
 *  - "normalForms": 1 to compute the normal-form coefficients and classify the points found (default), 0 not to.
 *  - "detect": 1 to detect bifurcations (default), 0 to follow the curve only.
 *
 *  bifRun and bifRunCurve:
 *  - "switch": bifRun follows, at each branch point, the other branch through it (both ways); bifRunCurve starts
 *    the curve of the other kind at each zero-Hopf and Bogdanov-Takens point. 0 not to (default).
 *
 *  Periodic orbits (bifRunCycles, bifRunCycleCurve; the mesh also bifRunDiagram):
 *  - "fromSimulation": 0 grows the orbits from the first Hopf point on the steady-state branch (default); 1 finds
 *    an attracting orbit by simulating from the model's current state at the parameter's current value (for an
 *    orbit with no Hopf point to grow from, or a degenerate Hopf point).
 *  - "intervals", "collPoints": the collocation mesh (default 20 and 4; collPoints 1 to 7). Each state's range over
 *    an orbit is taken over the mesh: a sharp peak needs more intervals.
 *  - "settle", "search", "simulationStep": a simulation start's transient time, the time searched for one period,
 *    and its fixed step (default 400, 60, 0.001).
 *
 *  The automatic diagram (bifRunDiagram):
 *  - "maxDepth": levels of branches below the first two (a switch at a branch point, or the orbits from a Hopf
 *    point, is one level; default 3).
 *  - "maxBranches", "maxTotalPoints": steady-state branches, and their points over the whole diagram (default 32
 *    and 20000).
 *  - "cycles": 1 to follow the periodic orbits from every Hopf point (default 0); "maxCycleBranches",
 *    "maxCyclePoints", "cyclePointsPerBranch": their budgets (default 4, 4000, 200).
 *  - "timeLimit": seconds; the diagram stops when it is reached, keeping what it found (default: none). */
C_DECL_SPEC bool rrcCallConv bifSetOption(BifOptionsHandle o, const char* name, double value);

/** Free settings. */
C_DECL_SPEC bool rrcCallConv bifFreeOptions(BifOptionsHandle o);

/** Follow the steady states of the model loaded in `rr` as `parameter` varies over [lower, upper], from the steady
 *  state at the model's current values; the parameter's current value must lie in the range. `o` may be NULL for
 *  the defaults. The model's values are left unchanged. NULL on error (an unknown parameter, the current value
 *  outside the range, no steady state found, a start that cannot be corrected onto the curve, an unsupported
 *  model).
 *
 *  The start is the steady state the steady-state solver finds from the current values. In a model with several
 *  steady states it may not be the one wanted: simulate first (or set values near the one wanted).
 *
 *  A run that reaches the bounds of the range is a normal end (bifGetExitCode 1); one where the continuation
 *  failed after the start returns a result too, with exit code 2 and the reason in bifGetMessage. */
C_DECL_SPEC BifResultHandle rrcCallConv bifRun(RRHandle rr, const char* parameter, double lower, double upper, BifOptionsHandle o);

/** A curve of folds (`kind` "fold") or of Hopf points ("hopf") in two parameters: the first such point on the
 *  steady-state branch in `parameter` over [lower, upper] (from the steady state at the current values), followed
 *  with `second` free. The range bounds the first parameter only: a curve that runs off in the second ends at
 *  "maxPoints". The result has two active parameters (bifGetActiveParameterIds), every point of the curve is a fold
 *  or Hopf point, and its bifurcations are codimension-2 points: "Cusp" (coefficient c), "BogdanovTakens" (a, b),
 *  "ZeroHopf", "Bautin" (MatCont's GH, where l1 vanishes; omega) and "HopfHopf". NULL on error, as bifRun, and when the
 *  steady-state branch has no point of that kind in the range. */
C_DECL_SPEC BifResultHandle rrcCallConv bifRunCurve(RRHandle rr, const char* parameter, const char* second, double lower,
                                                    double upper, const char* kind, BifOptionsHandle o);

/** The branch of periodic orbits in `parameter` over [lower, upper]: grown from the first Hopf point on the
 *  steady-state branch through the steady state at the current values (the branch starts there, with the period
 *  2 pi / omega), or with option "fromSimulation" found by simulating from the model's current state onto an
 *  attracting orbit at the parameter's current value (then followed both ways). Each point has the period and each
 *  independent state's minimum and maximum over the orbit (bifGetBranch). Located on it: "FoldCycle" (LPC),
 *  "PeriodDoubling" (PD), "NeimarkSacker" (NS, torus) and "BranchPointCycle" (BPC), with their periods
 *  (bifGetBifurcationPeriod) and coefficients. An orbit's stability is not reported per point (it is given by its
 *  Floquet multipliers, not by the spectrum at one point of it). NULL on error, as bifRun, and when there is no
 *  Hopf point in the range or the simulation finds no orbit. */
C_DECL_SPEC BifResultHandle rrcCallConv bifRunCycles(RRHandle rr, const char* parameter, double lower, double upper,
                                                     BifOptionsHandle o);

/** A curve of folds of cycles (`kind` "lpc"), period doublings ("pd") or Neimark-Sacker points ("ns") in two
 *  parameters: the branch of periodic orbits in `parameter` (as bifRunCycles), the first point of that kind on it,
 *  followed with `second` free. The range bounds the first parameter, for the orbits and the curve. Each point is
 *  an orbit (period and ranges, as bifRunCycles) at both parameters; the codimension-2 points of cycles on the curve
 *  are located ("FoldFlip", "FoldNeimarkSacker", "FlipNeimarkSacker", "DoubleNeimarkSacker", "Resonance11" to
 *  "Resonance14", "CuspCycle", "GeneralisedFlip", "Chenciner"). NULL on error, as bifRunCycles, and when the
 *  orbits carry no point of that kind. */
C_DECL_SPEC BifResultHandle rrcCallConv bifRunCycleCurve(RRHandle rr, const char* parameter, const char* second,
                                                         double lower, double upper, const char* kind, BifOptionsHandle o);

/** The automatic bifurcation diagram in `parameter` over [lower, upper]: the steady states through the steady state
 *  at the current values both ways, then the other branch at every branch point found, level by level to
 *  "maxDepth", and with option "cycles" the periodic orbits from every Hopf point; a branch already traced (reached
 *  again from another point) is not traced twice. The branches form a tree (bifGetBranchInfo: parent and origin);
 *  bifGetBranchType tells steady states from orbits. Stopping at a budget or at "timeLimit" is a normal end (exit
 *  code 1), keeping what was found; bifGetMessage says why it stopped. NULL on error, as bifRun. */
C_DECL_SPEC BifResultHandle rrcCallConv bifRunDiagram(RRHandle rr, const char* parameter, double lower, double upper,
                                                      BifOptionsHandle o);

/** Free a result. */
C_DECL_SPEC bool rrcCallConv bifFreeResult(BifResultHandle r);

/** @} */

/** \defgroup bif_result Results
 *  The branches and the bifurcations found on them, the same for every analysis.
 *  @{ */

/** How the run ended: 0 finished, 1 stopped at a bound of the range or a budget (the normal end), 2 the
 *  continuation failed (see bifGetMessage); -1 on error. */
C_DECL_SPEC int rrcCallConv bifGetExitCode(BifResultHandle r);

/** A one-line description of how the run ended. */
C_DECL_SPEC char* rrcCallConv bifGetMessage(BifResultHandle r);

/** The parameters the run varied: one, or two for bifRunCurve and bifRunCycleCurve (the first is the bounded one). */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetActiveParameterIds(BifResultHandle r);

/** The ids of the model's states (floating species, then variables with rate rules): the columns of a
 *  steady-state branch's matrix after the parameters, and the entries of bifGetBifurcationState. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetStateIds(BifResultHandle r);

/** The number of branches: for bifRun one per direction from the start, plus two per branch point switched at; for
 *  the curves one per direction (plus switched curves); for bifRunCycles one from a Hopf point, one per direction
 *  from a simulation; for bifRunDiagram every branch of the tree. */
C_DECL_SPEC int rrcCallConv bifGetNumBranches(BifResultHandle r);

/** "equilibrium" (a curve of steady states, or of folds or Hopf points) or "cycle" (periodic orbits). */
C_DECL_SPEC char* rrcCallConv bifGetBranchType(BifResultHandle r, int branch);

/** The ids of the columns of bifGetBranch's matrix for this branch. Steady states: the active parameter(s), every
 *  state (bifGetStateIds), then "unstable". Periodic orbits: the active parameter(s), "period", then "min(S)" and
 *  "max(S)" for each independent state S. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetBranchColumnIds(BifResultHandle r, int branch);

/** The points of a branch, one per row, the columns as bifGetBranchColumnIds says. For a one-parameter steady-state
 *  run: column 0 the parameter, then every state, and last the number of eigenvalues with positive real part (0:
 *  stable). For periodic orbits: the parameter(s), the period, each independent state's minimum over the orbit, then
 *  its maximum (taken over the collocation mesh). The last point of a branch that reached the end of the range is
 *  the first past the bound. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv bifGetBranch(BifResultHandle r, int branch);

/** How a branch ended ("parameterBound", "maxPoints", "stepTooSmall", "correctorFailed", ...), as text. A branch
 *  found by switching, or the orbits from a Hopf point in an automatic diagram, has `parent` set to the branch it
 *  started from and `origin` to the bifurcation it starts at (an index for bifGetBifurcation); for the others both
 *  are -1. Either pointer may be NULL. */
C_DECL_SPEC char* rrcCallConv bifGetBranchInfo(BifResultHandle r, int branch, int* parent, int* origin);

/** Branch points where switching failed, and Hopf points where orbits would not start, each with the reason. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetSwitchFailures(BifResultHandle r);

/** The number of bifurcations found, on all branches. */
C_DECL_SPEC int rrcCallConv bifGetNumBifurcations(BifResultHandle r);

/** Bifurcation k: its kind as text (bifurcata's names: "Fold", "BranchPoint", "Hopf", "NeutralSaddle" - a pair of
 *  real eigenvalues summing to zero, which looks like a Hopf point to the test function but is not a bifurcation -
 *  and those of the curves and orbits listed with bifRunCurve, bifRunCycles and bifRunCycleCurve), with the first
 *  parameter's value and the branch it lies on written to `value` and `branch` (either may be NULL). NULL on
 *  error. */
C_DECL_SPEC char* rrcCallConv bifGetBifurcation(BifResultHandle r, int k, double* value, int* branch);

/** The values of the active parameters at bifurcation k: one, or two on a curve in two parameters. */
C_DECL_SPEC RRVectorPtr rrcCallConv bifGetBifurcationParameterValues(BifResultHandle r, int k);

/** The period at bifurcation k when it lies on a periodic orbit; false (with the reason in getLastError) when it is
 *  a point of steady states. */
C_DECL_SPEC bool rrcCallConv bifGetBifurcationPeriod(BifResultHandle r, int k, double* period);

/** The state at bifurcation k, in the order of bifGetStateIds (on a periodic orbit, its state at one phase). */
C_DECL_SPEC RRVectorPtr rrcCallConv bifGetBifurcationState(BifResultHandle r, int k);

/** The classification of bifurcation k: for a Hopf point "supercritical" (a stable limit cycle is born) or
 *  "subcritical" (an unstable one: expect hysteresis), "degenerate" when its coefficient is too close to zero for a
 *  reliable sign (a Bautin point is suspected); "unknown" otherwise. */
C_DECL_SPEC char* rrcCallConv bifGetBifurcationClassification(BifResultHandle r, int k);

/** A normal-form coefficient of bifurcation k: "a" at a fold (near zero: a cusp is suspected); at a Hopf point
 *  "l1" (the first Lyapunov coefficient, Kuznetsov's normalisation), "l1MatCont" (MatCont's: l1 times omega) and
 *  "omega" (the angular frequency of the cycle born there; its period is 2 pi / omega); at codimension-2 points and
 *  on orbits the coefficients bifurcata computes (for example "c" at a cusp, "a" and "b" at a Bogdanov-Takens
 *  point, "period", "b", "c", "d" and "theta" on an orbit). False when the point has no such coefficient (getLastError lists those it has). */
C_DECL_SPEC bool rrcCallConv bifGetBifurcationCoefficient(BifResultHandle r, int k, const char* name, double* value);

/** The whole run as JSON in bifurcata's `bifurcata/1` schema (branches with every point, its eigenvalues and test
 *  functions, the bifurcations and the settings), as websim and the Delphi Bifurcata write it. */
C_DECL_SPEC char* rrcCallConv bifGetJSON(BifResultHandle r);

/** @} */

#if defined(__cplusplus)
}   /* extern "C" */
}   /* namespace rrc */
#endif

#endif
