/**
 * \file rrc_bif.h
 * \brief Bifurcation analysis in roadrunner_nitro: how a model's steady states change as one parameter varies.
 *
 * \note Provisional in 1.0: this API may still change in 1.x releases while it gains more use. The
 * libroadrunner-compatible API (rrc_api.h, rrc_utilities.h) is stable.
 *
 * Not part of libroadrunner: this header is roadrunner_nitro's own, and every function here is prefixed `bif` so it
 * never clashes with libroadrunner's names.
 *
 * What it does: from the steady state at a model's current values, the curve of steady states is followed in one
 * parameter by pseudo-arclength continuation (so it is traced round folds) in both directions until it leaves the
 * range. Every point gets its stability (the number of eigenvalues of the Jacobian with positive real part). Along
 * the way folds (limit points, saddle-nodes), branch points and Hopf points are located (to about eight significant
 * figures) and classified: the fold coefficient a, and for a Hopf point the first Lyapunov coefficient l1, which
 * says whether it is supercritical (a stable limit cycle is born) or subcritical (an unstable one). Optionally the
 * other branch through each branch point is followed too ("switch"). The methods are those of bifurcata
 * (https://github.com/sys-bio/bifurcata-rs), run on the model's exact Jacobian.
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
typedef void* BifResultHandle;   /*!< the result of bifRun */

/** \defgroup bif_run Running an analysis
 *  Choose the parameter and settings, and run.
 *  @{ */

/** The ids of the parameters a bifurcation analysis of the model loaded in `rr` can vary: global parameters (not
 *  set by rules), boundary species, and conserved moiety totals `_CSUMk`. NULL on error. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetParameterIds(RRHandle rr);

/** Default settings: both directions, no branch switching, at most 1000 points per branch, steps scaled to the
 *  range, bifurcations detected and classified. */
C_DECL_SPEC BifOptionsHandle rrcCallConv bifCreateOptions(void);

/** Change a setting:
 *  - "direction": 0 both ways from the current value (default), 1 increasing the parameter only, -1 decreasing it.
 *  - "switch": 1 to follow, at each branch point, the other branch through it (both ways); 0 not to (default).
 *  - "maxPoints": points per branch at most (default 1000).
 *  - "initialStep", "maxStep", "minStep": arclength steps, measured in the parameter and the independent states
 *    together. By default the first step is max(0.01, width / 1000) and the largest max(0.1, width / 100), where
 *    width = upper - lower; a smaller "maxStep" gives a finer curve.
 *  - "normalForms": 1 to compute the normal-form coefficients and classify the points found (default), 0 not to.
 *  - "detect": 1 to detect bifurcations (default), 0 to follow the curve only.
 *  False (and getLastError) for an unknown name or a value out of range. */
C_DECL_SPEC bool rrcCallConv bifSetOption(BifOptionsHandle o, const char* name, double value);

/** Free settings. */
C_DECL_SPEC bool rrcCallConv bifFreeOptions(BifOptionsHandle o);

/** Follow the steady states of the model loaded in `rr` as `parameter` varies over [lower, upper], from the steady
 *  state at the model's current values; the parameter's current value must lie in the range. `o` may be NULL for
 *  the defaults. The model's values are left unchanged. NULL on error (an unknown parameter, the current value
 *  outside the range, no steady state found, an unsupported model).
 *
 *  The start is the steady state the steady-state solver finds from the current values. In a model with several
 *  steady states it may not be the one wanted: simulate first (or set values near the one wanted).
 *
 *  A run that reaches the bounds of the range is a normal end (bifGetExitCode 1); one where the continuation
 *  failed returns a result too, with exit code 2 and the reason in bifGetMessage. */
C_DECL_SPEC BifResultHandle rrcCallConv bifRun(RRHandle rr, const char* parameter, double lower, double upper, BifOptionsHandle o);

/** Free a result. */
C_DECL_SPEC bool rrcCallConv bifFreeResult(BifResultHandle r);

/** @} */

/** \defgroup bif_result Results
 *  The branches of steady states and the bifurcations found on them.
 *  @{ */

/** How the run ended: 0 finished, 1 stopped at a bound of the range (the normal end), 2 the continuation failed
 *  (see bifGetMessage); -1 on error. */
C_DECL_SPEC int rrcCallConv bifGetExitCode(BifResultHandle r);

/** A one-line description of how the run ended. */
C_DECL_SPEC char* rrcCallConv bifGetMessage(BifResultHandle r);

/** The ids of the model's states (floating species, then variables with rate rules): the columns of bifGetBranch
 *  after the parameter, and the entries of bifGetBifurcationState. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetStateIds(BifResultHandle r);

/** The number of branches: one per direction from the start, plus two per branch point switched at. */
C_DECL_SPEC int rrcCallConv bifGetNumBranches(BifResultHandle r);

/** The points of a branch, one per row: column 0 the parameter, then every state (bifGetStateIds), and last the
 *  number of eigenvalues with positive real part (0: stable). The last point of a branch that reached the end of
 *  the range is the first past the bound. */
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv bifGetBranch(BifResultHandle r, int branch);

/** How a branch ended ("parameterBound", "maxPoints", "stepTooSmall", "correctorFailed", ...), as text. A branch
 *  found by switching has `parent` set to the branch it was switched from and `origin` to the branch point it
 *  starts at (an index for bifGetBifurcation); for the others both are -1. Either pointer may be NULL. */
C_DECL_SPEC char* rrcCallConv bifGetBranchInfo(BifResultHandle r, int branch, int* parent, int* origin);

/** Branch points where switching failed, each with the reason. */
C_DECL_SPEC RRStringArrayPtr rrcCallConv bifGetSwitchFailures(BifResultHandle r);

/** The number of bifurcations found, on all branches. */
C_DECL_SPEC int rrcCallConv bifGetNumBifurcations(BifResultHandle r);

/** Bifurcation k: its kind as text ("Fold", "BranchPoint", "Hopf", or "NeutralSaddle": a pair of real eigenvalues
 *  summing to zero, which looks like a Hopf point to the test function but is not a bifurcation), with the parameter
 *  value and the branch it lies on written to `value` and `branch` (either may be NULL). NULL on error. */
C_DECL_SPEC char* rrcCallConv bifGetBifurcation(BifResultHandle r, int k, double* value, int* branch);

/** The steady state at bifurcation k, in the order of bifGetStateIds. */
C_DECL_SPEC RRVectorPtr rrcCallConv bifGetBifurcationState(BifResultHandle r, int k);

/** The classification of bifurcation k: for a Hopf point "supercritical" (a stable limit cycle is born) or
 *  "subcritical" (an unstable one: expect hysteresis), "degenerate" when its coefficient is too close to zero for a
 *  reliable sign (a Bautin point is suspected); "unknown" otherwise. */
C_DECL_SPEC char* rrcCallConv bifGetBifurcationClassification(BifResultHandle r, int k);

/** A normal-form coefficient of bifurcation k: "a" at a fold (near zero: a cusp is suspected); at a Hopf point
 *  "l1" (the first Lyapunov coefficient, Kuznetsov's normalisation), "l1MatCont" (MatCont's: l1 times omega) and
 *  "omega" (the angular frequency of the cycle born there; its period is 2 pi / omega). False when the point has
 *  no such coefficient (getLastError lists those it has). */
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
