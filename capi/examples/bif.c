/* Bifurcation analysis with roadrunner_nitro's C API (rrc_bif.h), from C. Exits 1 if the Hopf point of the
 * Brusselator is not where theory puts it, so it doubles as an end-to-end test of the library.
 * Build and run from the repository folder:
 *
 *   cargo build --release -p roadrunner_nitro_c_api
 *   cc -I capi/include capi/examples/bif.c -L target/release -lroadrunner_nitro_c_api -lm \
 *      -Wl,-rpath,$PWD/target/release -o bif && ./bif
 *   (Windows, clang: clang -I capi/include capi/examples/bif.c target/release/roadrunner_nitro_c_api.dll.lib -o bif.exe,
 *    then run with target/release on PATH)
 *
 * The model, the Brusselator: dX/dt = A - (B + 1) X + X^2 Y, dY/dt = B X - X^2 Y. Its steady state is X = A,
 * Y = B / A, stable for B < 1 + A^2 and unstable above: a supercritical Hopf point at B = 1 + A^2 (= 2 for A = 1)
 * with omega = A and first Lyapunov coefficient l1 = -1/2.
 */
#include <math.h>
#include <stdio.h>
#include "rrc_api.h"
#include "rrc_bif.h"

static const double PI = 3.14159265358979323846;

#define CI(x) "<ci>" x "</ci>"
#define REACTION(id, reactants, products, math) \
    "<reaction id='" id "' reversible='false'>" reactants products \
    "<kineticLaw><math xmlns='http://www.w3.org/1998/Math/MathML'>" math "</math></kineticLaw></reaction>"
#define SREF(s, n) "<speciesReference species='" s "' stoichiometry='" n "' constant='true'/>"

static const char *MODEL =
    "<?xml version='1.0' encoding='UTF-8'?>"
    "<sbml xmlns='http://www.sbml.org/sbml/level3/version2/core' level='3' version='2'><model id='brusselator'>"
    "<listOfCompartments><compartment id='c' size='1' constant='true'/></listOfCompartments>"
    "<listOfSpecies>"
    "<species id='X' compartment='c' initialConcentration='1' hasOnlySubstanceUnits='false' boundaryCondition='false' constant='false'/>"
    "<species id='Y' compartment='c' initialConcentration='1.2' hasOnlySubstanceUnits='false' boundaryCondition='false' constant='false'/>"
    "</listOfSpecies>"
    "<listOfParameters><parameter id='A' value='1' constant='true'/><parameter id='B' value='1.2' constant='true'/></listOfParameters>"
    "<listOfReactions>"
    REACTION("J0", "", "<listOfProducts>" SREF("X", "1") "</listOfProducts>", CI("A"))
    REACTION("J1", "<listOfReactants>" SREF("X", "1") "</listOfReactants>", "<listOfProducts>" SREF("Y", "1") "</listOfProducts>",
             "<apply><times/>" CI("B") CI("X") "</apply>")
    REACTION("J2", "<listOfReactants>" SREF("X", "2") SREF("Y", "1") "</listOfReactants>", "<listOfProducts>" SREF("X", "3") "</listOfProducts>",
             "<apply><times/>" CI("X") CI("X") CI("Y") "</apply>")
    REACTION("J3", "<listOfReactants>" SREF("X", "1") "</listOfReactants>", "", CI("X"))
    "</listOfReactions></model></sbml>";

static int fail(const char *what) {
    fprintf(stderr, "%s failed: %s\n", what, getLastError());
    return 1;
}

int main(void) {
    RRHandle rr = createRRInstance();
    if (!loadSBML(rr, MODEL)) return fail("loadSBML");

    RRStringArrayPtr ids = bifGetParameterIds(rr);
    printf("parameters that can be varied:");
    for (int i = 0; i < ids->Count; i++) printf(" %s", ids->String[i]);
    printf("\n");
    freeStringArray(ids);

    /* B from 1 to 4, starting at its current value 1.2; finer steps than the default for a smoother table */
    BifOptionsHandle o = bifCreateOptions();
    if (!bifSetOption(o, "maxStep", 0.05)) return fail("bifSetOption");
    BifResultHandle r = bifRun(rr, "B", 1.0, 4.0, o);
    if (!r) return fail("bifRun");
    char *msg = bifGetMessage(r);
    printf("run: %s (exit code %d)\n", msg, bifGetExitCode(r));
    freeText(msg);

    /* the bifurcations found */
    int ok = 0;
    for (int k = 0; k < bifGetNumBifurcations(r); k++) {
        double value, l1 = NAN, omega = NAN;
        int branch;
        char *kind = bifGetBifurcation(r, k, &value, &branch);
        char *cls = bifGetBifurcationClassification(r, k);
        RRVectorPtr state = bifGetBifurcationState(r, k);
        printf("%s at B = %.10f (X = %g, Y = %g), %s", kind, value, state->Data[0], state->Data[1], cls);
        if (bifGetBifurcationCoefficient(r, k, "l1", &l1) && bifGetBifurcationCoefficient(r, k, "omega", &omega))
            printf(": l1 = %.6f, omega = %.6f, period %.4f", l1, omega, 2 * PI / omega);
        printf("\n");
        ok = fabs(value - 2.0) < 1e-8 && fabs(l1 + 0.5) < 1e-4 && fabs(omega - 1.0) < 1e-7;
        freeVector(state); freeText(cls); freeText(kind);
    }

    /* the branches: parameter, X, Y and the number of unstable directions at every tenth point */
    RRStringArrayPtr states = bifGetStateIds(r);
    for (int b = 0; b < bifGetNumBranches(r); b++) {
        int parent, origin;
        char *end = bifGetBranchInfo(r, b, &parent, &origin);
        RRDoubleMatrixPtr m = bifGetBranch(r, b);
        printf("branch %d: %d points, ended at %s\n   %10s %10s %10s  unstable\n", b, m->RSize, end, "B",
               states->String[0], states->String[1]);
        for (int p = 0; p < m->RSize; p += 10) {
            const double *row = m->Data + p * m->CSize;
            printf("   %10.4f %10.4f %10.4f  %d\n", row[0], row[1], row[2], (int)row[m->CSize - 1]);
        }
        freeMatrix(m); freeText(end);
    }
    freeStringArray(states);

    bifFreeResult(r);
    bifFreeOptions(o);
    freeRRInstance(rr);
    if (!ok) { fprintf(stderr, "the Hopf point is not at B = 2 with l1 = -1/2\n"); return 1; }
    printf("OK\n");
    return 0;
}
