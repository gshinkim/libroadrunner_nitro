/* Bode data through the C API (rrc_bode.h): a first-order lag, S1 with input k0. Prints frequency, gain in dB and
 * phase in degrees; at the corner frequency w = k1 the gain is 3 dB below its low-frequency value and the phase -45.
 * Build: cargo build --release -p roadrunner_nitro_c_api, then
 *   (Windows, clang: clang -I capi/include capi/examples/bode.c target/release/roadrunner_nitro_c_api.dll.lib -o bode.exe,
 *   with target/release on PATH to run it; elsewhere link -lroadrunner_nitro_c_api). */
#include <stdio.h>
#include "rrc_api.h"
#include "rrc_utilities.h"
#include "rrc_bode.h"

static const char* MODEL =
    "<?xml version='1.0' encoding='UTF-8'?>"
    "<sbml xmlns='http://www.sbml.org/sbml/level3/version2/core' level='3' version='2'><model id='lag'>"
    "<listOfCompartments><compartment id='c' size='1' constant='true'/></listOfCompartments>"
    "<listOfSpecies>"
    "<species id='X' compartment='c' initialConcentration='2' hasOnlySubstanceUnits='false' boundaryCondition='true' constant='false'/>"
    "<species id='S1' compartment='c' initialConcentration='1' hasOnlySubstanceUnits='false' boundaryCondition='false' constant='false'/>"
    "</listOfSpecies>"
    "<listOfParameters><parameter id='k0' value='0.5' constant='true'/><parameter id='k1' value='0.3' constant='true'/></listOfParameters>"
    "<listOfReactions>"
    "<reaction id='J0' reversible='false'><listOfReactants><speciesReference species='X' stoichiometry='1' constant='true'/></listOfReactants>"
    "<listOfProducts><speciesReference species='S1' stoichiometry='1' constant='true'/></listOfProducts>"
    "<kineticLaw><math xmlns='http://www.w3.org/1998/Math/MathML'><apply><times/><ci>k0</ci><ci>X</ci></apply></math></kineticLaw></reaction>"
    "<reaction id='J1' reversible='false'><listOfReactants><speciesReference species='S1' stoichiometry='1' constant='true'/></listOfReactants>"
    "<kineticLaw><math xmlns='http://www.w3.org/1998/Math/MathML'><apply><times/><ci>k1</ci><ci>S1</ci></apply></math></kineticLaw></reaction>"
    "</listOfReactions></model></sbml>";

int main(void) {
    RRHandle rr = createRRInstance();
    if (!loadSBML(rr, MODEL)) { printf("load failed: %s\n", getLastError()); return 1; }
    int unstable;
    RRDoubleMatrixPtr b = bodeRun(rr, "k0", "S1", 0.003, 30.0, 9, false, &unstable);
    if (!b) { printf("bodeRun failed: %s\n", getLastError()); return 1; }
    printf("unstable eigenvalues: %d\n%12s %12s %12s\n", unstable, "w", "gain (dB)", "phase (deg)");
    for (int i = 0; i < b->RSize; i++)
        printf("%12.4g %12.4f %12.4f\n", b->Data[i * 4], b->Data[i * 4 + 2], b->Data[i * 4 + 3]);
    freeMatrix(b);
    freeRRInstance(rr);
    return 0;
}
