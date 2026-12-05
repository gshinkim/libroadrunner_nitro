/**
 * \file rrc_bode.h
 * \brief Bode plots in roadrunner_nitro: the frequency response of a model at its steady state.
 *
 * \note Provisional in 1.0: this API may still change in 1.x releases while it gains more use. The
 * libroadrunner-compatible API (rrc_api.h, rrc_utilities.h) is stable; its getFrequencyResponse-style data (phase
 * wrapped into [0, 360)) remains available from Python as getFrequencyResponse.
 *
 * Not part of libroadrunner: this header is roadrunner_nitro's own, and its function is prefixed `bode`.
 *
 * What it computes. A small sinusoidal change of an input u (a global parameter or boundary species) makes an
 * output y (a floating species concentration or a reaction rate) oscillate, once transients have died away, at the
 * same angular frequency w with amplitude |H(iw)| times the input's and shifted in phase by arg H(iw). H is the
 * transfer function of the model linearised at its steady state: H(iw) = (iwI - J)^-1 b for a species (J the
 * Jacobian, b the derivative of the rates of change with respect to u) and H = dv/du + E (iwI - J)^-1 b for a
 * reaction rate (E the elasticities). The derivatives are exact, not finite differences. The model is first taken
 * to its steady state and left there.
 *
 * Conventions (as rrc_api.h): the matrix returned is owned by the caller and freed with freeMatrix
 * (rrc_utilities.h); it is row-major. Errors: NULL, with the message in getLastError() (rrc_api.h).
 *
 * A first Bode plot:
 * ~~~{.c}
 * RRHandle rr = createRRInstance();
 * loadSBMLFromFile(rr, "model.xml");
 * int unstable;
 * RRDoubleMatrixPtr b = bodeRun(rr, "k1", "S2", 0, 0, 100, false, &unstable);   // 0, 0: default range
 * if (!b) { printf("%s\n", getLastError()); return 1; }
 * for (int i = 0; i < b->RSize; i++)
 *     printf("%g %g %g\n", b->Data[i * 4], b->Data[i * 4 + 2], b->Data[i * 4 + 3]);   // w, gain dB, phase
 * freeMatrix(b);
 * ~~~
 */
#ifndef rrc_bodeH
#define rrc_bodeH

#include "rrc_types.h"
#include "rrc_exporter.h"

#if defined(__cplusplus)
namespace rrc { extern "C" {
#endif

/** \defgroup bode Bode plots
 *  The frequency response of a model at its steady state.
 *  @{
 */

/*!
 \brief Bode data of one output's response to one input, at the steady state.
 \param rr      the RoadRunner instance (the model is taken to its steady state and left there)
 \param input   a global parameter (not set by a rule) or a boundary species
 \param output  a floating species (its concentration) or a reaction (its rate)
 \param fmin    lowest frequency; <= 0: two decades below the slowest time scale of the model (the smallest nonzero
                eigenvalue modulus of the Jacobian)
 \param fmax    highest frequency; <= 0: two decades above the fastest time scale
 \param points  number of frequencies (at least 2), spaced logarithmically from fmin to fmax
 \param hz      false: angular frequencies (rad per time unit); true: frequencies in Hz (cycles per time unit), both
                for fmin / fmax and for the first column
 \param unstable if not NULL, receives the number of eigenvalues of the Jacobian with positive real part at the
                steady state (0: stable; a Bode plot describes small oscillations about a stable steady state)
 \return a points x 4 matrix, columns: frequency, gain |H|, gain in dB (20 log10 |H|), phase in degrees (unwrapped
         along the frequencies, the first in (-180, 180]); NULL on error (getLastError)
*/
C_DECL_SPEC RRDoubleMatrixPtr rrcCallConv bodeRun(RRHandle rr, const char* input, const char* output, double fmin,
                                                  double fmax, int points, bool hz, int* unstable);

/** @} */

#if defined(__cplusplus)
} }
#endif

#endif
