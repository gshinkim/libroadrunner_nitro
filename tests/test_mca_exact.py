"""Metabolic control analysis checked against exact answers: closed forms, the summation and connectivity
theorems, and finite differences taken here with steps chosen for each value. libroadrunner's MCA is itself
finite differences (tests/test_core_vs_roadrunner.py compares with it to 1e-4 only); COPASI is the independent
reference in tests/test_mca_copasi.py.

getuEE and the elasticity matrices are exact derivatives of the rate laws; getuCC is the implicit function theorem
at the steady state (d[S]/dp = C^S dv/dp, dJ/dp = dv/dp + E d[S]/dp), so neither has a step size.
"""
import warnings

import antimony
import numpy as np
import pytest

import roadrunner_nitro as rn


def sbml_of(src):
    antimony.clearPreviousLoads()
    assert antimony.loadAntimonyString(src) >= 0, antimony.getLastError()
    return antimony.getSBMLString(antimony.getMainModuleName())


def load(src):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return rn.RoadRunner(sbml_of(src))


# ---------------------------------------------------------------- near zero (libroadrunner's finite differences fail)

UEE_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="uec_near_zero">
  <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="S1" compartment="c" initialConcentration="{s}" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
   <species id="S2" compartment="c" initialConcentration="{s}" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
   <parameter id="Vmax" value="14" constant="true"/>
   <parameter id="Km" value="0.01" constant="true"/>
  </listOfParameters>
  <listOfReactions>
   <reaction id="J" reversible="true">
    <listOfReactants><speciesReference species="S1" stoichiometry="1" constant="true"/></listOfReactants>
    <listOfProducts><speciesReference species="S2" stoichiometry="1" constant="true"/></listOfProducts>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><divide/>
     <apply><times/><ci>c</ci><apply><divide/><ci>Vmax</ci><ci>Km</ci></apply><apply><minus/><ci>S1</ci><ci>S2</ci></apply></apply>
     <apply><plus/><cn>1</cn><apply><divide/><ci>S1</ci><ci>Km</ci></apply><apply><divide/><ci>S2</ci><ci>Km</ci></apply></apply>
    </apply></math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>"""


@pytest.mark.parametrize('s', [1e-2, 1e-4, 1e-8, 3.3e-14, 0.0])
def test_uee_at_and_near_zero(s):
    """libroadrunner 2.12 returns -591.11 for 1400 at S = 0 and 3.3e-14 (its finite difference falls back to
    the step 0.02 as an absolute step, twice Km): the exact derivative has no step."""
    r = rn.RoadRunner(UEE_SBML.replace('{s}', repr(s)))
    exact = 14.0 / 0.01 / (1 + 2 * s / 0.01)
    assert r.getuEE('J', 'S1') == pytest.approx(exact, rel=1e-14)
    assert r.getValue('uec(J, S1)') == pytest.approx(exact, rel=1e-14)


UCC_NEAR_ZERO = """
J1: -> S1; k0 + Vp*p/(Kp + p)
J2: S1 -> ; Vm*S1/(Km + S1)
k0 = 0.2; Vp = 0.5; Kp = 0.01; Vm = 1; Km = 0.5; S1 = 0.1; p = {p}
"""


@pytest.mark.parametrize('p', [1.0, 1e-2, 1e-6, 1e-14, 0.0])
def test_ucc_at_and_near_zero(p):
    """d[S1]/dp and dJ/dp in closed form. A finite difference with step 0.02 * p (absolute 0.02 below 1e-12, as
    libroadrunner) reached p = -0.02, where v1 has a pole: no steady state there, so getuCC failed at p = 0."""
    k0, Vp, Kp, Vm, Km = 0.2, 0.5, 0.01, 1.0, 0.5
    r = load(UCC_NEAR_ZERO.replace('{p}', repr(p)))
    r.steadyState()
    u = k0 + Vp * p / (Kp + p)
    dv = Vp * Kp / (Kp + p) ** 2
    assert r.getuCC('S1', 'p') == pytest.approx(Km * Vm / (Vm - u) ** 2 * dv, rel=1e-10)
    assert r.getuCC('J1', 'p') == pytest.approx(dv, rel=1e-10)
    assert r.getuCC('J2', 'p') == pytest.approx(dv, rel=1e-10)


# ---------------------------------------------------------------- closed forms

def test_ucc_conserved_moiety():
    """A <-> B with A + B = T: A = k2 T / (k1 + k2); the total stays fixed as the parameter moves."""
    r = load('J1: A -> B; k1*A; J2: B -> A; k2*B; k1 = 0.3; k2 = 0.7; A = 4; B = 6')
    k1, k2, T = 0.3, 0.7, 10.0
    for cma in (False, True):
        r.conservedMoietyAnalysis = cma
        r.steadyState()
        assert r.getuCC('A', 'k1') == pytest.approx(-k2 * T / (k1 + k2) ** 2, rel=1e-12)
        assert r.getuCC('B', 'k1') == pytest.approx(k2 * T / (k1 + k2) ** 2, rel=1e-12)
        assert r.getCC('A', 'k1') == pytest.approx(-k1 / (k1 + k2), rel=1e-12)
        # the cycle's flux k1 A = k1 k2 T / (k1 + k2)
        assert r.getuCC('J1', 'k1') == pytest.approx(k2 ** 2 * T / (k1 + k2) ** 2, rel=1e-12)


def test_ucc_boundary_species_as_amount():
    """A boundary species with only substance units in a compartment of volume 2: control coefficients are per
    concentration [Xo], as for any boundary species (libroadrunner perturbs the concentration)."""
    r = load("""
    compartment c = 2
    species S1 in c
    substanceOnly species $Xo in c
    Xo = 4
    J1: $Xo -> S1; k1*Xo
    J2: S1 -> ; k2*S1*c
    k1 = 0.5; k2 = 0.25; S1 = 1
    """)
    k1, k2 = 0.5, 0.25
    r.steadyState()
    # S1 = k1 Xo / (k2 c) with Xo the amount = [Xo] c: d S1 / d[Xo] = k1 / k2
    assert r.getuCC('S1', 'Xo') == pytest.approx(k1 / k2, rel=1e-12)
    assert r.getCC('S1', 'Xo') == pytest.approx(1.0, rel=1e-12)
    assert r.getCC('J1', 'Xo') == pytest.approx(1.0, rel=1e-12)


def test_two_step_pathway_flux_control():
    """Xo -> S -> (v1 = k1 Xo - k2 S, v2 = k3 S): C^J_1 = e2 / (e2 - e1), C^J_2 = -e1 / (e2 - e1) with the
    scaled elasticities e1 = -k2 S / v1, e2 = 1."""
    r = load('J1: $Xo -> S; k1*Xo - k2*S; J2: S -> ; k3*S; Xo = 2; k1 = 1; k2 = 0.4; k3 = 0.6; S = 1')
    r.steadyState()
    S = 2 * 1 / (0.4 + 0.6)
    v = 0.6 * S
    e1, e2 = -0.4 * S / v, 1.0
    C = r.getScaledFluxControlCoefficientMatrix()
    np.testing.assert_allclose(np.asarray(C)[0], [e2 / (e2 - e1), -e1 / (e2 - e1)], rtol=1e-12)
    # response to k3: R = C^J_2 * (scaled elasticity of v2 to k3 = 1)
    assert r.getCC('J1', 'k3') == pytest.approx(-e1 / (e2 - e1), rel=1e-12)


# ---------------------------------------------------------------- theorems and finite differences

MODELS = {
    'branched': """
        J1: $Xo -> S1; Vm1*(Xo - S1/Keq1)/(1 + Xo + S1)
        J2: S1 -> S2; Vm2*S1/(Km2 + S1)
        J3: S2 -> $X1; Vm3*S2/(Km3 + S2)
        J4: S1 -> S3; Vm4*S1^h/(K4^h + S1^h)
        J5: S3 -> $X2; k5*S3
        Xo = 5; X1 = 0; X2 = 0; Vm1 = 10; Keq1 = 4; Vm2 = 3; Km2 = 0.5; Vm3 = 4; Km3 = 1
        Vm4 = 2; K4 = 1.5; h = 2; k5 = 0.8; S1 = 1; S2 = 1; S3 = 1""",
    'moiety_cycle': """
        J1: $Xo -> A; k1*Xo/(1 + P/Ki)
        J2: A -> $X1; Vm2*A*E/(Km2 + A)
        J3: E -> P; Vm3*E*A/(Km3 + E)
        J4: P -> E; Vm4*P/(Km4 + P)
        Xo = 1; X1 = 0; k1 = 2; Ki = 0.5; Vm2 = 3; Km2 = 1; Vm3 = 1; Km3 = 0.3; Vm4 = 1.2; Km4 = 0.4
        A = 1; E = 2; P = 1""",
    'compartments': """
        compartment c1 = 2, c2 = 0.5
        species S1 in c1, S2 in c2, S3 in c2
        J1: $Xo -> S1; c1*k1*Xo
        J2: S1 -> S2; kt*(S1 - S2)
        J3: S2 -> S3; c2*Vm*S2/(Km + S2)
        J4: S3 -> ; c2*k4*S3
        Xo = 3; k1 = 0.4; kt = 1.5; Vm = 10; Km = 0.7; k4 = 0.3; S1 = 1; S2 = 1; S3 = 1""",
}


def matrices(r):
    """Unscaled C^S (species x reactions), C^J, E (reactions x species, in C^S's species order), v."""
    CS = r.getUnscaledConcentrationControlCoefficientMatrix()
    CJ = r.getUnscaledFluxControlCoefficientMatrix()
    E = r.getUnscaledElasticityMatrix()
    sp, rx = list(CS.rownames), list(CS.colnames)
    E = np.asarray(E)[[list(E.rownames).index(j) for j in rx]][:, [list(E.colnames).index(s) for s in sp]]
    CJ = np.asarray(CJ)[[list(CJ.rownames).index(j) for j in rx]][:, [list(CJ.colnames).index(j) for j in rx]]
    v = np.asarray([r.getValue(j) for j in rx])
    return np.asarray(CS), CJ, E, v


@pytest.mark.parametrize('name', MODELS)
@pytest.mark.parametrize('cma', [False, True])
def test_summation_and_connectivity(name, cma):
    """At a steady state C^S v = 0 and C^J v = v (summation: the scaled rows sum to 0 and 1), C^S E C^S = -C^S
    and C^J E C^S = 0 (connectivity), C^J = I + E C^S. These hold exactly whatever the volumes and moieties."""
    r = load(MODELS[name])
    r.conservedMoietyAnalysis = cma
    r.steadyState()
    CS, CJ, E, v = matrices(r)
    tol = 1e-12 * max(1.0, np.abs(CS).max(), np.abs(CJ).max())
    np.testing.assert_allclose(CS @ v, 0, atol=tol * np.abs(v).max())
    np.testing.assert_allclose(CJ @ v, v, atol=tol * np.abs(v).max())
    np.testing.assert_allclose(CS @ E @ CS, -CS, atol=tol * max(1.0, np.abs(E).max()))
    np.testing.assert_allclose(CJ @ E @ CS, 0, atol=tol * max(1.0, np.abs(E).max()))
    np.testing.assert_allclose(CJ, np.eye(len(v)) + E @ CS, atol=tol)
    np.testing.assert_allclose(np.asarray(r.getScaledFluxControlCoefficientMatrix()).sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(np.asarray(r.getScaledConcentrationControlCoefficientMatrix()).sum(axis=1), 0, atol=1e-12)


def steady_fd(r, var, par, rel=1e-4):
    """Central difference of steady states in par (relative step rel): truncation ~rel^2, rounding ~1e-12/rel."""
    p0 = r.getValue(par)
    h = rel * abs(p0)
    out = []
    for dp in (h, -h):
        r.setValue(par, p0 + dp)
        r.steadyState()
        out.append(r.getValue(var))
    r.setValue(par, p0)
    r.steadyState()
    return (out[0] - out[1]) / (2 * h)


@pytest.mark.parametrize('name', MODELS)
def test_ucc_against_finite_differences(name):
    """getuCC against central differences of steady states; and C^S dv/dp from the matrices (the response is
    the control coefficients times the parameter elasticities)."""
    r = load(MODELS[name])
    r.steadyState()
    CS, CJ, E, v = matrices(r)
    sp = list(r.getUnscaledConcentrationControlCoefficientMatrix().rownames)
    rx = list(r.model.getReactionIds())
    for p in r.model.getGlobalParameterIds():
        dv = np.asarray([r.getuEE(j, p) for j in rx])
        for x in sp + rx:
            u = r.getuCC(x, p)
            assert u == pytest.approx(steady_fd(r, x if x in rx else '[%s]' % x, p), rel=1e-6, abs=1e-9)
            want = (CS @ dv)[sp.index(x)] if x in sp else (CJ @ dv)[rx.index(x)]
            assert u == pytest.approx(want, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize('name', MODELS)
def test_uee_against_finite_differences(name):
    """getuEE (species and parameters) against central differences of the rates."""
    r = load(MODELS[name])
    r.steadyState()
    rx = list(r.model.getReactionIds())
    for x in list(r.model.getFloatingSpeciesIds()) + list(r.model.getGlobalParameterIds()):
        key = '[%s]' % x if x in r.model.getFloatingSpeciesIds() else x
        x0 = r.getValue(key)
        h = 1e-5 * max(abs(x0), 1e-3)
        r.setValue(key, x0 + h)
        up = np.asarray([r.getValue(j) for j in rx])
        r.setValue(key, x0 - h)
        dn = np.asarray([r.getValue(j) for j in rx])
        r.setValue(key, x0)
        for j, d in zip(rx, (up - dn) / (2 * h)):
            assert r.getuEE(j, x) == pytest.approx(d, rel=1e-7, abs=1e-9)


# ---------------------------------------------------------------- the cache behind getCC

def test_cc_cache_follows_changes():
    """getCC keeps the steady state and its factored Jacobian between calls; any change of a value or a solver
    setting must give the answer a fresh model gives. getCC leaves the model where it was."""
    src = MODELS['branched']
    r = load(src)
    before = np.asarray(r.model.getFloatingSpeciesConcentrations()).copy()
    first = {(x, p): r.getCC(x, p) for x in ('S1', 'J2', 'S3') for p in ('Vm2', 'k5', 'Xo')}
    np.testing.assert_array_equal(r.model.getFloatingSpeciesConcentrations(), before)  # not moved to the steady state
    again = {(x, p): r.getCC(x, p) for x, p in first}
    assert again == first
    r.setValue('Vm2', 4.0)
    fresh = load(src)
    fresh.setValue('Vm2', 4.0)
    for x, p in first:
        assert r.getCC(x, p) == fresh.getCC(x, p)
    assert r.getCC('S1', 'Vm2') != first[('S1', 'Vm2')]
    r.setValue('[S2]', 3.0)  # another starting state: the same steady state
    assert r.getCC('S1', 'k5') == pytest.approx(fresh.getCC('S1', 'k5'), rel=1e-12)
    r.steadyStateSolver.relative_tolerance = 1e-14  # a solver setting: solved again, same steady state
    assert r.getCC('S1', 'k5') == pytest.approx(fresh.getCC('S1', 'k5'), rel=1e-12)
