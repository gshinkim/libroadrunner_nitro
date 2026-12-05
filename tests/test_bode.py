"""Bode data (RoadRunner.bode) against closed forms: a first-order lag (species and fluxes), a second-order system
with a resonance peak, three lags in series (phase unwrapped past -180 to -270), the default frequency range, Hz,
the warning at an unstable steady state, bad names."""
import warnings

import antimony
import numpy as np
import pytest

import roadrunner_nitro as rn


def load(src):
    antimony.clearPreviousLoads()
    assert antimony.loadAntimonyString(src) >= 0, antimony.getLastError()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return rn.RoadRunner(antimony.getSBMLString(antimony.getMainModuleName()))


LAG = 'J0: $X -> S1; k0*X; J1: S1 -> ; k1*S1; X = 2; k0 = 0.5; k1 = 0.3; S1 = 1'


def test_first_order_lag():
    """dS1/dt = k0 X - k1 S1, input k0: H = X / (iw + k1); J1 = k1 S1: k1 X / (iw + k1); J0 = k0 X: X."""
    r = load(LAG)
    b = r.bode('k0', ['S1', 'J1', 'J0'], fmin=1e-3, fmax=1e2, points=101)
    w = b.frequency
    np.testing.assert_allclose(w, np.logspace(-3, 2, 101), rtol=1e-12)
    h = 2 / (1j * w + 0.3)
    np.testing.assert_allclose(b.magnitude_of('S1'), abs(h), rtol=1e-12)
    np.testing.assert_allclose(b.phase_of('S1'), np.degrees(np.angle(h)), atol=1e-10)
    np.testing.assert_allclose(b.magnitude_db_of('S1'), 20 * np.log10(abs(h)), rtol=1e-12)
    np.testing.assert_allclose(b.magnitude_of('J1'), abs(0.3 * h), rtol=1e-12)
    np.testing.assert_allclose(b.phase_of('J1'), np.degrees(np.angle(h)), atol=1e-10)
    np.testing.assert_allclose(b.magnitude_of('J0'), 2.0, rtol=1e-12)
    np.testing.assert_allclose(b.phase_of('J0'), 0.0, atol=1e-12)
    # the corner frequency: -3 dB and -45 degrees at w = k1
    c = load(LAG).bode('k0', 'S1', fmin=0.3, fmax=3, points=2)
    assert c.magnitude_db_of()[0] == pytest.approx(20 * np.log10(2 / 0.3) - 10 * np.log10(2), abs=1e-10)
    assert c.phase_of()[0] == pytest.approx(-45.0, abs=1e-10)
    assert b.unstable == 0


def test_second_order_resonance():
    """x2'' + 2 z wn x2' + wn^2 x2 = u: H = 1 / (wn^2 - w^2 + 2i z wn w); peak at wn sqrt(1 - 2 z^2), phase 0 -> -180."""
    z, wn = 0.1, 2.0
    r = load('R1: -> x1; u - 2*z*wn*x1 - wn^2*x2; R2: -> x2; x1; u = 1; z = %g; wn = %g; x1 = 0; x2 = 0' % (z, wn))
    b = r.bode('u', 'x2', fmin=1e-2, fmax=1e2, points=401)
    w = b.frequency
    h = 1 / (wn ** 2 - w ** 2 + 2j * z * wn * w)
    np.testing.assert_allclose(b.magnitude_of(), abs(h), rtol=1e-10)
    np.testing.assert_allclose(b.phase_of(), np.degrees(np.unwrap(np.angle(h))), atol=1e-8)
    assert b.phase_of()[-1] == pytest.approx(-180, abs=0.6)  # continuous through -90 at wn, towards -180
    k = np.argmax(b.magnitude_of())  # the peak on the grid (points 2.3% apart) and the analytic one
    assert k == np.argmax(abs(h))
    assert w[k] == pytest.approx(wn * np.sqrt(1 - 2 * z ** 2), rel=0.03)
    assert b.magnitude_of()[k] == pytest.approx(1 / (wn ** 2 * 2 * z * np.sqrt(1 - z ** 2)), rel=1e-2)


def test_three_lags_phase_unwrapped_to_minus_270():
    """Three first-order lags in series: the phase falls continuously from 0 to -270 (no jump at -180)."""
    r = load('J0: $X -> S1; k0*X; J1: S1 -> S2; a*S1; J2: S2 -> S3; b*S2; J3: S3 -> ; c*S3; '
             'X = 1; k0 = 1; a = 1; b = 2; c = 3; S1 = 0; S2 = 0; S3 = 0')
    bd = r.bode('k0', 'S3', fmin=1e-3, fmax=1e3, points=301)
    w = bd.frequency
    h = 1 * 1 * 2 / ((1j * w + 1) * (1j * w + 2) * (1j * w + 3))
    np.testing.assert_allclose(bd.magnitude_of(), abs(h), rtol=1e-10)
    np.testing.assert_allclose(bd.phase_of(), np.degrees(np.unwrap(np.angle(h))), atol=1e-8)
    assert np.all(np.diff(bd.phase_of()) < 0) and bd.phase_of()[-1] < -260


def test_default_range_and_hz():
    """Default range: two decades below and above the Jacobian's time scales; hz=True: the same response in Hz."""
    r = load('J0: $X -> S1; k0*X; J1: S1 -> S2; a*S1; J2: S2 -> ; b*S2; X = 1; k0 = 1; a = 0.5; b = 40; S1 = 0; S2 = 0')
    b = r.bode('k0', 'S2')
    assert len(b.frequency) == 200
    assert b.frequency[0] == pytest.approx(0.005, rel=1e-10) and b.frequency[-1] == pytest.approx(4000, rel=1e-10)
    f = r.bode('k0', 'S2', fmin=0.01, fmax=10, points=50, hz=True)
    a = r.bode('k0', 'S2', fmin=2 * np.pi * 0.01, fmax=2 * np.pi * 10, points=50)
    np.testing.assert_allclose(f.frequency * 2 * np.pi, a.frequency, rtol=1e-12)
    np.testing.assert_allclose(f.magnitude, a.magnitude, rtol=1e-12)
    np.testing.assert_allclose(f.phase, a.phase, atol=1e-10)


def test_unstable_steady_state_warns():
    """Brusselator with B > 1 + A^2: the steady state is an unstable focus; the data come with a warning."""
    r = load('J0: -> X; A; J1: X -> Y; B*X; J2: 2X + Y -> 3X; X^2*Y; J3: X -> ; X; A = 1; B = 3; X = 1; Y = 3')
    with pytest.warns(UserWarning, match='unstable'):
        b = r.bode('A', 'X', points=20)
    assert b.unstable == 2


def test_bad_names():
    r = load(LAG)
    with pytest.raises(Exception, match='not a global parameter or boundary species'):
        r.bode('S1', 'S1')
    with pytest.raises(Exception, match='not a floating species or reaction'):
        r.bode('k0', 'nope')
    with pytest.raises(ValueError, match='not an output'):
        r.bode('k0', 'S1').phase_of('J1')
