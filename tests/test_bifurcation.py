"""roadrunner_nitro.bifurcation through Python: closed forms (the Brusselator's Hopf with l1 = -1/2, the folds of a
cubic), branch switching on AUTO's PP2, boundary species and conserved totals as parameters, the result objects,
JSON, plotting, and refusals. The numerical gate is tests/bif.rs; these check the Python layer around it."""
import json

import numpy as np
import pytest

import roadrunner_nitro as rn
from roadrunner_nitro import bifurcation

BRUSSELATOR = """
    J0: -> X; A
    J1: X -> Y; B*X
    J2: 2X + Y -> 3X; X^2*Y
    J3: X -> ; X
    A = 1; B = 1.2; X = 1; Y = 1.2
"""

SWITCH = """
    J0: $S -> x; S*(k0 + k1*x^4/(K^4 + x^4))
    J1: x -> ; k2*x
    S = 1; k0 = 0.1; k1 = 2; K = 1; k2 = 1; x = 0.1
"""

PP2 = """
    J0: -> fish;   p2*fish*(1 - fish) - fish*sharks - p1*(1 - exp(-p3*fish))
    J1: -> sharks; -sharks + p4*fish*sharks
    p1 = 0; p2 = 3; p3 = 5; p4 = 3; fish = 0; sharks = 0
"""


def rr(ant):
    return rn.RoadRunner(rn.antimony_to_sbml(ant))


def test_brusselator_hopf():
    r = rr(BRUSSELATOR)
    d = bifurcation.diagram(r, 'B', (1, 4))
    assert d.ok and len(d.bifurcations) == 1
    h = d['Hopf'][0]
    assert h is d['H'][0]
    assert h.value == pytest.approx(2, abs=1e-8)
    assert h.l1 == pytest.approx(-0.5, abs=1e-4)
    assert h.omega == pytest.approx(1, abs=1e-7)
    assert h.period == pytest.approx(2 * np.pi, abs=1e-6)
    assert h.classification == 'supercritical'
    assert h.state['X'] == pytest.approx(1, abs=1e-7) and h.state['Y'] == pytest.approx(2, abs=1e-7)
    for b in d.branches:
        assert np.all(b.stable[b.values < 1.99]) and not np.any(b.stable[b.values > 2.01])
        assert b.eigenvalues.shape == (len(b), 2)
        assert np.allclose(b['X'], 1)           # X = A on the whole curve
        assert np.allclose(b['Y'], b['B'])      # Y = B / A
    assert 'supercritical' in str(d)
    # the model's values are left as they were
    assert r.B == 1.2 and r.X == 1


def test_model_as_text_and_parameters():
    assert bifurcation.parameters(SWITCH) == ['k0', 'k1', 'K', 'k2', 'S']
    d = bifurcation.diagram(SWITCH, 'S', (0.5, 3))   # a boundary species
    assert len(d['LP']) == 2
    d = bifurcation.diagram(SWITCH, 'k2', (0.2, 3), direction='up')
    assert len(d.branches) == 1 and d.branches[0].values.min() >= 1 - 1e-12


def test_cubic_folds():
    d = bifurcation.diagram("J0: -> u; lam + (u - 2) - (u - 2)^3\n lam = -1; u = 0.7", 'lam', (-1.5, 1.5))
    x = 2 / (3 * np.sqrt(3))
    assert sorted(b.value for b in d['Fold']) == pytest.approx([-x, x], abs=1e-8)
    assert all(abs(b.coefficients['a']) > 0.1 for b in d['Fold'])


def test_pp2_switching():
    d = bifurcation.diagram(PP2, 'p1', (0, 1), switch=True, step=0.01, max_step=0.02, max_points=600)
    assert not d.switch_failures
    bp = [b.value for b in d['BP']]
    assert any(abs(v - 0.6) < 1e-8 for v in bp)
    assert any(abs(v - (2 / 3) / (1 - np.exp(-5 / 3))) < 1e-8 for v in bp)
    assert any(abs(b.value - 0.832929322234) < 1e-8 for b in d['Fold'])
    assert any(abs(b.value - 0.4) < 1e-8 for b in d['NeutralSaddle'])
    children = [b for b in d.branches if b.parent is not None]
    assert children
    for b in children:
        start = d.bifurcations[b.origin]
        assert start.kind == 'BranchPoint' and start.branch == b.parent
        assert b.values[0] == pytest.approx(start.value, abs=0.05)


def test_conserved_total():
    r = rr("J0: S1 -> S2; k1*S1\n J1: S2 -> S1; k2*S2\n k1 = 1; k2 = 3; S1 = 3; S2 = 1")
    assert '_CSUM0' in bifurcation.parameters(r)
    d = bifurcation.diagram(r, '_CSUM0', (1, 10))
    for b in d.branches:
        assert np.allclose(b['S1'] + b['S2'], b.values)
        assert np.allclose(b['S1'], 0.75 * b.values)


def test_json():
    d = bifurcation.diagram(BRUSSELATOR, 'B', (1, 4))
    j = json.loads(d.to_json())
    assert j == d.to_dict()
    assert j['schema'].startswith('bifurcata/')


def test_plot(tmp_path):
    pytest.importorskip('matplotlib')
    import matplotlib
    matplotlib.use('Agg')
    d = bifurcation.diagram(SWITCH, 'k2', (0.2, 3))
    ax = d.plot('x')
    assert ax.get_xlabel() == 'k2' and ax.get_ylabel() == 'x'
    styles = {line.get_linestyle() for line in ax.get_lines()}
    assert '-' in styles and '--' in styles          # stable and unstable parts
    ax.figure.savefig(tmp_path / 'switch.png')


def test_declined_points_are_printed():
    # the switch with S in millionths: both folds are located and then declined (the analysis is not scaled to
    # the model's units), and the printed diagram said only "0 bifurcations"
    d = bifurcation.diagram(SWITCH.replace('S*(', '1e6*S*(').replace('S = 1;', 'S = 1e-6;'), 'S', (0, 3e-6))
    assert len(d.declined) == 2 and not d['LP']
    assert str(d).count('not confirmed: LP at S = ') == 2


def test_refusals():
    with pytest.raises(ValueError, match='choose one of'):
        bifurcation.diagram(BRUSSELATOR, 'nope', (0, 1))
    with pytest.raises(ValueError, match='outside the range'):
        bifurcation.diagram(BRUSSELATOR, 'B', (2, 4))
    with pytest.raises(ValueError, match='events'):
        bifurcation.diagram("J0: -> S; k*S - S^2\n k = 1; S = 1\n E1: at time > 5: k = 2", 'k', (0, 2))
    with pytest.raises(ValueError, match='direction'):
        bifurcation.diagram(BRUSSELATOR, 'B', (1, 4), direction='sideways')
