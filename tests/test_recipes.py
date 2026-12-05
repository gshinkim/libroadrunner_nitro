"""The fitting recipes (docs/python/src/recipes.md) run as written: every Python block in order, in one namespace (the
later recipes use the problem of recipe 9), in a temporary folder, with plots drawn off screen. Blocks that need
files the reader supplies (a PEtab problem) are skipped. Needs matplotlib and pandas (the recipes plot and make
tables)."""
import os
import re

import numpy as np
import pytest

RECIPES = os.path.join(os.path.dirname(__file__), '..', 'docs', 'python', 'src', 'recipes.md')


def blocks():
    text = open(RECIPES, encoding='utf-8').read()
    return re.findall(r'```python\n(.*?)```', text, re.S)


def test_recipes_run(tmp_path, monkeypatch):
    pytest.importorskip('pandas')
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    ns = {}
    found = blocks()
    assert len(found) >= 20
    for i, code in enumerate(found):
        if 'from_petab(' in code:
            continue
        try:
            exec(compile(code, f'recipes.md block {i}', 'exec'), ns)
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f'recipe block {i} failed: {e!r}\n{code}') from e
        plt.close('all')
    # the fits recover what the data were made from
    assert ns['res'].best_linear['k1'] == pytest.approx(0.8, rel=0.15)
    assert ns['theta'] is not None


def test_front_page_example(tmp_path, monkeypatch):
    # the example on the Python docs' front page (docs/python/src/index.md) runs as written
    pytest.importorskip('pandas')
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    text = open(os.path.join(os.path.dirname(RECIPES), 'index.md'), encoding='utf-8').read()
    found = re.findall(r'```python\n(.*?)```', text, re.S)
    assert found
    ns = {}
    for code in found:
        exec(compile(code, 'index.md', 'exec'), ns)
    plt.close('all')
    assert set(ns['r'].values) == {'k1', 'k2'}


def test_bifurcation_recipes(tmp_path, monkeypatch):
    # the bifurcation recipes (docs/python/src/bifurcation.md) run as written, in order, in one namespace
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt

    monkeypatch.chdir(tmp_path)
    text = open(os.path.join(os.path.dirname(RECIPES), 'bifurcation.md'), encoding='utf-8').read()
    found = re.findall(r'```python\n(.*?)```', text, re.S)
    assert len(found) >= 10
    ns = {}
    for i, code in enumerate(found):
        try:
            exec(compile(code, f'bifurcation.md block {i}', 'exec'), ns)
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f'bifurcation recipe block {i} failed: {e!r}\n{code}') from e
        plt.close('all')
    # what the text says the recipes show
    assert ns['h'].value == pytest.approx(2, abs=1e-8) and ns['h'].classification == 'supercritical'
    assert (ns['lo'], ns['hi']) == pytest.approx((0.36951369, 1.2165882), abs=1e-7)
    assert ns['late'].max() - ns['late'].min() > 1         # the Brusselator oscillates past its Hopf point
    assert (tmp_path / 'switch.json').exists()
    # beyond one parameter: the cusp of the switch's folds; the Brusselator's Hopf curve B = 1 + A^2 and its orbits
    # from the Hopf point (period 2 pi there); the Morris-Lecar fold of cycles (MatCont: 0.08456948); the catalytic
    # oscillator's codimension-2 points (MatCont: CP at q2 = 1.006408, BT at 1.161199 and 1.417627, GH at 0.891319
    # and 0.924255); PP2's diagram with its orbits
    assert [b.label for b in ns['c'].bifurcations] == ['CP']
    assert all(np.allclose(b.values, 1 + b.values2 ** 2, atol=1e-7) for b in ns['hc'].branches)
    assert ns['orbits'].period[0] == pytest.approx(2 * np.pi, rel=1e-6)
    assert ns['spikes']['LPC'][0].value == pytest.approx(0.08456948, abs=5e-9)
    labels = sorted((b.label, round(b.value, 6)) for b in ns['folds'].bifurcations + ns['hopfs'].bifurcations)
    assert labels == [('BT', 1.161199), ('BT', 1.161199), ('BT', 1.417628), ('BT', 1.417628), ('CP', 1.006408),
                      ('GH', 0.891319), ('GH', 0.924255)]
    assert any(abs(b.value - 0.671593847479) < 1e-8 for b in ns['x']['Hopf'])
    assert {b.kind for b in ns['x'].branches} == {'equilibrium', 'cycle'}


def test_bode_recipes(tmp_path, monkeypatch):
    # the Bode plot recipes (docs/python/src/bode.md) run as written, in order, in one namespace
    mpl = pytest.importorskip('matplotlib')
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    monkeypatch.chdir(tmp_path)
    text = open(os.path.join(os.path.dirname(RECIPES), 'bode.md'), encoding='utf-8').read()
    ns = {}
    for i, code in enumerate(re.findall(r'```python\n(.*?)```', text, re.S)):
        try:
            exec(compile(code, f'bode.md block {i}', 'exec'), ns)
        except Exception as e:  # noqa: BLE001
            raise AssertionError(f'bode.md block {i} failed: {e!r}\n{code}') from e
        plt.close('all')
    # the simulation check says what the text says: the driven amplitude is the Bode gain times the input's
    assert ns['measured'] == pytest.approx(ns['predicted'], rel=0.01)
