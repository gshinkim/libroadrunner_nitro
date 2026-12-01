"""The fitting recipes (docs/python/src/recipes.md) run as written: every Python block in order, in one namespace (the
later recipes use the problem of recipe 9), in a temporary folder, with plots drawn off screen. Blocks that need
files the reader supplies (a PEtab problem) are skipped. Needs matplotlib and pandas (the recipes plot and make
tables)."""
import os
import re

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
