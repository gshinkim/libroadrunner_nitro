"""The fitting recipes (docs/python/src/recipes.md) run as written: every Python block in order, in one namespace (the
later recipes use the problem of recipe 7), in a temporary folder, with plots drawn off screen. Blocks that need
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
