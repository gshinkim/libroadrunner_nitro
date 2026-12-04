"""Regression tests for integrator and event bugs found with the curated BioModels comparison
(benchmarks/biomodels_compare.py, COPASI as referee). Each test is the bug in its smallest form, checked against
the exact answer where there is one; tests/test_biomodels_regression.py checks the BioModels themselves.

All run at rtol 1e-8, atol 1e-12, the settings of the BioModels comparison.
"""
import os
import warnings

import antimony
import numpy as np
import pytest

import roadrunner_nitro as rn


def sbml_of(src):
    antimony.clearPreviousLoads()
    assert antimony.loadAntimonyString(src) >= 0, antimony.getLastError()
    return antimony.getSBMLString(antimony.getMainModuleName())


def run(src, end, points, sel, rtol=1e-8, atol=1e-12):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = rn.RoadRunner(sbml_of(src))
    r.integrator.relative_tolerance = rtol
    r.integrator.absolute_tolerance = atol
    return np.asarray(r.simulate(0, end, points, ['time'] + sel))


def test_fractional_power_at_zero():
    """d/dV V^0.2 is infinite at V = 0: once a NaN/inf in the Newton matrix made every step fail; a large finite
    stand-in then made BDF accept unconverged steps (BIOMD0000000246, VIP^0.2 from VIP = 0)."""
    y = run('species V = 0; J1: -> V; 0.3; J2: V -> ; 0.5*V^0.2', 1, 11, ['[V]'])
    # libroadrunner 2.11 (CVODE) and COPASI-tight agree on these to 8 digits
    want = [0.0, 0.0121858, 0.02024689, 0.02663421, 0.03194861, 0.03648556,
            0.04042233, 0.04387724, 0.04693477, 0.04965819, 0.0520965]
    np.testing.assert_allclose(y[:, 1], want, rtol=1e-6, atol=1e-9)


def test_tanh_past_overflow():
    """tanh(x) was built as (e^x - e^-x) / (e^x + e^-x): NaN past |x| = 709.78 (BIOMD0000000749, ld / tanh(R / ld))."""
    y = run('species x = 212; J: -> x; 0.3/tanh(x/0.3)', 10, 11, ['[x]'])
    np.testing.assert_allclose(y[:, 1], 212 + 0.3 * y[:, 0], rtol=1e-12)


def test_output_at_event_time_is_post_event():
    """An event exactly at an output time: the output reports the state after the event, as libroadrunner and
    COPASI do (root finding had placed the event 1e-11 after the output)."""
    y = run('species S = 1; J: S -> ; 0.1*S; E: at time >= 15: S = 5', 20, 21, ['[S]'])
    np.testing.assert_allclose(y[14, 1], np.exp(-1.4), rtol=1e-7)
    assert y[15, 1] == pytest.approx(5.0, rel=1e-12)
    np.testing.assert_allclose(y[20, 1], 5 * np.exp(-0.5), rtol=1e-7)


def test_equality_trigger_fires_at_output_time():
    """`time == 20` is true at one instant: it fires when an output time lands on it, as in libroadrunner (steps
    never landed on t = 20 before), and loading such a model warns to use >= instead."""
    src = 'species S = 1; J: S -> ; 0; E: at time == 20: S = S + 1'
    y = run(src, 30, 31, ['[S]'])
    assert (y[19, 1], y[20, 1], y[30, 1]) == (1.0, 2.0, 2.0)
    with pytest.warns(UserWarning, match='tests equality'):
        rn.RoadRunner(sbml_of(src))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        rn.RoadRunner(sbml_of('species S = 1; J: S -> ; 0; E: at time >= 20: S = S + 1'))


def test_short_pulse_in_rate_law():
    """A 5 ms window in a rate law was stepped over, the condition false at both ends of a step (BIOMD0000000162)."""
    y = run('species S = 0; J: -> S; piecewise(100, time > 1 && time < 1.005, 0)', 3, 4, ['[S]'])
    assert y[-1, 1] == pytest.approx(0.5, rel=1e-9)


def test_infusion_window_at_tight_atol():
    """`time >= 21` switching on an input to a state near 0: a step ending at the switch, or starting just
    before it, never passed its error test at atol 1e-12 (BIOMD0000000879)."""
    y = run('species Q = 0; J1: -> Q; piecewise(8, time >= 21 && time <= 21.125, 0); J2: Q -> ; 4*Q',
            30, 31, ['[Q]'])
    q_end = 2 * (1 - np.exp(-0.5))  # Q' = 8 - 4 Q for 0.125
    np.testing.assert_allclose(y[22, 1], q_end * np.exp(-4 * 0.875), rtol=1e-6)
    np.testing.assert_allclose(y[30, 1], q_end * np.exp(-4 * 8.875), atol=1e-12)  # ~3e-16: below atol
    assert np.all(y[:21, 1] == 0)


def test_reset_on_boundary_does_not_refire():
    """`at V < 0: V = 0` with V' < 0 at V = 0 fired again at every, ever shorter, step (BIOMD0000000711). As CVODE
    (which deactivates a root function that is exactly 0 at a restart), the trigger left on its boundary counts
    as still true: V drifts below 0 without re-firing, exactly as in libroadrunner 2.11."""
    y = run('species V = 0.001; J: V -> ; 0.001; E: at V < 0: V = 0', 5, 6, ['[V]'])
    np.testing.assert_allclose(y[:, 1], [0.001, 0.0, -0.001, -0.002, -0.003, -0.004], atol=1e-12)


def test_state_switch_in_rate_law_at_tight_atol():
    """A rate-law switch feeding a state at 0 (BIOMD0000000722, piecewise on LECs + Capillaries < L): every trial
    step across it was rejected at atol 1e-12 and steps shrank toward the switch until the run failed."""
    y = run('species L = 0, C = 0; J1: -> L; 1; J2: -> C; piecewise(0, L < 10, 1000)', 12, 13, ['[C]'])
    np.testing.assert_allclose(y[10:, 1], [0, 1000, 2000], rtol=1e-9, atol=1e-6)
    assert np.all(y[:10, 1] == 0)


def test_time_modulo_switch_at_tight_atol():
    """Light off at time % 24 = 8 with a fast-decaying state (BIOMD0000000859): failed at atol 1e-12."""
    y = run('species T = 1; k := piecewise(10, (time % 24) - 8 < 0, 0); J1: -> T; k; J2: T -> ; 50*T',
            12, 13, ['[T]'])
    np.testing.assert_allclose(y[1:9, 1], 0.2, rtol=1e-6)
    np.testing.assert_allclose(y[10:, 1], 0, atol=1e-12)


def test_failed_edit_keeps_the_loaded_model():
    """An edit whose model does not compile left no model loaded; libroadrunner 2.11 keeps its model, values and
    time (and the edited document)."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = rn.RoadRunner(sbml_of('S1 = 10; S2 = 0; k = 0.1; J1: S1 -> S2; k*S1'))
    r.simulate(0, 2, 5)
    s1 = r['S1']
    with pytest.raises(Exception):
        r.addReaction('J9', ['S1'], ['S2'], 'nosuch*S1', True)
    assert r.isModelLoaded()
    assert (r.getCurrentTime(), r['S1']) == (2.0, s1)
    np.testing.assert_allclose(r.simulate(2, 3, 3)[-1, 1], 10 * np.exp(-0.3), rtol=1e-6)

# ---------------------------------------------------------------- Python face (bindings audit)

AB = 'S1 = 10; S2 = 0; J1: S1 -> S2; k1*S1; k1 = 0.1'


def quiet(src=AB):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return rn.RoadRunner(sbml_of(src))


def test_dir_without_model():
    """dir() on an empty RoadRunner raised 'no model loaded' (getStoichiometryIds in _attr_map)."""
    r = rn.RoadRunner()
    assert 'simulate' in dir(r)
    r.load(sbml_of(AB))
    assert 'k1' in dir(r) and 'S1_amt' in dir(r)


def test_named_array_names_follow_slices():
    """A slice or transpose kept its parent's names, so res[:, 1:]['[S1]'] returned the [S2] column."""
    res = quiet().simulate(0, 10, 11)
    a = np.asarray(res)
    b = res[:, 1:]
    assert b.colnames == ['[S1]', '[S2]']
    np.testing.assert_array_equal(b['[S1]'], a[:, 1])
    assert res[:, [2, 0]].colnames == ['[S2]', 'time'] and res[:, [False, True, True]].colnames == ['[S1]', '[S2]']
    np.testing.assert_array_equal(res[:, [2, 0]]['time'], a[:, 0])
    assert res[2:5].colnames == res.colnames and res[2:5].rownames == []
    assert res[1].colnames == res.colnames and res[1]['[S2]'] == a[1, 2]
    t = res.T
    assert t.rownames == res.colnames and t.colnames == []
    np.testing.assert_array_equal(t['[S1]'], a[:, 1])
    assert res.transpose().rownames == res.colnames and np.transpose(res).rownames == res.colnames
    n = rn.NamedArray(np.arange(6.0).reshape(2, 3), ['r0', 'r1'], ['a', 'b', 'c'])
    assert (n.T.rownames, n.T.colnames) == (['a', 'b', 'c'], ['r0', 'r1'])
    assert (n[::-1, 1:].rownames, n[::-1, 1:].colnames) == (['r1', 'r0'], ['b', 'c'])
    assert n[:, 1].colnames == ['r0', 'r1'] and n[:, 1]['r1'] == 4.0
    assert n.copy().colnames == ['a', 'b', 'c'] and (n * 2).rownames == ['r0', 'r1']  # same shape: names kept
    assert n[n > 2].colnames == [] and n.reshape(3, 2).colnames == []


def test_named_array_pickle_any_dtype_and_ndim():
    """Pickling forced float and a 2-D shape: 3-D arrays failed, int and complex arrays came back as float."""
    import copy
    import pickle
    for a in [np.arange(24.0).reshape(2, 3, 4), np.arange(6).reshape(2, 3), np.array([[1 + 2j, 3j]])]:
        n = rn.NamedArray(a, colnames=['x'] * a.shape[-1])
        for b in (pickle.loads(pickle.dumps(n)), copy.copy(n), copy.deepcopy(n)):
            assert type(b) is rn.NamedArray and b.dtype == a.dtype and b.colnames == n.colnames
            np.testing.assert_array_equal(b, a)
    res = quiet().simulate(0, 1, 3)
    b = pickle.loads(pickle.dumps(res))
    assert b.colnames == res.colnames and b.dtype == float
    np.testing.assert_array_equal(b, res)


def test_engine_errors_are_runtime_errors():
    """libroadrunner raises RuntimeError for a missing model and for failed integration or steady state; the
    engine raised only ValueError. Both must catch it."""
    for f in (rn.RoadRunner().simulate, rn.RoadRunner().steadyState):
        with pytest.raises(RuntimeError):
            f()
        with pytest.raises(ValueError):
            f()
    r = quiet('S1 = 1; J1: -> S1; 1')
    with pytest.raises(RuntimeError):
        r.steadyState()
    r = quiet('S1 = 1; J1: -> S1; k*S1^2; k = 1')
    r.integrator.maximum_num_steps = 5
    with pytest.raises(RuntimeError):
        r.simulate(0, 100, 10)


def test_roadrunner_from_another_thread():
    """RoadRunner was unsendable: used from any thread but its creator it panicked (PanicException)."""
    from concurrent.futures import ThreadPoolExecutor
    def run_(x):
        x.reset()
        return np.asarray(x.simulate(0, 10, 11))
    r = quiet()
    want = run_(r)
    with ThreadPoolExecutor(2) as ex:
        np.testing.assert_array_equal(ex.submit(run_, r).result(), want)
        r2 = ex.submit(quiet).result()  # made on a worker, used and dropped here
    np.testing.assert_array_equal(run_(r2), want)
    with ThreadPoolExecutor(4) as ex:  # one RoadRunner per thread, the GIL released while they run
        for y in ex.map(run_, [quiet() for _ in range(4)]):
            np.testing.assert_array_equal(y, want)


def test_set_model_value_named_like_a_method():
    """r.plot = 7 for a parameter named plot stored a float on the instance (model unchanged, r.plot() broken);
    libroadrunner sets the model value."""
    r = quiet('plot = 2; keys = 3; S1 = 1; J1: S1 -> ; plot*S1')
    r.plot = 7
    r.keys = 9
    assert r['plot'] == 7 and r['keys'] == 9
    assert callable(r.plot) and callable(r.keys)


def test_available_time_course_symbols_as_c_api():
    """The Python list lacked the elasticity groups the C face (and libroadrunner's C API) lists."""
    r = quiet()
    g = r.getAvailableTimeCourseSymbols()
    assert [x[0] for x in g] == ['Time', 'Floating Species', 'Boundary Species', 'Floating Species (amount)',
                                 'Boundary Species (amount)', 'Global Parameters', 'Fluxes', 'Rates of Change', 'Volumes',
                                 'Elasticity Coefficients', 'Unscaled Elasticity Coefficients', 'Eigenvalues']
    assert g[9][1][0] == ('J1', ['ec(J1, S1)', 'ec(J1, S2)', 'ec(J1, k1)'])
    assert g[10][1][0][1][0] == 'uec(J1, S1)'


def test_regenerate_model_reset_as_libroadrunner():
    """regenerateModel(reset=True) called resetAll unconditionally; libroadrunner 2.11 resets (reset(), not
    resetAll: parameters kept) only if the model has not run since the last reset."""
    def run(ran, edit):
        r = quiet('J1: S1 -> S2; k*S1; S1 = 10; S2 = 0; k = 0.5')
        if ran:
            r.simulate(0, 1, 3)
        for k, v in edit.items():
            r[k] = v
        r.regenerateModel(True, True)
        return r.getCurrentTime(), round(r['S1'], 4), r['k']
    # recorded with libroadrunner 2.11.0
    assert run(False, {'k': 0.9}) == (0.0, 10.0, 0.9)
    assert run(False, {'S1': 3}) == (0.0, 10.0, 0.5)
    assert run(True, {'k': 0.9}) == (1.0, 6.0653, 0.9)
    assert run(True, {'S1': 3}) == (1.0, 3.0, 0.5)


def test_sbml_queries_read_the_document():
    """getModelName, getHasOnlySubstanceUnits & co were regexes over the text: single-quoted attributes were
    missed, and on comp models they listed the submodels' unflattened ids (libroadrunner: the flat model's)."""
    sbml = sbml_of('S1 = 1; k = 2; x := 2*k; J1: S1 -> ; k*S1')
    sbml = sbml.replace('<model ', "<model name='quoted' ", 1)
    r = rn.RoadRunner(sbml)
    assert r.getModelName() == 'quoted'
    assert r.getAssignmentRuleIds() == ('x',)
    assert r.getHasOnlySubstanceUnits('S1') is False
    with pytest.raises(ValueError, match="no species 'nope'"):
        r.getHasOnlySubstanceUnits('nope')
    case = os.path.join(os.path.dirname(__file__), 'models', 'sbml-test-suite', 'cases', 'semantic')
    f = os.path.join(case, '01181', '01181-sbml-l3v2.xml')
    if os.path.exists(f):  # recorded with libroadrunner 2.11.0
        assert rn.RoadRunner(f).getAssignmentRuleIds() == ('sub1__p80',)
        assert rn.RoadRunner(os.path.join(case, '01127', '01127-sbml-l3v2.xml')).getInitialAssignmentIds() == ('param1',)


def test_stoichiometry_ids_after_a_fast_reaction():
    """A fast reaction is no reaction of the engine, so the reactions after it are numbered one lower than in the
    SBML: getStoichiometryIds indexed the engine's reactions with the SBML's number and panicked (SBML Test Suite
    00870 to 00875, 01051 to 01053), also on any attribute lookup that reads the ids."""
    sbml = sbml_of('J1: A4 -> A2; k*A4; J2: A1 + A2 -> $A3; k*A1*A2; k = 1; A1 = 2; A2 = 3; A3 = 4; A4 = 1')
    assert 'version2/core' in sbml and 'version="2"' in sbml  # fast exists up to Level 3 Version 1
    fast = sbml.replace('version2/core', 'version1/core').replace('version="2"', 'version="1"', 1)
    fast = fast.replace('<reaction id="J1"', '<reaction id="J1" fast="true"').replace('<reaction id="J2"', '<reaction id="J2" fast="false"')
    r = rn.RoadRunner(fast)
    assert list(r.model.getReactionIds()) == ['J2']
    assert list(r._rr.getStoichiometryIds()) == ['stoich(A1, J2)']
    assert r.getFullStoichiometryMatrix().shape[1] == 1
