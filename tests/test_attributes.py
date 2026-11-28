"""Model elements as attributes: r.k1 reads and r.k1 = 0.4 sets a model value, as in libroadrunner; a name that is
neither a model element nor a RoadRunner attribute is an error, so a misspelled id does not silently change
nothing."""
import pytest

import roadrunner_nitro as rn

MODEL = 'J1: $X0 -> S1; k1*X0; J2: S1 -> ; k2*S1; X0 = 10; S1 = 0; k1 = 0.5; k2 = 0.2'


def test_model_elements_as_attributes():
    r = rn.RoadRunner(rn.antimony_to_sbml(MODEL))
    assert r.k1 == 0.5 and r.S1 == 0.0
    r.k1 = 0.4
    assert r['k1'] == 0.4 and r.getValue('k1') == 0.4
    r.S1 = 3.0
    assert r.S1 == 3.0 and r.J1 == pytest.approx(4.0)
    r.steadyState()
    assert r.S1 == pytest.approx(20.0)
    assert 'k1' in dir(r)
    # RoadRunner's own properties and private state are still assignable
    r.timeCourseSelections = ['time', 'S1']
    assert r.timeCourseSelections == ['time', 'S1']


def test_misspelled_names_are_errors():
    r = rn.RoadRunner(rn.antimony_to_sbml(MODEL))
    with pytest.raises(AttributeError, match="did you mean 'k1'"):
        r.k_1 = 0.4
    assert r.k1 == 0.5 and not hasattr(r, 'k_1')
    with pytest.raises(AttributeError, match="did you mean 'k1'"):
        r.k_1
    with pytest.raises(AttributeError, match='would change nothing'):
        r.nonsense = 1
    # no model loaded: an AttributeError too (hasattr works)
    empty = rn.RoadRunner()
    with pytest.raises(AttributeError):
        empty.k1 = 1
    assert not hasattr(empty, 'k1')
