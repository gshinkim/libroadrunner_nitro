"""The conservation-law ordering exemption of tests/conftest.py, for the same SBML Test Suite models run through the
C API (test_capi.test_against_libroadrunner replays test_core_vs_roadrunner's scenarios): off macOS, which species
are independent comes out differently from the macOS references, and only the keys that depend on it
(test_core_vs_roadrunner.ORDER_DEPENDENT) are excused. A test whose only mismatches are such keys is reported XFAIL.
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tests'))

ORDERING_OFF_MACOS = {'capi/tests/test_capi.py::test_against_libroadrunner[%s]' % c for c in ('00009', '00014', '00033')}


@pytest.fixture(autouse=True)
def _ordering_off_macos(request):
    if sys.platform == 'darwin' or not any(request.node.nodeid.replace('\\', '/').endswith(n.split('/', 2)[2])
                                            for n in ORDERING_OFF_MACOS):
        yield
        return
    import test_core_vs_roadrunner as T
    T.Rec.excused = request.node.excused = []
    try:
        yield
    finally:
        T.Rec.excused = None


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    rep = (yield).get_result()
    if rep.when == 'call' and rep.passed and getattr(item, 'excused', None):
        rep.outcome = 'skipped'
        rep.wasxfail = 'conservation-law ordering differs off macOS: ' + ', '.join(sorted(set(item.excused)))
