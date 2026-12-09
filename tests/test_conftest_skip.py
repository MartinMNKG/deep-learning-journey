"""Tests for the root conftest hook: NotImplementedError => skip ("exercise not started")."""

from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

ROOT_CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"


@pytest.fixture(autouse=True)
def _not_strict_by_default(monkeypatch):
    """These tests must not depend on the caller's DLJ_STRICT (strict tests set it themselves)."""
    monkeypatch.delenv("DLJ_STRICT", raising=False)


def _setup(pytester, body: str):
    pytester.makeconftest(ROOT_CONFTEST.read_text())
    pytester.makepyfile(test_sample=body)


def test_not_implemented_is_skipped(pytester):
    _setup(
        pytester,
        """
def fit():
    raise NotImplementedError("ex01: fit")

def test_it():
    fit()
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(skipped=1)


def test_skip_reason_names_function(pytester):
    _setup(
        pytester,
        """
def fit():
    raise NotImplementedError("ex01: fit")

def test_it():
    fit()
""",
    )
    result = pytester.runpytest("-rs")
    result.stdout.fnmatch_lines(["*not started: ex01: fit*"])


def test_other_errors_still_fail(pytester):
    _setup(
        pytester,
        """
def test_it():
    raise ValueError("boom")
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)


def test_assertion_failure_still_fails(pytester):
    _setup(
        pytester,
        """
def test_it():
    assert 1 == 2
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)


def test_not_implemented_in_fixture_is_skipped(pytester):
    _setup(
        pytester,
        """
import pytest

@pytest.fixture
def model():
    raise NotImplementedError("ex01: fit")

def test_it(model):
    assert model
""",
    )
    result = pytester.runpytest("-rs")
    result.assert_outcomes(skipped=1)
    result.stdout.fnmatch_lines(["*not started: ex01: fit*"])


def test_strict_mode_turns_not_started_into_failure(pytester, monkeypatch):
    monkeypatch.setenv("DLJ_STRICT", "1")
    _setup(
        pytester,
        """
def fit():
    raise NotImplementedError("ex01: fit")

def test_it():
    fit()
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1)


def test_strict_mode_off_when_zero(pytester, monkeypatch):
    monkeypatch.setenv("DLJ_STRICT", "0")
    _setup(
        pytester,
        """
def test_it():
    raise NotImplementedError("ex01: fit")
""",
    )
    result = pytester.runpytest()
    result.assert_outcomes(skipped=1)
