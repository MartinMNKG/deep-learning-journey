"""Root pytest configuration.

Exercise skeletons raise ``NotImplementedError("<exercise id>: <function>")``.
This hook reports such tests as *skipped* ("not started") instead of failed,
so CI stays green until an exercise is started. Any other error still fails.
Run ``pytest -rs`` to see which functions are left to write.

Strict mode: with ``DLJ_STRICT=1`` the hook is disabled and every "not started" test fails.
Use it before merging an exercise, on that exercise's tests only:
``DLJ_STRICT=1 uv run pytest exercises/01_perceptron``.
"""

import os

import pytest


def _strict() -> bool:
    return os.environ.get("DLJ_STRICT", "0") not in ("", "0", "false", "False")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (
        not _strict()
        and call.when in ("setup", "call")
        and call.excinfo is not None
        and call.excinfo.errisinstance(NotImplementedError)
    ):
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path),
            item.location[1] or 0,
            f"not started: {call.excinfo.value}",
        )
