"""
Add _called_from_test if running code within as test, see
https://docs.pytest.org/en/latest/example/simple.html#detect-if-running-from-within-a-pytest-run
"""

import pytest


def pytest_configure(config):
    import cwinpy

    cwinpy._called_from_test = True


def pytest_unconfigure(config):
    import cwinpy

    del cwinpy._called_from_test


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="run slow tests",
    )


def pytest_collection_modifyitems(config, items):
    if config.getoption("--run-slow"):
        return
    skip_slow = pytest.mark.skip(reason="need --run-slow option to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip_slow)
