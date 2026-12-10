import os

import pytest
from airlift.utils import definitions

definitions.TEST_MODE = True


def pytest_addoption(parser):
    parser.addoption("--render", action="count", default=0)
    parser.addoption("--run-display", action="store_true", default=False,
                     help="run tests marked 'display' (they open a desktop window)")
    parser.addoption("--run-redis", action="store_true", default=False,
                     help="run tests marked 'redis' (remote evaluation over a Redis server)")


def pytest_configure(config):
    # Registered here as well as in pyproject.toml so that the markers are known when
    # the tests run from an installed package (pytest --pyargs airlift.tests).
    config.addinivalue_line("markers", "display: opens a desktop window; needs --run-display or AIRLIFT_RUN_DISPLAY=1")
    config.addinivalue_line("markers", "redis: remote evaluation over Redis; needs --run-redis or AIRLIFT_RUN_REDIS=1")


def pytest_collection_modifyitems(config, items):
    # Each gate opens with its command-line flag (source checkout) or its environment
    # variable. Use the variable with "pytest --pyargs airlift.tests", where pytest
    # parses options before it can load this conftest.
    gates = {
        "display": ("--run-display", "AIRLIFT_RUN_DISPLAY", "opens a desktop window"),
        "redis": ("--run-redis", "AIRLIFT_RUN_REDIS", "needs a Redis server or fakeredis"),
    }
    for marker, (option, env_var, why) in gates.items():
        if config.getoption(option) or os.environ.get(env_var, "") not in ("", "0"):
            continue
        skip = pytest.mark.skip(reason=f"{why}; pass {option} or set {env_var}=1 to run")
        for item in items:
            if marker in item.keywords:
                item.add_marker(skip)


@pytest.fixture
def render(request):
    return request.config.getoption("--render") > 0


@pytest.fixture(autouse=True)
def _run_in_tmp_path(tmp_path, monkeypatch):
    # The evaluators and some tests write result files (scores.txt, *.csv, *.pkl)
    # to the working directory; keep them out of the source tree.
    monkeypatch.chdir(tmp_path)
