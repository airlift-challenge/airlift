"""The documented example policy runs, delivers cargo and only issues valid actions."""
import importlib.util
import warnings
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "greedy_courier.py"


@pytest.fixture(scope="module")
def example():
    if not EXAMPLE.exists():
        pytest.skip("examples/ is only available in a source checkout")
    spec = importlib.util.spec_from_file_location("greedy_courier_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("env_seed", [1, 2, 3])
def test_greedy_courier_delivers_everything(example, env_seed, capsys):
    import airlift.envs.airlift_env as airlift_env
    assert airlift_env.TEST_MODE, "TEST_MODE makes the environment warn about invalid actions"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = example.main(["--env-seed", str(env_seed), "--solution-seed", "2"])
    invalid = [w for w in caught if "Invalid action" in str(w.message) or "out of bound" in str(w.message)]
    assert not invalid, [str(w.message) for w in invalid]

    assert result["status"] == "completed"
    assert result["policy"] == "GreedyCourier"
    assert result["cargo"]["delivered"] == result["cargo"]["total"] > 0
    assert '"status": "completed"' in capsys.readouterr().out
