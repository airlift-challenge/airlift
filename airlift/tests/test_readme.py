"""The Python snippets in README.md run against the current API."""
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[2] / "README.md"


def test_readme_python_snippets_run():
    if not README.exists():
        pytest.skip("README.md is only available in a source checkout")
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    assert len(blocks) == 2, "update this test when README snippets change"

    from airlift.tests.util import generate_environment

    namespace = {}
    exec(blocks[0], namespace)  # defines MyPolicy
    namespace["env"] = generate_environment(num_of_agents=2, num_of_airports=5)
    exec(blocks[1], namespace)  # runs it with run_episode
    assert namespace["result"]["status"] == "completed"
    assert namespace["result"]["policy"] == "MyPolicy"
