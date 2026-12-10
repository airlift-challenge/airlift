"""Headless runner and demo CLI: completion semantics, determinism and output."""
import json

import pytest
from click.testing import CliRunner

from airlift.cli import demo, EXIT_INCOMPLETE
from airlift.envs.events.event_interval_generator import EventIntervalGenerator
from airlift.envs.generators.cargo_generators import DynamicCargoGenerator, StaticCargoGenerator
from airlift.runner import run_episode, COMPLETED, TRUNCATED, STEP_LIMIT, RESULT_SCHEMA_VERSION
from airlift.solutions.baselines import RandomAgent, ShortestPath
from airlift.tests.util import generate_environment


def small_env(max_cycles=2000):
    return generate_environment(
        num_of_agents=2, num_of_airports=6, processing_time=2, poisson_lambda=0.2,
        malfunction_generator=EventIntervalGenerator(min_duration=2, max_duration=5),
        cargo_generator=DynamicCargoGenerator(cargo_creation_rate=1 / 30, max_cargo_to_create=3,
                                              num_initial_tasks=4, soft_deadline_multiplier=20,
                                              hard_deadline_multiplier=40),
        max_cycles=max_cycles)


def cli_runner():
    # click < 8.2 mixes stderr into stdout unless asked not to; 8.2 removed the option.
    try:
        return CliRunner(mix_stderr=False)
    except TypeError:
        return CliRunner()


def without_timing(result):
    return {k: v for k, v in result.items() if k != "timing"}


def test_completed_episode_result():
    env = small_env()
    result = run_episode(env, ShortestPath(), env_seed=1, solution_seed=2)
    assert result["schema_version"] == RESULT_SCHEMA_VERSION
    assert result["status"] == COMPLETED
    assert result["episode_done"] is True
    assert result["steps"] == result["elapsed_steps"] < result["max_cycles"]
    cargo = result["cargo"]
    assert cargo["total"] == 7 == result["metrics"]["total_cargo_generated"]
    assert cargo["pending"] == 0
    assert cargo["delivered"] + cargo["missed"] == cargo["total"]
    assert cargo["delivered_on_time"] + cargo["delivered_late"] == cargo["delivered"]
    assert cargo["missed"] == result["metrics"]["missed_deliveries"]
    assert result["seeds"] == {"env": 1, "solution": 2}
    assert result["policy"] == "ShortestPath"
    # Plain JSON round trip, without numpy types or NaN.
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_truncated_episode_result():
    # A random policy cannot finish in 30 steps; the environment's own limit ends it.
    result = run_episode(small_env(max_cycles=30), RandomAgent(), env_seed=1, solution_seed=2)
    assert result["status"] == TRUNCATED
    assert result["episode_done"] is True
    assert result["steps"] == 30 == result["max_cycles"]


def test_step_limit_result():
    result = run_episode(small_env(), ShortestPath(), env_seed=1, solution_seed=2, max_steps=10)
    assert result["status"] == STEP_LIMIT
    assert result["episode_done"] is False
    assert result["steps"] == 10 == result["elapsed_steps"]
    assert result["cargo"]["pending"] > 0


def test_zero_step_budget():
    result = run_episode(small_env(), ShortestPath(), env_seed=1, solution_seed=2, max_steps=0)
    assert result["status"] == STEP_LIMIT
    assert result["steps"] == 0


def test_step_limit_prefix_matches_full_run():
    full = run_episode(small_env(), ShortestPath(), env_seed=3, solution_seed=4)
    assert full["status"] == COMPLETED
    exact = run_episode(small_env(), ShortestPath(), env_seed=3, solution_seed=4, max_steps=full["steps"])
    # Finishing exactly on the budget still counts as completed.
    assert exact["status"] == COMPLETED
    assert without_timing(exact)["metrics"] == full["metrics"]


def test_same_seeds_same_result():
    first = run_episode(small_env(), RandomAgent(), env_seed=5, solution_seed=6)
    second = run_episode(small_env(), RandomAgent(), env_seed=5, solution_seed=6)
    assert without_timing(first) == without_timing(second)

    other = run_episode(small_env(), RandomAgent(), env_seed=5, solution_seed=7)
    assert without_timing(other) != without_timing(first)


def test_negative_step_budget_rejected():
    with pytest.raises(ValueError):
        run_episode(small_env(), ShortestPath(), env_seed=1, max_steps=-1)


def test_pickup_only_counts_as_completed():
    env = generate_environment(num_of_agents=1, num_of_airports=4, cargo_generator=StaticCargoGenerator(1))
    env.pickuponly = True
    result = run_episode(env, ShortestPath(), env_seed=1, solution_seed=1)
    assert result["status"] == COMPLETED


# The CLI runs the full demo scenario (30 airports, Perlin map); keep runs bounded.

def test_cli_headless_json_on_stdout():
    result = cli_runner().invoke(demo, ["--headless", "--max-steps", "25"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)  # stdout holds only the JSON document
    assert data["status"] == STEP_LIMIT
    assert data["steps"] == 25
    assert data["seeds"] == {"env": 325, "solution": 4594454}
    assert data["policy"] == "ShortestPath"
    assert "status=step_limit" in result.stderr


def test_cli_output_file_and_require_complete(tmp_path):
    out = tmp_path / "result.json"
    result = cli_runner().invoke(demo, ["--headless", "--max-steps", "5", "--policy", "random",
                                       "--env-seed", "9", "--solution-seed", "10",
                                       "--output", str(out), "--require-complete"])
    assert result.exit_code == EXIT_INCOMPLETE
    assert result.stdout == ""
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["status"] == STEP_LIMIT
    assert data["policy"] == "RandomAgent"
    assert data["seeds"] == {"env": 9, "solution": 10}


def test_cli_full_demo_completes():
    result = cli_runner().invoke(demo, ["--headless", "--require-complete"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["status"] == COMPLETED
    assert data["cargo"] == {"total": 50, "delivered": 50, "delivered_on_time": 50, "delivered_late": 0,
                             "missed": 0, "pending": 0}
    assert data["steps"] == 3606


@pytest.mark.display
def test_visual_demo_bounded():
    result = cli_runner().invoke(demo, ["--max-steps", "15", "--frame_pause_time", "0"])
    assert result.exit_code == 0, result.output
    assert "status=step_limit steps=15" in result.stderr


@pytest.mark.display
def test_closing_window_stops_run():
    env = small_env()
    env.reset(seed=1)
    env.render()
    env.renderer.window.dispatch_event("on_close")  # what clicking the close button does
    try:
        result = run_episode(env, ShortestPath(), env_seed=1, solution_seed=2, render=True)
    finally:
        env.close()
    assert result["status"] == "window_closed"
    assert result["steps"] == 1
    assert not env.renderer.is_window_open()
