import copy
import json
import math

import pytest
from click.testing import CliRunner

from airlift.benchmark import config as config_module
from airlift.benchmark import scenarios as scenarios_module
from airlift.benchmark.cli import EXIT_EPISODE_ERRORS, benchmark
from airlift.benchmark.config import ConfigError, bundled_config_names, load_config, parse_config
from airlift.benchmark.core import deterministic_view, describe, run_benchmark
from airlift.benchmark.report import render_markdown
from airlift.solutions import Solution

SCENARIOS = ["ordinary", "tight-deadlines", "congestion", "disruptions", "dynamic-cargo"]

# Exactly the world parameters in which each scenario differs from "ordinary".
DOCUMENTED_DIFFERENCES = {
    "ordinary": set(),
    "tight-deadlines": {"cargo.soft_deadline_multiplier", "cargo.hard_deadline_multiplier"},
    "congestion": {"airports.processing_time", "airports.working_capacity", "planes"},
    "disruptions": {"routes.disruption"},
    "dynamic-cargo": {"cargo.initial", "cargo.dynamic"},
}


def tiny_config(**changes):
    config, _, _ = load_config("smoke")
    config = copy.deepcopy(config)
    scenario = copy.deepcopy(config["scenarios"][0])
    scenario["world"]["max_cycles"] = 400
    scenario["world"]["cargo"]["initial"] = 6
    config.update({"name": "tiny", "seeds": [{"env": 3, "policy": 4}, {"env": 5, "policy": 6}],
                   "scenarios": [scenario], "max_steps": None})
    config.update(changes)
    return config


# ---------------------------------------------------------------- bundled configurations

def test_bundled_configurations_share_one_scenario_suite():
    assert {"smoke", "development", "heldout"} <= set(bundled_config_names())
    loaded = {name: load_config(name)[0] for name in ("smoke", "development", "heldout")}
    assert [s["name"] for s in loaded["development"]["scenarios"]] == SCENARIOS
    for name in ("smoke", "heldout"):
        assert loaded[name]["scenarios"] == loaded["development"]["scenarios"]
    assert loaded["development"]["max_steps"] is None
    assert loaded["heldout"]["seed_set"] == "heldout"
    assert len(loaded["development"]["seeds"]) >= 5


def test_seed_sets_are_disjoint():
    seeds = {name: load_config(name)[0]["seeds"] for name in ("smoke", "development", "heldout")}
    for kind in ("env", "policy"):
        sets = {name: {pair[kind] for pair in pairs} for name, pairs in seeds.items()}
        assert not sets["development"] & sets["heldout"]
        assert not sets["smoke"] & sets["heldout"]


def _leaf_differences(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict) and set(a) == set(b):
        out = set()
        for key in a:
            out |= _leaf_differences(a[key], b[key], f"{prefix}{key}.")
        return out
    return set() if a == b else {prefix.rstrip(".")}


def test_scenarios_differ_from_ordinary_only_where_documented():
    scenarios = {s["name"]: s for s in load_config("development")[0]["scenarios"]}
    ordinary = scenarios["ordinary"]["world"]
    for name, expected in DOCUMENTED_DIFFERENCES.items():
        assert _leaf_differences(scenarios[name]["world"], ordinary) == expected, name


# ---------------------------------------------------------------- validation

def _mutations():
    def setter(path, value):
        def apply(config):
            node = config
            keys = path.split(".")
            for key in keys[:-1]:
                node = node[int(key)] if key.isdigit() else node[key]
            node[keys[-1]] = value
        return apply

    def deleter(path):
        def apply(config):
            node = config
            keys = path.split(".")
            for key in keys[:-1]:
                node = node[int(key)] if key.isdigit() else node[key]
            del node[keys[-1]]
        return apply

    return {
        "unknown top-level field": (setter("extra", 1), "config: unknown field(s): extra"),
        "unknown nested field": (setter("scenarios.0.world.airports.size", 3), "unknown field(s): size"),
        "missing field": (deleter("scenarios.0.world.cargo.initial"), "missing field(s): initial"),
        "unsupported version": (setter("version", 2), "config.version: unsupported version 2"),
        "wrong format": (setter("format", "something-else"), "config.format"),
        "boolean is not an integer": (setter("scenarios.0.world.planes", True), "world.planes: expected an integer"),
        "float is not an integer": (setter("seeds.0.env", 1.5), "seeds[0].env: expected an integer"),
        "unknown policy": (setter("policies", ["random", "mystery"]), "config.policies[1]: must be one of"),
        "duplicate policy": (setter("policies", ["random", "random"]), "config.policies: duplicate"),
        "duplicate env seed": (setter("seeds", [{"env": 1, "policy": 2}, {"env": 1, "policy": 3}]),
                               "duplicate value 1"),
        "negative processing time": (setter("scenarios.0.world.airports.processing_time", -1), "must be at least 0"),
        "inverted disruption durations": (
            setter("scenarios.0.world.routes.disruption", {"rate": 0.1, "min_duration": 9, "max_duration": 3}),
            "max_duration must be greater"),
        "cargo heavier than planes": (setter("scenarios.0.world.cargo.max_weight_exclusive", 50),
                                      "more than the smallest plane capacity"),
        "unknown seed set": (setter("seed_set", "test"), "config.seed_set"),
        "bad scenario name": (setter("scenarios.0.name", "a b"), "scenarios[0].name"),
    }


@pytest.mark.parametrize("case", sorted(_mutations()))
def test_invalid_configurations_are_rejected_with_the_field_named(case):
    mutate, expected = _mutations()[case]
    config = tiny_config()
    mutate(config)
    with pytest.raises(ConfigError) as error:
        parse_config(json.dumps(config))
    assert expected in str(error.value)


def test_duplicate_scenario_names_are_rejected():
    config = tiny_config()
    config["scenarios"].append(copy.deepcopy(config["scenarios"][0]))
    with pytest.raises(ConfigError, match="duplicate value"):
        parse_config(json.dumps(config))


@pytest.mark.parametrize("text, expected", [
    ('{"a": 1, "a": 2}', "duplicate key"),
    ('{"a": NaN}', "NaN is not valid JSON"),
    ('{"a": ', "invalid JSON"),
    ('[]', "expected an object"),
])
def test_malformed_json_is_rejected(text, expected):
    with pytest.raises(ConfigError, match=expected):
        parse_config(text)


def test_load_config_reads_files_and_rejects_other_names(tmp_path):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps(tiny_config()), encoding="utf-8")
    config, text, source = load_config(str(path))
    assert config["name"] == "tiny" and source == str(path) and json.loads(text) == config
    with pytest.raises(ConfigError, match="neither a bundled configuration"):
        load_config("no-such-preset")
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(str(tmp_path / "missing.json"))


def test_config_digest_ignores_formatting():
    config = tiny_config()
    reordered = json.loads(json.dumps(config, sort_keys=True))
    assert config_module.config_digest(config) == config_module.config_digest(reordered)


# ---------------------------------------------------------------- running

@pytest.fixture(scope="module")
def tiny_results():
    return run_benchmark(tiny_config(), "tiny.json")


def test_every_planned_episode_is_reported_in_plan_order(tiny_results):
    episodes = tiny_results["episodes"]
    assert [(e["env_seed"], e["policy"]) for e in episodes] == [
        (seed, policy) for seed in (3, 5) for policy in ("random", "shortest-path", "deadline-aware")]
    assert tiny_results["status"] == "succeeded"
    assert tiny_results["summary"]["episodes_planned"] == 6
    assert all(e["status"] in ("completed", "truncated") for e in episodes)
    json.dumps(tiny_results, allow_nan=False)  # strict JSON


def test_repeated_runs_have_identical_deterministic_results(tiny_results):
    again = run_benchmark(tiny_config(), "tiny.json")
    assert deterministic_view(again) == deterministic_view(tiny_results)
    assert "run_info" not in deterministic_view(again)
    assert all("timing" not in e for e in deterministic_view(again)["episodes"])


def test_an_episode_alone_matches_the_same_episode_inside_a_full_run(tiny_results):
    # Fresh environment and policy per episode: nothing leaks from earlier episodes.
    alone = run_benchmark(tiny_config(), "tiny.json", policies={"deadline-aware"}, env_seeds={5})
    [single] = deterministic_view(alone)["episodes"]
    full = [e for e in deterministic_view(tiny_results)["episodes"]
            if e["policy"] == "deadline-aware" and e["env_seed"] == 5]
    assert [single] == full


def test_aggregates_and_comparisons(tiny_results):
    aggregates = {a["policy"]: a for a in tiny_results["aggregates"]}
    for policy, aggregate in aggregates.items():
        values = [e["metrics"]["score"] for e in tiny_results["episodes"] if e["policy"] == policy]
        assert aggregate["metrics"]["score"]["n"] == 2
        assert math.isclose(aggregate["metrics"]["score"]["mean"], sum(values) / 2)
        assert aggregate["all_measured"]
    pairs = {(c["a"], c["b"]): c for c in tiny_results["comparisons"]}
    assert set(pairs) == {("random", "shortest-path"), ("random", "deadline-aware"),
                          ("shortest-path", "deadline-aware")}
    score = pairs[("random", "deadline-aware")]["metrics"]["score"]
    assert score["a_better"] + score["b_better"] + score["ties"] == 2


def test_describe_uses_the_sample_standard_deviation():
    stats = describe([1.0, 2.0, 3.0, 4.0])
    assert math.isclose(stats["sd"], math.sqrt(5 / 3))
    assert math.isclose(stats["sem"], math.sqrt(5 / 3) / 2)
    assert stats["median"] == 2.5
    assert describe([7.0])["sd"] is None


def test_step_limited_runs_are_counted_and_labelled():
    results = run_benchmark(tiny_config(max_steps=20), "tiny.json", policies={"random"})
    aggregate = results["aggregates"][0]
    assert aggregate["statuses"]["step_limit"] == 2
    assert aggregate["partial_metrics"] == 2
    assert all(e["cargo"]["pending"] > 0 for e in results["episodes"])


class ExplodingPolicy(Solution):
    def reset(self, obs, observation_spaces=None, action_spaces=None, seed=None):
        super().reset(obs, observation_spaces, action_spaces, seed)
        self.calls = 0

    def policies(self, obs, dones, infos=None):
        self.calls += 1
        if self.calls > 5:
            raise RuntimeError("policy exploded")
        return {a: None for a in obs}


def test_crashed_episodes_fail_the_run_and_are_reported(monkeypatch):
    monkeypatch.setitem(scenarios_module.POLICY_FACTORIES, "deadline-aware", ExplodingPolicy)
    results = run_benchmark(tiny_config(), "tiny.json")
    assert results["status"] == "failed"
    assert results["summary"]["error"] == 2
    failed = [e for e in results["episodes"] if e["status"] == "error"]
    assert {e["policy"] for e in failed} == {"deadline-aware"}
    for episode in failed:
        assert episode["error"]["type"] == "RuntimeError"
        assert "policy exploded" in episode["error"]["traceback"]
        assert episode["steps"] == 5
        assert "--policy deadline-aware" in episode["reproduce"]
        assert f"--env-seed {episode['env_seed']}" in episode["reproduce"]
    aggregate = next(a for a in results["aggregates"] if a["policy"] == "deadline-aware")
    assert not aggregate["all_measured"] and aggregate["metrics"]["score"]["n"] == 0
    comparison = next(c for c in results["comparisons"] if c["b"] == "deadline-aware")
    assert comparison["paired_seeds"] == 0 and comparison["unpaired_seeds"] == 2
    report = render_markdown(results)
    assert "**failed**" in report and "RuntimeError: policy exploded" in report


# ---------------------------------------------------------------- command line

def _write_config(tmp_path, config=None):
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(config or tiny_config()), encoding="utf-8")
    return str(path)


def test_cli_writes_results_and_report(tmp_path):
    output = tmp_path / "out.json"
    result = CliRunner().invoke(benchmark, ["--config", _write_config(tmp_path), "--output", str(output),
                                            "--policy", "deadline-aware"])
    assert result.exit_code == 0, result.output
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["status"] == "succeeded" and data["summary"]["episodes_planned"] == 2
    assert data["config"] == tiny_config()
    assert (tmp_path / "out.md").read_text(encoding="utf-8").startswith("# Airlift benchmark: tiny")
    assert "[2/2]" in result.output  # progress


def test_cli_exits_nonzero_after_a_crashed_episode(tmp_path, monkeypatch):
    monkeypatch.setitem(scenarios_module.POLICY_FACTORIES, "deadline-aware", ExplodingPolicy)
    output = tmp_path / "out.json"
    result = CliRunner().invoke(benchmark, ["--config", _write_config(tmp_path), "--output", str(output)])
    assert result.exit_code == EXIT_EPISODE_ERRORS
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "failed"
    assert "ERROR RuntimeError: policy exploded" in result.output


def test_cli_rejects_invalid_configuration(tmp_path):
    config = tiny_config()
    config["version"] = 99
    result = CliRunner().invoke(benchmark, ["--config", _write_config(tmp_path, config), "--dry-run"])
    assert result.exit_code == 1
    assert "unsupported version 99" in result.output


def test_cli_guards_heldout_seeds():
    result = CliRunner().invoke(benchmark, ["--config", "heldout", "--dry-run"])
    assert result.exit_code == 1 and "--allow-heldout" in result.output
    result = CliRunner().invoke(benchmark, ["--config", "heldout", "--dry-run", "--allow-heldout"])
    assert result.exit_code == 0 and "valid (150 episodes)" in result.output


def test_cli_does_not_overwrite_without_permission(tmp_path):
    output = tmp_path / "out.json"
    output.write_text("keep me", encoding="utf-8")
    result = CliRunner().invoke(benchmark, ["--config", _write_config(tmp_path), "--output", str(output)])
    assert result.exit_code == 2 and "--overwrite" in result.output
    assert output.read_text(encoding="utf-8") == "keep me"


def test_cli_rejects_unknown_selection_and_lists_presets(tmp_path):
    result = CliRunner().invoke(benchmark, ["--config", _write_config(tmp_path), "--scenario", "nope", "--dry-run"])
    assert result.exit_code == 2 and "unknown scenario: nope" in result.output
    result = CliRunner().invoke(benchmark, ["--list"])
    assert result.exit_code == 0 and "development" in result.output and "heldout" in result.output


class InterruptingPolicy(ExplodingPolicy):
    def policies(self, obs, dones, infos=None):
        raise KeyboardInterrupt


def test_interrupted_runs_keep_partial_results(tmp_path, monkeypatch):
    monkeypatch.setitem(scenarios_module.POLICY_FACTORIES, "shortest-path", InterruptingPolicy)
    output = tmp_path / "out.json"
    result = CliRunner().invoke(benchmark, ["--config", _write_config(tmp_path), "--output", str(output)])
    assert result.exit_code == 130
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["status"] == "interrupted"
    statuses = [e["status"] for e in data["episodes"]]
    assert statuses[0] in ("completed", "truncated")  # random, before the interruption
    assert statuses[1:] == ["interrupted", "not_run", "not_run", "not_run", "not_run"]
    assert data["summary"]["not_run"] == 4


def test_other_versions_are_reported_as_unsupported_before_field_errors():
    with pytest.raises(ConfigError, match="unsupported version 2"):
        parse_config('{"format": "airlift-benchmark-config", "version": 2, "something": "new"}')


def test_output_created_during_run_is_preserved(tmp_path, monkeypatch):
    from importlib import import_module
    cli = import_module("airlift.benchmark.cli")
    original = cli.run_benchmark
    output = tmp_path / "race.json"

    def competing_run(*args, **kwargs):
        results = original(*args, **kwargs)
        output.write_text("other experiment", encoding="utf-8")
        return results

    monkeypatch.setattr(cli, "run_benchmark", competing_run)
    result = CliRunner().invoke(benchmark, ["--config", _write_config(tmp_path),
                                            "--policy", "deadline-aware", "--output", str(output)])
    assert result.exit_code == 1
    assert output.read_text(encoding="utf-8") == "other experiment"
    assert not list(tmp_path.glob(".race.json.*.tmp"))


def test_heldout_rerun_command_can_pass_the_gate():
    from airlift.benchmark.core import plan_episodes, reproduce_command
    import shlex
    config, _, source = load_config("heldout")
    command = reproduce_command(source, plan_episodes(config)[0], heldout=True)
    # Validate only: held-out episodes remain unrun.
    result = CliRunner().invoke(benchmark, shlex.split(command)[1:] + ["--dry-run"])
    assert result.exit_code == 0, result.output
    assert "valid (1 episodes)" in result.output
