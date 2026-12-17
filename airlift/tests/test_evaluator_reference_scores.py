"""LocalEvaluationService refuses reference scores that make normalisation undefined (ENVIRONMENT-AUDIT.md F19)."""
import csv
import math

import pytest

from airlift.envs.generators.cargo_generators import StaticCargoGenerator
from airlift.evaluators.local_evaluator import LocalEvaluationService, Status
from airlift.solutions.baselines import ShortestPath
from airlift.tests.util import generate_environment

FIELDS = ["test_id", "level_id", "filename", "seed", "baseline_score", "random_score"]


def write_scenarios(folder, reference_scores):
    """One small saved scenario per ``(baseline_score, random_score)`` pair, all in test 0."""
    folder.mkdir()
    with open(folder / "metadata.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for level, (baseline, random_score) in enumerate(reference_scores):
            filename = "Test_0/Level_{}.pkl".format(level)
            (folder / "Test_0").mkdir(exist_ok=True)
            env = generate_environment(num_of_agents=1, num_of_airports=4, processing_time=1,
                                       cargo_generator=StaticCargoGenerator(2), max_cycles=300)
            env.save(str(folder / filename))
            writer.writerow([0, level, filename, 11 + level, baseline, random_score])


@pytest.mark.parametrize("baseline, random_score, problem", [
    (25.0, 25.0, "divides by zero"),
    (0, 0, "divides by zero"),
    ("nan", 40.0, "must both be finite"),
    (10.0, "inf", "must both be finite"),
    ("-inf", 40.0, "must both be finite"),
])
def test_undefined_normalisation_is_rejected_before_anything_runs(tmp_path, baseline, random_score, problem):
    folder = tmp_path / "scenarios"
    write_scenarios(folder, [(10.0, 40.0), (baseline, random_score)])
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(ValueError, match=problem) as error:
        LocalEvaluationService(test_env_folder=str(folder), output_dir=str(output) + "/")
    assert "test_id=0 level_id=1 (Test_0/Level_1.pkl)" in str(error.value)
    assert list(output.iterdir()) == []  # no scores.txt or breakdown written


def test_valid_reference_scores_normalise_as_before(tmp_path):
    folder = tmp_path / "scenarios"
    write_scenarios(folder, [(10.0, 40.0), (7.5, -5.0)])  # random better than baseline is still defined
    output = tmp_path / "out"
    output.mkdir()
    service = LocalEvaluationService(test_env_folder=str(folder), output_dir=str(output) + "/")

    scores = []
    while True:
        obs, _, status = service.env_create()
        if status != Status.SUCCESSFUL_CREATION:
            break
        solution = ShortestPath()
        solution.reset(obs, seed=3)
        dones = service._env.dones
        while not all(dones.values()):
            obs, _, dones, _ = service.env_step(solution.policies(obs, dones))
        scores.append(service._env.metrics.score)

    assert status == Status.FINISHED_ALL_SCENARIOS
    expected = [(40.0 - scores[0]) / (40.0 - 10.0), (-5.0 - scores[1]) / (-5.0 - 7.5)]
    assert service.simulation_scores_normalized == pytest.approx(expected)
    assert all(math.isfinite(x) for x in service.simulation_scores_normalized)
    assert (output / "scores.txt").exists()
