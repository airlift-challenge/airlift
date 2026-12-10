"""Golden trajectories: seeded episodes must reproduce the upstream simulation exactly.

The expected hashes were recorded with upstream commit 1b1b66e (Python 3.10, the
original pinned requirements: numpy 1.23.2, networkx 2.8.5) and reproduced
unchanged with this code on Python 3.12, numpy 2.5 and networkx 3.7.  Each hash
covers, at every step: rewards, dones, active cargo, every plane's state,
location, destination and cargo, and every route's availability/malfunction.

One case was updated deliberately; see the comment on "small/random".

A failure means simulation behaviour changed.  If a dependency upgrade caused it
(for example NumPy changing a random-number algorithm), results are no longer
comparable with earlier experiments; record that rather than updating the hashes.
"""
import hashlib
import json

import pytest

from airlift.cli import create_env
from airlift.envs.events.event_interval_generator import EventIntervalGenerator
from airlift.envs.generators.cargo_generators import DynamicCargoGenerator
from airlift.solutions.baselines import RandomAgent, ShortestPath
from airlift.tests.util import generate_environment


def small_env():
    return generate_environment(
        num_of_agents=3, num_of_airports=10, processing_time=2, working_capacity=1, poisson_lambda=0.3,
        malfunction_generator=EventIntervalGenerator(min_duration=5, max_duration=15),
        cargo_generator=DynamicCargoGenerator(cargo_creation_rate=1 / 50, max_cargo_to_create=5,
                                              num_initial_tasks=6, soft_deadline_multiplier=20,
                                              hard_deadline_multiplier=40),
        max_cycles=1500)


def _plain(value):
    return value.item() if hasattr(value, "item") else int(value)


def trajectory_summary(make_env, policy, env_seed, solution_seed):
    env = make_env()
    obs = env.reset(seed=env_seed)
    solution = policy()
    solution.reset(obs, seed=solution_seed)
    digest = hashlib.sha256()
    done, steps = False, 0
    while not done:
        obs, rewards, dones, _ = env.step(solution.policies(env.observe(), env.dones))
        steps += 1
        state = env.state()
        record = [sorted((k, round(v, 9)) for k, v in rewards.items()),
                  sorted(dones.items()),
                  [tuple(c) for c in state["active_cargo"]],
                  sorted((a, int(o["state"]), o["current_airport"], o["destination"], sorted(o["cargo_onboard"]))
                         for a, o in obs.items()),
                  sorted((u, v, pt, d["route_available"], d["mal"])
                         for pt, g in state["route_map"].items() for u, v, d in g.edges(data=True))]
        digest.update(json.dumps(record, default=_plain).encode())
        done = all(dones.values())
    metrics = env.metrics
    return {"steps": steps, "trajectory": digest.hexdigest()[:16], "score": round(metrics.score, 9),
            "missed": metrics.missed_deliveries, "cargo": metrics.total_cargo_generated}


CASES = {
    "small/shortest": (small_env, ShortestPath, 11, 12,
                       {"cargo": 11, "missed": 0, "score": 0.120249661, "steps": 514,
                        "trajectory": "7d6a1ee5332e4aee"}),
    # Documented behaviour change (benchmark milestone): cargo that has missed its hard
    # deadline can no longer become "delivered" when it is later unloaded at its
    # destination. In this episode one item did exactly that. Every plane's state,
    # location, destination and cargo are unchanged at every step; only that item's
    # outcome (late delivery -> missed) and therefore rewards, missed count and score
    # differ. Upstream values: missed 5, score 53.099863162, trajectory a7786695ee148aaf.
    "small/random": (small_env, RandomAgent, 13, 14,
                     {"cargo": 11, "missed": 6, "score": 61.518613162, "steps": 1500,
                      "trajectory": "585b347b331fe19d"}),
    "demo/shortest": (create_env, ShortestPath, 325, 4594454,
                      {"cargo": 50, "missed": 0, "score": 0.691702894, "steps": 3606,
                       "trajectory": "63a7f9311b631fc5"}),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_golden_trajectory(case):
    make_env, policy, env_seed, solution_seed, expected = CASES[case]
    assert trajectory_summary(make_env, policy, env_seed, solution_seed) == expected
