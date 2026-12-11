"""Golden trajectories: seeded episodes must reproduce the upstream simulation exactly.

The expected hashes were recorded with upstream commit 1b1b66e (Python 3.10, the
original pinned requirements: numpy 1.23.2, networkx 2.8.5) and reproduced
unchanged with this code on Python 3.12, numpy 2.5 and networkx 3.7.  Each hash
covers, at every step: rewards, dones, active cargo, every plane's state,
location, destination and cargo, and every route's availability/malfunction.

Expected values were updated deliberately three times; see the comments on CASES.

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
    dynamics = hashlib.sha256()
    done, steps = False, 0
    while not done:
        obs, rewards, dones, _ = env.step(solution.policies(env.observe(), env.dones))
        steps += 1
        state = env.state()
        rewards_record = sorted((k, round(v, 9)) for k, v in rewards.items())
        dynamics_record = [sorted(dones.items()),
                           [tuple(c) for c in state["active_cargo"]],
                           sorted((a, int(o["state"]), o["current_airport"], o["destination"],
                                   sorted(o["cargo_onboard"])) for a, o in obs.items()),
                           sorted((u, v, pt, d["route_available"], d["mal"])
                                  for pt, g in state["route_map"].items() for u, v, d in g.edges(data=True))]
        digest.update(json.dumps([rewards_record] + dynamics_record, default=_plain).encode())
        dynamics.update(json.dumps(dynamics_record, default=_plain).encode())
        done = all(dones.values())
    metrics = env.metrics
    return {"steps": steps, "trajectory": digest.hexdigest()[:16], "dynamics": dynamics.hexdigest()[:16],
            "score": round(metrics.score, 9), "missed": metrics.missed_deliveries,
            "cargo": metrics.total_cargo_generated}


# "trajectory" hashes rewards and dynamics together; "dynamics" leaves out rewards.
#
# Documented behaviour change (1.1.0.dev2, environment audit): the late penalty is no
# longer charged after a cargo item has been delivered (it used to continue every step
# until the episode ended, even for cargo delivered on time). Only per-step rewards
# changed. The "dynamics" hashes, the actions chosen, steps, score and missed counts are
# identical to 1.1.0.dev1 (checked by running this file against commit 95c7fa6; see
# docs/ENVIRONMENT-AUDIT-VALIDATION.md). Previous "trajectory" hashes:
#   small/shortest 7d6a1ee5332e4aee, small/random 585b347b331fe19d. demo/shortest is
#   unchanged because the episode ends (step 3606) before the earliest soft deadline (6780).
CASES = {
    "small/shortest": (small_env, ShortestPath, 11, 12,
                       {"cargo": 11, "missed": 0, "score": 0.120249661, "steps": 514,
                        "trajectory": "3bc5c59802c7709a", "dynamics": "6824b0d9ac995e11"}),
    # Documented behaviour change (benchmark milestone): cargo that has missed its hard
    # deadline can no longer become "delivered" when it is later unloaded at its
    # destination. In this episode one item did exactly that. Every plane's state,
    # location, destination and cargo are unchanged at every step; only that item's
    # outcome (late delivery -> missed) and therefore rewards, missed count and score
    # differ. Upstream values: missed 5, score 53.099863162, trajectory a7786695ee148aaf.
    #
    # Documented behaviour change (1.1.0.dev4, terminal cargo lifecycle): delivered and
    # missed cargo is no longer listed in cargo_at_current_airport and can no longer be
    # loaded. The 1.1.0.dev3 episode was itself invalid: from step 186 a plane reloaded a
    # delivered item and flew it away (it stayed "delivered"), and planes held loads of
    # missed cargo for 284 plane-steps. RandomAgent flips one coin per listed item, so its
    # random stream shifts at the first step a terminal item was listed (step 122); steps
    # 1-121 are identical. The ShortestPath golden episodes never load or carry terminal
    # cargo, so their hashes are unchanged. 1.1.0.dev3 values: missed 6, score 61.518613162, steps 1500 (truncated),
    # trajectory 83086f36693df1f5, dynamics 8ce61ac06706680e.
    "small/random": (small_env, RandomAgent, 13, 14,
                     {"cargo": 11, "missed": 5, "score": 52.306903214, "steps": 1357,
                      "trajectory": "64902260023d204f", "dynamics": "47af2edb8cb50e10"}),
    "demo/shortest": (create_env, ShortestPath, 325, 4594454,
                      {"cargo": 50, "missed": 0, "score": 0.691702894, "steps": 3606,
                       "trajectory": "63a7f9311b631fc5", "dynamics": "32dd062b193a4e2b"}),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_golden_trajectory(case):
    make_env, policy, env_seed, solution_seed, expected = CASES[case]
    assert trajectory_summary(make_env, policy, env_seed, solution_seed) == expected
