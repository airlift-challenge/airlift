"""Regression tests for the RL-readiness review of the native environment (1.1.0.dev3).

See docs/RL-INTERFACE.md, "Native environment fixes". Everything runs through the public interface.
"""
import pickle

import gym
import numpy as np
import pytest

from airlift.envs import ActionHelper, CargoInfo, ObservationHelper, PlaneState, PlaneType
from airlift.envs import spaces as airliftspaces
from airlift.envs.events.event_generator import EventGenerator
from airlift.envs.events.event_interval_generator import EventIntervalGenerator
from airlift.solutions.baselines import RandomAgent, ShortestPath
from airlift.tests.test_environment_audit import disrupted_env, fingerprint, play
from airlift.tests.util import generate_environment, handmade_environment


# ------------------------------------------------------------------ reseeding a reused environment

@pytest.mark.parametrize("generator", [EventIntervalGenerator(1, 30), EventGenerator(0.5)])
def test_reseeding_discards_cached_random_draws(generator):
    draw = (lambda: generator.generate().num_broken_steps) if isinstance(generator, EventIntervalGenerator) \
        else generator.generate
    generator.seed(5)
    first = [draw() for _ in range(20)]
    generator.seed(5)
    assert [draw() for _ in range(20)] == first


@pytest.mark.parametrize("policy", [ShortestPath, RandomAgent])
def test_reset_with_a_seed_reproduces_a_fresh_environment_after_other_episodes(policy):
    # Up to 1.1.0.dev2 the disruption and dynamic-cargo generators kept draws cached from earlier episodes
    # across re-seeding, so the same seed gave different disruptions in a reused environment.
    reused = disrupted_env(max_cycles=200)
    play(reused, RandomAgent, 1, 2)
    play(reused, ShortestPath, 3, 4)
    assert play(reused, policy, 7, 8) == play(disrupted_env(max_cycles=200), policy, 7, 8)


# ------------------------------------------------------------------ spaces contain valid data

def unusual_env():
    """Float weights, a sparse plane-type ID, default 2**32 deadlines and times beyond 100,000 steps."""
    return handmade_environment(
        3, [(1, 2, 4, 3), (2, 3, 4, 3)],
        [CargoInfo(0, 1, 2, weight=0.5), CargoInfo(4, 1, 3, weight=1.25, soft_deadline=150_000,
                                                   hard_deadline=200_000, time_available=120_000)],
        planes=[(1, 3)], plane_types=[PlaneType(3, max_weight=2.5)], max_cycles=300_000)


def test_spaces_contain_float_weights_default_deadlines_long_times_and_sparse_plane_types():
    env = unusual_env()
    obs = env.reset(seed=1)
    assert env.state()["active_cargo"][0].soft_deadline == 2 ** 32
    assert obs["a_0"]["plane_type"] == 3 and obs["a_0"]["max_weight"] == 2.5
    assert env.state_space().contains(env.state())
    assert env.observation_space("a_0").contains(obs["a_0"])
    obs, _, _, _ = env.step({"a_0": ActionHelper.load_action([0])})
    for _ in range(6):
        obs, _, _, _ = env.step(None)
    assert obs["a_0"]["current_weight"] == 0.5
    assert env.observation_space("a_0").contains(obs["a_0"])


def test_number_space():
    space = airliftspaces.Number(0, np.inf, integer=True)
    assert space.contains(2 ** 32) and space.contains(np.int64(5)) and space.contains(3.0)
    for bad in (3.5, -1, np.nan, np.inf, True, "3", [3]):
        assert not space.contains(bad)
    real = airliftspaces.Number(0, 10)
    assert real.contains(2.5) and not real.contains(10.5)
    assert gym.spaces.flatten(real, 2.5).tolist() == [2.5] and gym.spaces.unflatten(real, [2.5]) == 2.5
    assert gym.spaces.unflatten(space, gym.spaces.flatten(space, 7)) == 7
    assert gym.spaces.flatten_space(real).shape == (1,)
    real.seed(1)
    assert all(real.contains(real.sample()) for _ in range(20))
    assert space == airliftspaces.Number(0, np.inf, integer=True) and space != real
    with pytest.raises(ValueError):
        airliftspaces.Number(5, 1)


def test_observation_spaces_of_a_loaded_finished_environment(tmp_path):
    # The per-instance space cache is not pickled; it used to be rebuilt from self.agents, which is empty
    # once an episode has ended, so observation_space() raised after loading.
    env = generate_environment(num_of_agents=2, max_cycles=5)
    env.reset(seed=1)
    while not all(env.dones.values()):
        env.step(None)
    loaded = pickle.loads(pickle.dumps(env))
    assert loaded.agents == []
    assert loaded.observation_space("a_0").contains(loaded.observe("a_0"))
    assert set(loaded.observation_spaces) == {"a_0", "a_1"}


# ------------------------------------------------------------------ reward decomposition and episode end

def test_reward_components_explain_every_native_reward():
    env = disrupted_env(max_cycles=250)
    obs = env.reset(seed=8)
    solution = RandomAgent()
    solution.reset(obs, seed=9)
    shared_seen = moved = 0
    while not all(env.dones.values()):
        obs, rewards, _, _ = env.step(solution.policies(obs, env.dones))
        c = env.reward_components
        for agent, reward in rewards.items():
            assert reward == pytest.approx(-(c["cargo_penalty"] + c["movement_penalty"].get(agent, 0)))
        shared_seen += c["cargo_penalty"] > 0
        moved += bool(c["movement_penalty"])
    assert shared_seen and moved


def test_episode_end_reason_distinguishes_completion_from_truncation():
    complete = handmade_environment(2, [(1, 2, 2)], [(0, 1, 2)], planes=[(1, 0)], max_cycles=100)
    complete.reset(seed=1)
    assert complete.episode_end_reason() is None
    sol = ShortestPath()
    sol.reset(complete.observe(), seed=1)
    while not all(complete.dones.values()):
        complete.step(sol.policies(complete.observe(), complete.dones))
    assert complete.episode_end_reason() == "completed"

    short = handmade_environment(2, [(1, 2, 2)], [(0, 1, 2)], planes=[(1, 0)], max_cycles=3)
    short.reset(seed=1)
    for _ in range(3):
        short.step(None)
    assert short.episode_end_reason() == "truncated"


# ------------------------------------------------------------------ transition_state

def test_transition_state_reports_flight_processing_and_queue_progress():
    env = handmade_environment(2, [(1, 2, 3)], [(0, 1, 2), (1, 1, 2)], planes=[(1, 0), (1, 0)],
                               processing_time=2, working_capacity=1, max_cycles=100)
    env.reset(seed=1)
    # Both planes ask to load at airport 1 (capacity 1): a_0 is served first, a_1 queues behind it.
    env.step({"a_0": ActionHelper.load_action([0]), "a_1": ActionHelper.load_action([1])})
    hidden = env.transition_state()
    assert env.observe("a_0")["state"] == PlaneState.PROCESSING
    assert hidden["agents"]["a_0"]["processing_steps_remaining"] == 3  # processing_time + 1
    assert hidden["agents"]["a_0"]["cargo_being_loaded"] == [0]
    assert hidden["airports"][1] == {"capacity": 1, "processing": ["a_0"], "queue": ["a_1"]}
    assert hidden["agents"]["a_1"]["queue_position"] == 0
    for remaining in (2, 1):
        env.step(None)
        assert env.transition_state()["agents"]["a_0"]["processing_steps_remaining"] == remaining
    env.step(None)
    assert env.observe("a_0")["state"] == PlaneState.READY_FOR_TAKEOFF

    env.step({"a_0": ActionHelper.takeoff_action(2)})
    assert env.observe("a_0")["state"] == PlaneState.MOVING
    remaining = env.transition_state()["agents"]["a_0"]["flight_steps_remaining"]
    assert remaining == 4  # flight time + 1
    for _ in range(remaining):
        env.step(None)
    assert env.observe("a_0")["state"] == PlaneState.WAITING
    assert env.transition_state()["agents"]["a_0"]["flight_steps_remaining"] is None


def test_snapshot_keeps_route_graph_values():
    env = disrupted_env(max_cycles=300)
    obs = env.reset(seed=3)
    snap = ObservationHelper.snapshot(obs)
    before = {(u, v): d["mal"] for u, v, d in snap["a_0"]["globalstate"]["route_map"][0].edges(data=True)}
    for _ in range(100):
        env.step(None)
    live = {(u, v): d["mal"] for u, v, d in obs["a_0"]["globalstate"]["route_map"][0].edges(data=True)}
    after = {(u, v): d["mal"] for u, v, d in snap["a_0"]["globalstate"]["route_map"][0].edges(data=True)}
    assert after == before and live != before
    assert snap["a_0"]["globalstate"] is snap["a_1"]["globalstate"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), 1.5])
def test_non_finite_or_fractional_native_action_values_raise_before_stepping(bad):
    from airlift.envs.airlift_env import InvalidActionError
    env = disrupted_env(max_cycles=50)
    env.reset(seed=2)
    digest = fingerprint(env)
    for action in ({"priority": bad, "cargo_to_load": [], "cargo_to_unload": [], "destination": 0},
                   {"priority": 1, "cargo_to_load": [bad], "cargo_to_unload": [], "destination": 0},
                   {"priority": 1, "cargo_to_load": [], "cargo_to_unload": [], "destination": bad}):
        with pytest.raises(InvalidActionError):
            env.step({"a_0": action})
        assert fingerprint(env) == digest
