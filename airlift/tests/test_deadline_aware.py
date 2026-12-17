"""Behaviour of the DeadlineAware reference policy on small, fully specified scenarios.

Every test drives the policy through the real environment and checks every action it
issues with ActionHelper.are_actions_valid (routes, loads, unloads and weight).
"""
import copy

import pytest

from airlift.benchmark.config import load_config
from airlift.benchmark.scenarios import make_env
from airlift.envs import ActionHelper, PlaneType, StaticCargoGenerator
from airlift.envs.airport import NOAIRPORT_ID
from airlift.runner import run_episode
from airlift.solutions.baselines import ShortestPath
from airlift.solutions.deadline_aware import DeadlineAware
from airlift.tests.util import generate_environment, handmade_environment

HUB_ROUTES = [(1, 2, 10), (1, 3, 10)]  # airports 2 and 3 are each one 10-step flight from the hub


def drive(env, policy, env_seed=1, policy_seed=2, setup=None, max_steps=3000):
    """Run an episode; return per-step records and the final environment."""
    obs = env.reset(seed=env_seed)
    if setup is not None:
        obs = setup(env)
    policy.reset(obs, seed=policy_seed)
    log = []
    steps = 0
    while not all(env.dones.values()) and steps < max_steps:
        observation = env.observe()
        actions = policy.policies(observation, env.dones)
        # The environment fills in a None priority before validating; do the same.
        valid, warnings = ActionHelper.are_actions_valid(env.check_priority_for_none(copy.deepcopy(actions)),
                                                         observation)
        assert valid, warnings
        log.append({"step": steps, "claims": policy.claims, "actions": copy.deepcopy(actions),
                    "where": {a: observation[a]["current_airport"] for a in observation}})
        env.step(actions)
        steps += 1
    return log, env


def takeoffs(log, agent):
    return [(r["step"], r["where"][agent], r["actions"][agent]["destination"]) for r in log
            if r["actions"][agent] is not None and r["actions"][agent]["destination"] != NOAIRPORT_ID]


def outcome(env, cargo_id):
    cargo = env.cargo_by_id[cargo_id]
    if env.cargo_missed(cargo):
        return "missed"
    if cargo.delivery_time is None:
        return "pending"
    return "on_time" if cargo.delivery_time <= cargo.soft_deadline else "late"


@pytest.mark.parametrize("urgent_airport", [2, 3])
def test_serves_the_tighter_deadline_first(urgent_airport):
    # One plane with room for one item at the hub. One item at each spoke, both bound for
    # the hub. Only the urgent one has a tight deadline: serving the other first would
    # make it miss (each round trip takes about 26 steps).
    relaxed_airport = 5 - urgent_airport
    env = handmade_environment(3, HUB_ROUTES,
                               [(0, relaxed_airport, 1, 1, 1000, 2000), (1, urgent_airport, 1, 1, 35, 50)],
                               planes=[(1, 0)])
    log, env = drive(env, DeadlineAware())
    assert takeoffs(log, "a_0")[0][2] == urgent_airport
    assert outcome(env, 1) == "on_time"
    assert outcome(env, 0) == "on_time"


def test_ignores_cargo_it_cannot_deliver_before_the_hard_deadline():
    # Item 0 cannot reach the hub before its hard deadline (step 5) by any plan; chasing it
    # would only delay item 1, whose deadline is tight but achievable.
    env = handmade_environment(3, HUB_ROUTES, [(0, 2, 1, 1, 3, 5), (1, 3, 1, 1, 35, 50)], planes=[(1, 0)])
    log, env = drive(env, DeadlineAware())
    assert all(0 not in r["claims"] for r in log)
    assert takeoffs(log, "a_0")[0][2] == 3
    assert outcome(env, 1) == "on_time"
    assert outcome(env, 0) == "missed"


def test_claims_are_exclusive():
    # Two idle planes, two items at different spokes: they split up.
    env = handmade_environment(3, HUB_ROUTES, [(0, 2, 1, 1, 200, 400), (1, 3, 1, 1, 200, 400)],
                               planes=[(1, 0), (1, 0)])
    log, env = drive(env, DeadlineAware())
    first = {takeoffs(log, a)[0][2] for a in ("a_0", "a_1")}
    assert first == {2, 3}
    assert outcome(env, 0) == outcome(env, 1) == "on_time"

    # Two idle planes, one item: only one plane is sent.
    env = handmade_environment(3, HUB_ROUTES, [(0, 2, 1, 1, 200, 400)], planes=[(1, 0), (1, 0)])
    log, env = drive(env, DeadlineAware())
    assert sorted(bool(takeoffs(log, a)) for a in ("a_0", "a_1")) == [False, True]
    assert outcome(env, 0) == "on_time"


def test_batches_cargo_within_plane_capacity():
    # Three unit-weight items at airport 2 for the hub; the plane carries two at a time.
    env = handmade_environment(3, HUB_ROUTES, [(i, 2, 1, 1, 300, 600) for i in range(3)], planes=[(1, 0)],
                               plane_types=[PlaneType(id=0, max_weight=2)])
    log, env = drive(env, DeadlineAware())
    trips_out = [t for t in takeoffs(log, "a_0") if t[1] == 1]
    assert len(trips_out) == 2
    assert all(outcome(env, i) == "on_time" for i in range(3))


def test_waits_for_cargo_that_is_not_released_yet():
    env = handmade_environment(3, HUB_ROUTES, [(0, 2, 1, 1, 300, 600, 60)], planes=[(1, 0)])
    log, env = drive(env, DeadlineAware())
    loads = [r["step"] for r in log if r["actions"]["a_0"] and r["actions"]["a_0"]["cargo_to_load"]]
    assert loads and loads[0] >= 60  # validity checks ensure it was loadable at that point
    assert outcome(env, 0) == "on_time"


def test_leaves_unreachable_cargo_alone():
    # Airport 4 has no routes: item 0 can never be delivered. Item 1 still is.
    env = handmade_environment(4, HUB_ROUTES, [(0, 2, 4, 1, 100, 200), (1, 2, 1, 1, 300, 600)], planes=[(1, 0)])
    log, env = drive(env, DeadlineAware())
    assert all(0 not in r["claims"] for r in log)
    assert outcome(env, 1) == "on_time"
    assert outcome(env, 0) == "missed"
    assert all(env.dones.values())


def _break_direct_route(steps):
    def setup(env):
        plane_type = env.routemap.plane_types[0]
        env.routemap.graph[plane_type][1][2]["mal"].malfunction_down_counter = steps
        obs, _, _, _ = env.step({a: None for a in env.agents})  # publish the outage in the observation
        assert 2 not in obs["a_0"]["available_routes"]
        return obs
    return setup


@pytest.mark.parametrize("outage, expected_first_hop", [(3, 2), (80, 3)])
def test_waits_out_short_disruptions_and_detours_around_long_ones(outage, expected_first_hop):
    # Direct route 1-2 takes 5 steps; the detour 1-3-2 takes 20 plus a refuelling stop.
    env = handmade_environment(3, [(1, 2, 5), (1, 3, 10), (3, 2, 10)], [(0, 2, 1, 1, 400, 800)],
                               planes=[(1, 0)])
    log, env = drive(env, DeadlineAware(), setup=_break_direct_route(outage))
    assert takeoffs(log, "a_0")[0][2] == expected_first_hop
    assert outcome(env, 0) == "on_time"


def test_finished_planes_get_no_orders():
    env = handmade_environment(3, HUB_ROUTES, [(0, 2, 1, 1, 200, 400)], planes=[(1, 0), (1, 0)])
    obs = env.reset(seed=1)
    policy = DeadlineAware()
    policy.reset(obs, seed=1)
    actions = policy.policies(obs, {"a_0": True, "a_1": False})
    assert actions["a_0"] is None
    assert policy.claims == {0: "a_1"}


def _benchmark_world(name):
    config, _, _ = load_config("development")
    return next(s["world"] for s in config["scenarios"] if s["name"] == name)


def _result(env, policy, env_seed, solution_seed=7):
    result = run_episode(env, policy, env_seed=env_seed, solution_seed=solution_seed)
    env.close()
    return {k: v for k, v in result.items() if k != "timing"}


@pytest.mark.parametrize("policy_class", [DeadlineAware, ShortestPath])
def test_reused_policy_matches_a_fresh_one(policy_class):
    # Episodes in between use different plane counts; a reset must forget them all.
    ordinary, congestion = _benchmark_world("ordinary"), _benchmark_world("congestion")
    fresh = _result(make_env(ordinary), policy_class(), env_seed=31)

    reused = policy_class()
    _result(make_env(congestion), reused, env_seed=32)
    _result(make_env(ordinary), reused, env_seed=33)
    assert _result(make_env(ordinary), reused, env_seed=31) == fresh


def test_shortest_path_reset_forgets_plane_types():
    # Before the fix, ShortestPath kept the plane types of its first episode, so an
    # environment with an additional plane type failed with a KeyError.
    one_type = [PlaneType(id=0, max_range=2.0, speed=0.1, max_weight=5)]
    two_types = one_type + [PlaneType(id=1, max_range=2.0, speed=0.2, max_weight=3)]

    def env(types):
        return generate_environment(num_of_airports=8, num_of_agents=4, processing_time=2, plane_types=types,
                                    cargo_generator=StaticCargoGenerator(8), max_cycles=800)

    policy = ShortestPath()
    _result(env(one_type), policy, env_seed=5)
    assert _result(env(two_types), policy, env_seed=6) == _result(env(two_types), ShortestPath(), env_seed=6)


def test_reset_in_the_middle_of_an_episode_clears_claims():
    world = _benchmark_world("ordinary")
    policy = DeadlineAware()
    env = make_env(world)
    obs = env.reset(seed=41)
    policy.reset(obs, seed=1)
    for _ in range(40):
        env.step(policy.policies(env.observe(), env.dones))
    assert policy.claims  # it was working on something
    assert _result(make_env(world), policy, env_seed=41) == _result(make_env(world), DeadlineAware(), env_seed=41)
