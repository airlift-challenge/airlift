"""Regression tests for the defects fixed in the environment audit (docs/ENVIRONMENT-AUDIT.md).

Each section names the finding it covers. Episodes are run through the public interface
(reset/step/observe/state/metrics) wherever possible.
"""
import copy
import hashlib
import json

import gym
import networkx as nx
import numpy as np
import pytest
from gym.spaces import Discrete

from airlift.envs import (ActionHelper, AirliftEnv, AirliftWorldGenerator, CargoInfo, FlatRenderer,
                          HardcodedCargoGenerator, HardcodedRouteGenerator, NOAIRPORT_ID, ObservationHelper,
                          PlaneState, PlaneType, RouteInfo)
from airlift.envs import spaces as airliftspaces
from airlift.envs.airlift_env import CargoObservation, InvalidActionError, NUM_PRIORITIES
from airlift.envs.airport import Airport
from airlift.envs.events.event_interval_generator import EventIntervalGenerator, NoEventIntervalGen
from airlift.envs.generators.airport_generators import HardcodedAirportGenerator, RandomAirportGenerator
from airlift.envs.generators.cargo_generators import DynamicCargoGenerator, NoCargoGenerator, StaticCargoGenerator
from airlift.envs.world_map import EmptyArea, FlatCoordinate
from airlift.solutions.baselines import RandomAgent, ShortestPath
from airlift.tests.test_invariants import courier, delivery
from airlift.tests.util import FixedAirplaneGenerator, generate_environment, handmade_environment

W = ObservationHelper.ObservationWarnings


def disrupted_env(max_cycles=400, num_of_agents=3):
    return generate_environment(
        num_of_agents=num_of_agents, num_of_airports=8, processing_time=2, working_capacity=1, poisson_lambda=0.3,
        malfunction_generator=EventIntervalGenerator(min_duration=5, max_duration=15),
        cargo_generator=DynamicCargoGenerator(cargo_creation_rate=1 / 40, max_cargo_to_create=4,
                                              num_initial_tasks=5, soft_deadline_multiplier=4,
                                              hard_deadline_multiplier=8),
        max_cycles=max_cycles)


def fingerprint(env):
    """A digest of the simulator state that observations are built from (not of the observations)."""
    record = [env._elapsed_steps,
              sorted((c.id, c.delivery_time, c.missed_hardeadline) for c in env.cargo),
              sorted((a, int(p.state), p.current_airport.id, p.priority, sorted(c.id for c in p.cargo),
                      None if p.destination_airport is None else p.destination_airport.id)
                     for a, p in env._agents.items()),
              sorted((a, json.dumps(x, sort_keys=True, default=int)) for a, x in env.next_actions.items()),
              sorted((u, v, d["mal"].malfunction_down_counter)
                     for g in env.routemap.graph.values() for u, v, d in g.edges(data=True)),
              repr(env.routemap._np_random.bit_generator.state)]
    return hashlib.sha256(json.dumps(record, default=str).encode()).hexdigest()


def play(env, policy, env_seed, solution_seed, max_steps=None):
    obs = env.reset(seed=env_seed)
    solution = policy()
    solution.reset(obs, seed=solution_seed)
    steps = []
    while not all(env.dones.values()) and (max_steps is None or len(steps) < max_steps):
        obs, rewards, dones, _ = env.step(solution.policies(env.observe(), env.dones))
        steps.append((sorted(rewards.items()), fingerprint(env)))
    return steps


# ------------------------------------------------------------------ rewards (F1)

def cargo_rewards(soft, hard, extra_cargo=()):
    env = handmade_environment(2, [(1, 2, 5)], [(0, 1, 2, 1, soft, hard), *extra_cargo], planes=[(1, 0)])
    env.REWARD_MOVEMENT_PENALTY = 0  # isolate the cargo penalties
    return env, courier(env)


@pytest.fixture(scope="module")
def delivery_step():
    env, _ = delivery(10 ** 6, 2 * 10 ** 6)
    return env.cargo_by_id[0].delivery_time


def test_on_time_delivery_is_never_penalised_afterwards(delivery_step):
    # Item 1 keeps the episode running long after item 0 was delivered on time. Before the fix,
    # every step after item 0's soft deadline cost -1 although it had been delivered.
    soft = delivery_step + 5
    env, rewards = cargo_rewards(soft, 10 ** 4, extra_cargo=[(1, 2, 1, 1, 10 ** 4, 2 * 10 ** 4)])
    assert env.cargo_by_id[0].delivery_time == delivery_step
    assert len(rewards) > soft + 50
    assert rewards == [0] * len(rewards)


def test_late_delivery_is_charged_until_delivery_only(delivery_step):
    soft = delivery_step - 3
    env, rewards = cargo_rewards(soft, 10 ** 4, extra_cargo=[(1, 2, 1, 1, 10 ** 4, 2 * 10 ** 4)])
    expected = [0] * len(rewards)
    for t in range(soft + 1, delivery_step + 1):  # steps soft+1 .. delivery (inclusive)
        expected[t - 1] = -1
    assert rewards == expected
    assert -sum(rewards) == env.metrics.total_lateness == 3


def test_missed_cargo_is_charged_late_penalties_then_the_miss_once(delivery_step):
    soft, hard = 2, delivery_step - 3
    env, rewards = cargo_rewards(soft, hard, extra_cargo=[(1, 2, 1, 1, 10 ** 4, 2 * 10 ** 4)])
    expected = [0] * len(rewards)
    for t in range(soft + 1, hard + 1):
        expected[t - 1] = -1
    expected[hard] = -10  # step hard + 1
    assert rewards == expected
    assert env.metrics.missed_deliveries == 1


@pytest.mark.parametrize("policy", [RandomAgent, ShortestPath])
def test_cargo_rewards_add_up_to_the_scored_outcomes(policy):
    # Per agent, summed over the episode: every late step of each delivered item, the late
    # steps soft+1..hard of each missed item, and REWARD_CARGO_MISSED_PENALTY per missed item.
    env = disrupted_env()
    env.REWARD_MOVEMENT_PENALTY = 0
    play(env, policy, 5, 6)
    expected = 0
    for cargo in env.cargo:
        if env.cargo_missed(cargo):
            expected += (cargo.hard_deadline - cargo.soft_deadline) * env.REWARD_CARGO_LATE_PENALTY
            expected += env.REWARD_CARGO_MISSED_PENALTY
        elif env.cargo_delivered(cargo):
            expected += env.cargo_lateness(cargo) * env.REWARD_CARGO_LATE_PENALTY
        else:
            expected += max(0, env._elapsed_steps - cargo.soft_deadline) * env.REWARD_CARGO_LATE_PENALTY
    assert expected > 0  # the scenario must exercise the penalties
    assert all(total == pytest.approx(-expected) for total in env.total_rewards.values())


# ------------------------------------------------------------------ reset (F2, F3, F4)

def test_reset_after_a_long_episode_reproduces_a_fresh_environment():
    # The second reset used to see the previous episode's final step and mark new cargo
    # (hard deadline 20 < 60) as already missed, so it could never be delivered.
    make = lambda: handmade_environment(2, [(1, 2, 2)], [(0, 1, 2, 1, 10, 20)], planes=[(1, 0)], max_cycles=60)
    reused = make()
    reused.reset(seed=1)
    for _ in range(60):
        reused.step(None)
    assert all(reused.dones.values())
    reused_rewards = courier(reused)
    fresh = make()
    assert courier(fresh) == reused_rewards
    assert reused.cargo_by_id[0].delivery_time is not None
    assert reused.metrics == fresh.metrics  # total_steps also restarts at zero now


def hardcoded_env(airports, cargo=(CargoInfo(0, 1, 2),), routes=(RouteInfo(1, 2),), max_cycles=50):
    starts = [(airports[0].id, 0)]
    return AirliftEnv(AirliftWorldGenerator(
        plane_types=[PlaneType(0, max_weight=1)],
        airport_generator=HardcodedAirportGenerator(airports),
        route_generator=HardcodedRouteGenerator(list(routes)),
        cargo_generator=HardcodedCargoGenerator(list(cargo)),
        airplane_generator=FixedAirplaneGenerator(starts), max_cycles=max_cycles),
        renderer=FlatRenderer(show_routes=False))


def test_hardcoded_airports_do_not_carry_state_between_resets():
    template = [Airport(FlatCoordinate((0.1 * i, 0.1)), i) for i in (1, 2)]
    env = hardcoded_env(template)
    first = play(env, ShortestPath, 3, 4)
    second = play(env, ShortestPath, 3, 4)
    assert first == second
    assert all(not a.cargo and not a.agents_processing for a in template)  # the template is never used directly
    assert all(len(a.cargo) == 1 for a in env.routemap.airports if a.id == 2)


def test_hardcoded_airport_generator_defaults_and_sparse_ids():
    template = [Airport(FlatCoordinate((0.1, 0.1)), 10, processing_time=3),
                Airport(FlatCoordinate((0.3, 0.1)), 40, processing_time=1)]
    # Explicit deadlines: CargoInfo defaults to 2**32, outside the declared Discrete(100000) (documented limitation).
    env = hardcoded_env(template, cargo=[CargoInfo(7, 10, 40, soft_deadline=50, hard_deadline=90)],
                        routes=[RouteInfo(10, 40)])
    obs = env.reset(seed=1)
    # Spaces cover the sparse airport and cargo IDs (they were sized by the number of items before).
    assert env.world_generator.max_airports == 40
    assert env.action_space("a_0").contains(ActionHelper.takeoff_action(40) | {"priority": 1})
    assert env.state_space().contains(env.state())
    assert env.observation_space("a_0").contains(obs["a_0"])
    # Per-airport processing times are observable; scenario_info reports the largest.
    graph = env.state()["route_map"][0]
    assert graph.nodes[10]["processing_time"] == 3 and graph.nodes[40]["processing_time"] == 1
    assert env.state()["scenario_info"][0].processing_time == 3


def test_hardcoded_cargo_ids_must_be_unique():
    with pytest.raises(ValueError):
        HardcodedCargoGenerator([CargoInfo(1, 1, 2), CargoInfo(1, 2, 1)])


@pytest.mark.parametrize("ids", [(1, 1), (0, 1), (-2, 1)])
def test_hardcoded_airport_ids_must_be_unique_and_positive(ids):
    # 0 is NOAIRPORT_ID, the "no destination" value of every action.
    with pytest.raises(ValueError):
        HardcodedAirportGenerator([Airport(FlatCoordinate((0.1 * k, 0.1)), i) for k, i in enumerate(ids)])


def test_static_airports_keep_the_layout_with_fresh_objects():
    def make(static):
        return AirliftEnv(AirliftWorldGenerator(airport_generator=RandomAirportGenerator(6), static_airports=static,
                                                max_cycles=20), renderer=FlatRenderer(show_routes=False))

    env = make(True)
    env.reset(seed=3)
    layout = [(a.id, tuple(a.position)) for a in env.routemap.airports]
    objects = set(map(id, env.routemap.airports))
    env.step(None)
    env.reset()  # unseeded: keeps the airports
    assert [(a.id, tuple(a.position)) for a in env.routemap.airports] == layout
    assert not objects & set(map(id, env.routemap.airports))
    assert sum(len(a.cargo) for a in env.routemap.airports) == 1  # no cargo left over

    env = make(False)
    env.reset(seed=3)
    env.reset()
    assert [(a.id, tuple(a.position)) for a in env.routemap.airports] != layout


# ------------------------------------------------------------------ custom spaces (F5, F6)

def test_named_tuple_space():
    space = airliftspaces.NamedTuple(CargoObservation, {f: Discrete(5) for f in CargoObservation._fields})
    space.seed(1)
    sample = space.sample()
    assert isinstance(sample, CargoObservation) and space.contains(sample)
    assert space.contains([1] * 8) and not space.contains([1] * 7) and not space.contains(tuple([1] * 8))
    assert space == airliftspaces.NamedTuple(CargoObservation, {f: Discrete(5) for f in CargoObservation._fields})
    assert space != airliftspaces.NamedTuple(CargoObservation, {f: Discrete(6) for f in CargoObservation._fields})
    flat = gym.spaces.flatten(space, sample)
    assert flat.shape == (gym.spaces.flatdim(space),)
    assert gym.spaces.unflatten(space, flat) == sample
    assert isinstance(gym.spaces.unflatten(space, flat), CargoObservation)


def test_list_space():
    space = airliftspaces.List(Discrete(4), 3)
    assert space == airliftspaces.List(Discrete(4), 3) and space != airliftspaces.List(Discrete(4), 2)
    for value in ([], [3], [1, 1, 2]):
        assert space.contains(value)
        assert gym.spaces.unflatten(space, gym.spaces.flatten(space, value)) == value
    with pytest.raises(ValueError):
        gym.spaces.flatten(space, [1, 2, 3, 0])
    with pytest.raises(NotImplementedError):
        gym.spaces.flatten_space(space)


def test_digraph_space_contract():
    space = airliftspaces.DiGraph(3, ["working_capacity"], ["cost"])
    g = nx.DiGraph()
    g.add_nodes_from([0, 1, 2], working_capacity=1)
    g.add_edge(1, 2, cost=1)
    assert space.contains(g)  # nnodes is an exclusive bound on IDs; a full graph has nnodes nodes
    for bad in ([(3, {"working_capacity": 1})], [(1, {})], [("1", {"working_capacity": 1})]):
        h = nx.DiGraph()
        h.add_nodes_from(bad)
        assert not space.contains(h)
    h = g.copy()
    h.add_edge(2, 1)  # missing edge attribute
    assert not space.contains(h)
    assert not space.contains(nx.MultiDiGraph(g)) and not space.contains({})
    assert space == airliftspaces.DiGraph(3, ["working_capacity"], ["cost"])
    for fn in (gym.spaces.flatdim, gym.spaces.flatten_space):
        with pytest.raises(NotImplementedError, match="no flat encoding"):
            fn(space)


def test_state_and_observations_stay_inside_their_spaces():
    env = disrupted_env(max_cycles=150)
    obs = env.reset(seed=8)
    solution = RandomAgent()
    solution.reset(obs, seed=9)
    for _ in range(150):
        assert env.state_space().contains(env.state())
        for a in env.agents:
            assert env.observation_space(a).contains(obs[a])
        obs, _, dones, _ = env.step(solution.policies(obs, env.dones))
        if all(dones.values()):
            break


def test_every_route_edge_carries_numeric_expected_disruption_length():
    for gen, expected in ((NoEventIntervalGen(), 0), (EventIntervalGenerator(5, 15), 10.5)):
        env = generate_environment(malfunction_generator=gen, poisson_lambda=0.1)
        env.reset(seed=1)
        values = [d["expected_mal_steps"] for g in env.state()["route_map"].values() for _, _, d in g.edges(data=True)]
        assert values and all(v == expected for v in values)  # was a bound method / only on reverse edges


def test_expected_disruption_length_matches_the_generator():
    gen = EventIntervalGenerator(5, 15)
    gen.seed(3)
    draws = [gen.generate().num_broken_steps for _ in range(20000)]
    assert min(draws) == 6 and max(draws) == 15
    assert np.mean(draws) == pytest.approx(gen.expected_mal_steps, abs=0.1)


# ------------------------------------------------------------------ helpers (F7)

def test_helper_actions_do_not_share_lists_or_generators():
    a = ActionHelper.process_action()
    a["cargo_to_load"].append(1)
    assert ActionHelper.process_action()["cargo_to_load"] == []
    assert ActionHelper.load_action(np.int64(3))["cargo_to_load"] == [3]
    ids = [1, 2]
    assert ActionHelper.process_action(cargo_to_load=ids)["cargo_to_load"] is not ids
    assert ActionHelper()._np_random is not ActionHelper()._np_random


def test_sampling_does_not_reorder_the_observation():
    obs = {"a": sampler_obs(10, {3: 1, 1: 1, 2: 1}, {9: 1, 8: 1}, routes=[2, 1])}
    graph = obs["a"]["globalstate"]["route_map"][0]
    before = copy.deepcopy(obs, memo={id(graph): graph})  # DiGraph has no value equality
    for respect_capacity in (True, False):
        ActionHelper(np.random.default_rng(1)).sample_valid_actions(obs, respect_capacity=respect_capacity)
        assert obs == before


def test_env_sample_valid_actions_runs_an_episode_reproducibly():
    def run():
        env = disrupted_env(max_cycles=120)
        env.reset(seed=4)
        trace = []
        while not all(env.dones.values()):
            actions = env.sample_valid_actions()
            assert set(actions) == set(env.agents)
            for a, action in actions.items():
                assert ActionHelper.is_action_valid(action, env.observe(a)) == (True, [])  # capacity too (F20)
            _, _, _, info = env.step(actions)
            assert not any("weight limit" in w for i in info.values() for w in i["warnings"])
            trace.append(fingerprint(env))
        return trace
    assert run() == run()


# ------------------------------------------------------------------ capacity-aware sampling (F20)

class ScriptedRandom:
    """Stands in for a NumPy generator: ``ActionHelper`` draws these values in order, then 0.0 forever."""
    def __init__(self, draws):
        self.draws = list(draws)

    def random(self, size):
        out = (self.draws + [0.0] * size)[:size]
        self.draws = self.draws[size:]
        return np.array(out[::-1])  # ActionHelper pops its cache from the end


KEEP, DROP = 0.9, 0.1  # coin flips: kept when > 0.5


def sampler_obs(max_weight, at_airport, onboard, routes=(), unknown=()):
    """An agent observation with cargo weights given as {cargo_id: weight}; ``unknown`` IDs are not in
    ``active_cargo`` (their weight is not observable)."""
    cargo = {**at_airport, **onboard}
    active = [CargoObservation(c, 0, 9, w, 0, 1, 100, 200) for c, w in cargo.items() if c not in unknown]
    return {"cargo_at_current_airport": list(at_airport), "cargo_onboard": list(onboard),
            "available_routes": list(routes), "plane_type": 0, "max_weight": max_weight,
            "current_weight": sum(onboard.values()),
            "globalstate": {"active_cargo": active, "route_map": {0: nx.DiGraph()}}}


def sample(obs, draws, respect_capacity=True):
    helper = ActionHelper(ScriptedRandom(draws))
    return helper.sample_valid_actions({"a": obs}, respect_capacity=respect_capacity)["a"]


def test_capacity_sampler_loads_nothing_onto_a_full_plane():
    obs = sampler_obs(10, {1: 1, 2: 2}, {5: 10})
    draws = [KEEP, KEEP, DROP, 0.0]  # load flips for 1, 2; unload flip for 5; destination
    action = sample(obs, draws)
    assert action["cargo_to_load"] == [] and action["cargo_to_unload"] == []
    assert ActionHelper.is_action_valid(action, obs) == (True, [])
    legacy = sample(obs, draws, respect_capacity=False)
    assert legacy["cargo_to_load"] == [1, 2]
    assert ActionHelper.is_action_valid(legacy, obs) == (False, [W.AGENT_MAX_WEIGHT_EXCEEDED])


def test_capacity_sampler_with_mixed_weights_keeps_what_fits_in_id_order():
    obs = sampler_obs(10, {4: 2, 1: 5, 3: 1, 2: 4}, {7: 3})
    # Sorted load candidates 1(5) 2(4) 3(1) 4(2), all flipped in; 7 free units: 1 fits (2 left), 2 does not,
    # 3 fits (1 left), 4 does not.
    action = sample(obs, [KEEP] * 4 + [DROP, 0.0])
    assert action["cargo_to_load"] == [1, 3]
    assert ActionHelper.is_action_valid(action, obs) == (True, [])
    # Coin flips still apply: with 1 dropped, 2, 3 and 4 fit exactly (4 + 1 + 2 = 7).
    assert sample(obs, [DROP] + [KEEP] * 3 + [DROP, 0.0])["cargo_to_load"] == [2, 3, 4]


def test_capacity_sampler_counts_simultaneous_unloading():
    obs = sampler_obs(10, {1: 6}, {7: 6, 8: 3})
    unloading_7 = sample(obs, [KEEP, KEEP, DROP, 0.0])  # 1 in; 7 out, 8 stays
    assert unloading_7["cargo_to_unload"] == [7] and unloading_7["cargo_to_load"] == [1]
    assert ActionHelper.is_action_valid(unloading_7, obs) == (True, [])
    unloading_8 = sample(obs, [KEEP, DROP, KEEP, 0.0])  # 1 + 3 = 4 free: 6 does not fit
    assert unloading_8["cargo_to_unload"] == [8] and unloading_8["cargo_to_load"] == []
    assert sample(obs, [KEEP, DROP, DROP, 0.0])["cargo_to_load"] == []


def test_capacity_sampler_does_not_trust_unobservable_weights():
    obs = sampler_obs(10, {1: 1, 2: 1}, {7: 9, 8: 0}, unknown=(2, 7))
    # 7's weight is not observable, so unloading it frees nothing (as in is_action_valid); 2 cannot be checked.
    action = sample(obs, [KEEP, KEEP, KEEP, DROP, 0.0])
    assert action == {"priority": 1, "cargo_to_load": [1], "cargo_to_unload": [7], "destination": NOAIRPORT_ID}
    assert ActionHelper.is_action_valid(action, obs) == (True, [])
    no_state = dict(obs)
    del no_state["globalstate"]
    assert sample(no_state, [KEEP, KEEP, KEEP, DROP, 0.0])["cargo_to_load"] == []


def test_capacity_sampler_is_seeded_and_matches_legacy_when_capacity_does_not_bind():
    roomy = {a: sampler_obs(10 ** 6, {i: 1 for i in range(a * 20, a * 20 + 12)},
                            {i: 1 for i in range(a * 20 + 12, a * 20 + 18)}, routes=[1, 2, 3]) for a in range(3)}
    tight = {a: sampler_obs(5, {i: 1 + i % 3 for i in range(a * 20, a * 20 + 12)},
                            {i: 1 for i in range(a * 20 + 12, a * 20 + 15)}) for a in range(3)}

    def draw(obs, respect_capacity, seed=7, rounds=5):
        helper = ActionHelper(np.random.default_rng(seed))
        return [helper.sample_valid_actions(obs, respect_capacity=respect_capacity) for _ in range(rounds)]

    assert draw(roomy, True) == draw(roomy, False)
    assert draw(tight, True) == draw(tight, True)
    assert draw(tight, True) != draw(tight, True, seed=8)
    capped, legacy = draw(tight, True), draw(tight, False)
    assert capped != legacy
    for c_round, l_round in zip(capped, legacy):
        for a in tight:
            assert ActionHelper.is_action_valid(c_round[a], tight[a]) == (True, [])
            # Same draws: identical unloads and destination; loads are an ordered subset of the legacy loads.
            assert c_round[a]["cargo_to_unload"] == l_round[a]["cargo_to_unload"]
            assert c_round[a]["destination"] == l_round[a]["destination"]
            assert set(c_round[a]["cargo_to_load"]) <= set(l_round[a]["cargo_to_load"])


def test_env_sampler_respects_capacity_where_legacy_sampling_would_not():
    env = generate_environment(num_of_agents=2, num_of_airports=4, processing_time=1,
                               cargo_generator=StaticCargoGenerator(30), max_cycles=150)
    env.reset(seed=1)
    legacy_overweight = 0
    while not all(env.dones.values()):
        obs = env.observe()
        live = {a: obs[a] for a in env.agents}
        # What the legacy sampler would have drawn from the same generator state.
        legacy = copy.deepcopy(env._action_helper).sample_valid_actions(live, respect_capacity=False)
        actions = env.sample_valid_actions()
        for a in actions:
            legacy_overweight += W.AGENT_MAX_WEIGHT_EXCEEDED in ActionHelper.is_action_valid(legacy[a], live[a])[1]
            assert ActionHelper.is_action_valid(actions[a], live[a]) == (True, [])
            assert set(actions[a]["cargo_to_load"]) <= set(legacy[a]["cargo_to_load"])
        _, _, _, info = env.step(actions)
        assert not any("weight limit" in w for i in info.values() for w in i["warnings"])
    assert legacy_overweight > 0  # the scenario does exercise the weight limit


def test_random_agent_keeps_the_legacy_sampler():
    obs = {"a": sampler_obs(10, {1: 1, 2: 2}, {5: 10})}
    agent = RandomAgent()
    agent.reset(obs, seed=1)
    agent._action_helper._np_random = ScriptedRandom([KEEP, KEEP, DROP, 0.0])
    assert agent.policies(obs, {"a": False})["a"]["cargo_to_load"] == [1, 2]


# ------------------------------------------------------------------ action validation (F8, F9)

MALFORMED = [
    "takeoff",
    {"destination": 1},
    {"priority": 1, "cargo_to_load": 3, "cargo_to_unload": [], "destination": 0},
    {"priority": 1, "cargo_to_load": ["a"], "cargo_to_unload": [], "destination": 0},
    {"priority": 1.5, "cargo_to_load": [], "cargo_to_unload": [], "destination": 0},
    {"priority": True, "cargo_to_load": [], "cargo_to_unload": [], "destination": 0},
    {"priority": 1, "cargo_to_load": [], "cargo_to_unload": [], "destination": None},
    {"priority": 1, "cargo_to_load": np.zeros((1, 1), dtype=int), "cargo_to_unload": [], "destination": 0},
]


@pytest.mark.parametrize("action", MALFORMED, ids=range(len(MALFORMED)))
def test_malformed_action_raises_without_changing_the_episode(action):
    env = disrupted_env()
    env.reset(seed=2)
    env.step(None)
    before = fingerprint(env)
    with pytest.raises(InvalidActionError):
        env.step({"a_0": None, "a_1": action})
    assert fingerprint(env) == before
    valid, warnings = ActionHelper.is_action_valid(action, env.observe("a_1"))
    assert not valid and warnings == [W.MALFORMED_ACTION]


def test_malformed_action_dictionary():
    env = disrupted_env()
    env.reset(seed=2)
    before = fingerprint(env)
    for actions in ([None], {"a_9": None}):
        with pytest.raises(InvalidActionError):
            env.step(actions)
    assert fingerprint(env) == before
    with pytest.raises(RuntimeError):
        disrupted_env().step(None)  # before reset


def test_omitted_agents_and_done_agents_keep_their_orders():
    def run(make_actions):
        env = disrupted_env()
        obs = env.reset(seed=2)
        solution = ShortestPath()
        solution.reset(obs, seed=3)
        trace = []
        for _ in range(60):
            actions = solution.policies(env.observe(), env.dones)
            env.step(make_actions(actions))
            trace.append(fingerprint(env))
        return trace
    explicit = run(lambda actions: actions)
    omitted = run(lambda actions: {a: x for a, x in actions.items() if x is not None})
    assert explicit == omitted


def test_numpy_and_integral_values_are_normalised():
    env = disrupted_env()
    obs = env.reset(seed=2)
    dest = obs["a_0"]["available_routes"][0]
    numpy_env = disrupted_env()
    numpy_env.reset(seed=2)
    env.step({"a_0": {"priority": 2, "cargo_to_load": [], "cargo_to_unload": [], "destination": dest}})
    numpy_env.step({"a_0": {"priority": np.int8(2), "cargo_to_load": np.array([], dtype=np.int64),
                            "cargo_to_unload": (), "destination": float(dest)}})
    assert fingerprint(env) == fingerprint(numpy_env)
    assert isinstance(numpy_env.next_actions["a_0"]["priority"], int)


def test_step_does_not_modify_the_callers_actions():
    env = disrupted_env()
    obs = env.reset(seed=2)
    actions = {"a_0": ActionHelper.load_action([0, 1]),
               "a_1": ActionHelper.takeoff_action(obs["a_1"]["available_routes"][0])}
    snapshot = copy.deepcopy(actions)
    for _ in range(5):
        env.step(actions)
    assert actions == snapshot


def test_unknown_destination_and_out_of_range_priority_are_warnings():
    env = disrupted_env()
    env.reset(seed=2)
    _, _, _, info = env.step({"a_0": ActionHelper.takeoff_action(999),
                              "a_1": {"priority": 42, "cargo_to_load": [], "cargo_to_unload": [], "destination": 0}})
    assert env._elapsed_steps == 1
    assert any("does not exist" in w for w in info["a_0"]["warnings"])
    assert env.next_actions["a_0"]["destination"] == NOAIRPORT_ID
    assert any("outside the action space" in w for w in info["a_1"]["warnings"])


def test_is_action_valid_checks():
    env = disrupted_env()
    obs = env.reset(seed=2)["a_0"]
    assert ActionHelper.is_action_valid(None, obs) == (True, [])
    assert ActionHelper.is_action_valid(ActionHelper.noop_action(), obs) == (True, [])  # priority None is allowed
    cargo = obs["cargo_at_current_airport"]
    if cargo:
        assert W.DUPLICATE_CARGO in ActionHelper.is_action_valid(ActionHelper.load_action([cargo[0]] * 2), obs)[1]
    assert ActionHelper.is_action_valid(ActionHelper.takeoff_action(999), obs)[1] == [W.ROUTE_UNAVAILABLE,
                                                                                     W.AIRPORT_OUT_OF_BOUNDS]
    assert ActionHelper.is_action_valid(
        {"priority": NUM_PRIORITIES, "cargo_to_load": [], "cargo_to_unload": [], "destination": 0},
        obs)[1] == [W.PRIORITY_OUT_OF_BOUNDS]


# ------------------------------------------------------------------ observations (F10)

def test_editing_an_observation_does_not_change_the_simulation():
    def run(tamper):
        env = disrupted_env()
        obs = env.reset(seed=2)
        solution = ShortestPath()
        solution.reset(obs, seed=3)
        trace = []
        for _ in range(80):
            obs = env.observe()
            actions = solution.policies(obs, env.dones)
            if tamper:
                for a, o in obs.items():
                    o["next_action"]["cargo_to_load"].append(0)
                    o["next_action"]["destination"] = 1
                    o["cargo_onboard"].append(99)
                    o["available_routes"].clear()
                    o["globalstate"]["active_cargo"].clear()
            env.step(actions)
            trace.append(fingerprint(env))
        return trace
    assert run(False) == run(True)


def test_returned_observations_are_snapshots_except_the_route_graphs():
    env = disrupted_env()
    first = env.reset(seed=2)
    kept = copy.deepcopy({a: {k: v for k, v in o.items() if k != "globalstate"} for a, o in first.items()})
    kept_cargo = list(first["a_0"]["globalstate"]["active_cargo"])
    second, *_ = env.step(env.sample_valid_actions())
    for _ in range(30):
        env.step(env.sample_valid_actions())
    assert second is not first
    assert {a: {k: v for k, v in o.items() if k != "globalstate"} for a, o in first.items()} == kept
    assert first["a_0"]["globalstate"]["active_cargo"] == kept_cargo
    # Documented borrowed view: the route-map graphs are updated in place.
    assert first["a_0"]["globalstate"]["route_map"][0] is env.state()["route_map"][0]


# ------------------------------------------------------------------ metrics and termination (F11, F12)

def test_metrics_and_env_info_without_cargo():
    env = generate_environment(cargo_generator=NoCargoGenerator(), max_cycles=5)
    env.reset(seed=1)
    info = env.env_info
    assert info.max_soft_deadline is None and info.max_hard_deadline is None
    obs = env.reset(seed=1)
    a = obs["a_0"]
    env.step({"a_0": ActionHelper.takeoff_action(a["available_routes"][0])})
    while not all(env.dones.values()):
        env.step(None)
    metrics = env.metrics
    assert metrics.total_cargo_generated == 0 and metrics.missed_deliveries == 0
    assert metrics.total_cost > 0 and metrics.score > 0  # flying without cargo still costs


def test_plane_type_without_planes_or_routes():
    types = [PlaneType(0, max_weight=1), PlaneType(1, max_weight=1)]
    env = handmade_environment(3, [(1, 2, 2), (2, 3, 2)], [(0, 1, 3)], planes=[(1, 0)], plane_types=types)
    play(env, ShortestPath, 1, 2)
    assert env.metrics.missed_deliveries == 0 and env.metrics.score > 0


def test_step_after_done_changes_nothing():
    env = generate_environment(max_cycles=3)
    env.reset(seed=1)
    while not all(env.dones.values()):
        env.step(None)
    before, metrics = fingerprint(env), env.metrics
    obs, rewards, dones, info = env.step(None)
    assert fingerprint(env) == before and env.metrics == metrics
    assert rewards == {} and all(dones.values())


def test_save_and_load_mid_episode_continues_identically(tmp_path):
    # The policy is the environment's own seeded sampler, so its state travels with the pickle.
    env = disrupted_env()
    env.reset(seed=6)
    for _ in range(40):
        env.step(env.sample_valid_actions())
    env.save(tmp_path / "env.pkl")
    twin = AirliftEnv.load(tmp_path / "env.pkl")
    assert fingerprint(env) == fingerprint(twin)
    for _ in range(100):
        a, b = env.step(env.sample_valid_actions()), twin.step(twin.sample_valid_actions())
        assert a[1] == b[1] and fingerprint(env) == fingerprint(twin)


def test_environments_are_garbage_collected():
    # The spaces used to be cached with functools.lru_cache, whose global cache kept every
    # environment alive; benchmark runs build one environment per episode.
    import gc
    import weakref
    env = disrupted_env()
    env.reset(seed=1)
    space = env.action_space("a_0")
    assert env.action_space("a_0") is space and env.observation_spaces is env.observation_spaces
    ref = weakref.ref(env)
    del env
    gc.collect()
    assert ref() is None



def test_episode_ends_once_dynamic_cargo_generation_has_stopped():
    # After 90% of max_cycles no more dynamic cargo is created. Episodes whose cargo was all
    # delivered or missed by then used to idle until max_cycles and be reported as truncated.
    from airlift.runner import COMPLETED, _classify_finished_episode
    env = generate_environment(num_of_agents=2, max_cycles=1000, cargo_generator=DynamicCargoGenerator(
        cargo_creation_rate=1 / 100, max_cargo_to_create=50, num_initial_tasks=2))
    play(env, ShortestPath, 3, 1)
    assert env._elapsed_steps == 901  # the first step after the cut-off
    assert len(env.cargo) < env.world_generator.max_cargo_per_episode
    assert _classify_finished_episode(env) == COMPLETED


def test_time_step_is_observable():
    env = disrupted_env()
    obs = env.reset(seed=2)
    assert obs["a_0"]["globalstate"]["time_step"] == 0
    for t in range(1, 4):
        obs, *_ = env.step(None)
        assert obs["a_1"]["globalstate"]["time_step"] == env.state()["time_step"] == t
    assert env.state_space().contains(env.state())
