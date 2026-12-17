"""Simulator invariants: cargo custody and conservation, capacity limits, deadline boundaries.

The invariants are checked after every step of complete episodes with each built-in
policy, in a scenario combining route disruptions, dynamic cargo, cargo of different
weights and single-plane airport capacity.
"""
import copy

import pytest

from airlift.benchmark.config import load_config
from airlift.benchmark.scenarios import make_env, make_policy
from airlift.envs import ActionHelper, ObservationHelper, PlaneState
from airlift.runner import run_episode
from airlift.tests.util import handmade_environment


def stress_world():
    config, _, _ = load_config("development")
    world = copy.deepcopy(next(s["world"] for s in config["scenarios"] if s["name"] == "ordinary"))
    world["max_cycles"] = 700
    world["airports"]["working_capacity"] = 1
    world["planes"] = 5
    world["routes"]["disruption"] = {"rate": 0.3, "min_duration": 5, "max_duration": 25}
    world["cargo"].update({"initial": 8, "max_weight_exclusive": 4, "soft_deadline_multiplier": 2,
                           "hard_deadline_multiplier": 4, "dynamic": {"count": 8, "creation_rate": 0.05}})
    return world


def check_invariants(env, history):
    places = {}
    for airport in env.routemap.airports:
        assert len(airport.agents_processing) <= airport.allowed_capacity
        for cargo in airport.cargo:
            places.setdefault(cargo.id, []).append(("airport", airport.id))
    for agent_id, plane in env._agents.items():
        assert plane.current_cargo_weight <= plane.max_loaded_weight
        loading = sum(c.weight for c in plane.cargo_being_loaded)
        assert plane.current_cargo_weight + loading <= plane.max_loaded_weight
        for group in (plane.cargo, plane.cargo_being_loaded, plane.cargo_being_unloaded):
            for cargo in group:
                places.setdefault(cargo.id, []).append(("plane", agent_id))

    ids = [c.id for c in env.cargo]
    assert len(ids) == len(set(ids)) == env.world_generator.cargo_generator.current_cargo_count
    assert set(history["ids"]) <= set(ids)  # cargo is never removed from the episode
    history["ids"] = ids

    for cargo in env.cargo:
        # Custody: every item is in exactly one place, delivered or not.
        assert len(places.get(cargo.id, [])) == 1, (cargo.id, places.get(cargo.id))
        delivered, missed = env.cargo_delivered(cargo), env.cargo_missed(cargo)
        assert not (delivered and missed)
        if delivered:
            assert places[cargo.id] == [("airport", cargo.end_airport.id)]
            assert cargo.delivery_time <= min(env._elapsed_steps, cargo.hard_deadline)
            assert history["delivered"].setdefault(cargo.id, cargo.delivery_time) == cargo.delivery_time
        else:
            assert cargo.id not in history["delivered"]  # deliveries are never undone
        if missed:
            history["missed"].add(cargo.id)
        else:
            assert cargo.id not in history["missed"]  # a miss is final

    # Observations agree with the simulator.
    state = env.state()
    assert sorted(c.id for c in state["active_cargo"]) == sorted(c.id for c in env.cargo if not env.cargo_done(c))
    for agent_id in env.agents:
        assert sorted(env.observe(agent_id)["cargo_onboard"]) == sorted(c.id for c in env._agents[agent_id].cargo)


@pytest.mark.parametrize("policy", ["random", "shortest-path", "deadline-aware"])
def test_invariants_hold_at_every_step(policy):
    env = make_env(stress_world())
    obs = env.reset(seed=2024)
    solution = make_policy(policy)
    solution.reset(obs, seed=99)
    history = {"ids": [], "delivered": {}, "missed": set()}
    check_invariants(env, history)
    while not all(env.dones.values()):
        env.step(solution.policies(env.observe(), env.dones))
        check_invariants(env, history)
    assert env.metrics.total_malfunctions > 0  # the scenario really was disrupted
    assert env.world_generator.cargo_generator.current_cargo_count > 8  # and dynamic

    # The run summary accounts for every item exactly once.
    result = run_episode(make_env(stress_world()), make_policy(policy), env_seed=2024, solution_seed=99)
    cargo = result["cargo"]
    assert cargo["delivered_on_time"] + cargo["delivered_late"] + cargo["missed"] + cargo["pending"] == cargo["total"]
    assert cargo["missed"] == result["metrics"]["missed_deliveries"]


# ---------------------------------------------------------------- deadline boundaries

def courier(env):
    """Load item 0 at airport 1, fly it to airport 2 and unload it; return per-step rewards."""
    env.reset(seed=1)
    rewards = []
    while not all(env.dones.values()):
        obs = env.observe("a_0")
        action = None
        if obs["state"] != PlaneState.MOVING and ObservationHelper.needs_orders(obs):
            if obs["current_airport"] == 1 and 0 in obs["cargo_at_current_airport"]:
                action = ActionHelper.load_action(0)
            elif obs["current_airport"] == 1 and obs["cargo_onboard"]:
                action = ActionHelper.takeoff_action(2)
            elif obs["current_airport"] == 2 and obs["cargo_onboard"]:
                action = ActionHelper.unload_action(0)
        _, step_rewards, _, _ = env.step({"a_0": action})
        rewards.append(step_rewards["a_0"])
    return rewards


def delivery(soft, hard, extra_cargo=()):
    env = handmade_environment(2, [(1, 2, 5)], [(0, 1, 2, 1, soft, hard), *extra_cargo], planes=[(1, 0)])
    rewards = courier(env)
    return env, rewards


@pytest.fixture(scope="module")
def delivery_step():
    env, _ = delivery(10 ** 6, 2 * 10 ** 6)
    return env.cargo_by_id[0].delivery_time


def test_soft_deadline_boundary(delivery_step):
    env, rewards = delivery(delivery_step, 10 ** 6)  # delivered exactly at the soft deadline
    assert env.metrics.total_lateness == 0 and env.metrics.missed_deliveries == 0
    assert all(r > -1 for r in rewards)

    env, rewards = delivery(delivery_step - 1, 10 ** 6)  # one step late
    assert env.metrics.total_lateness == 1 and env.metrics.missed_deliveries == 0
    assert sum(1 for r in rewards if r <= -1) == 1


def test_hard_deadline_boundary(delivery_step):
    env, _ = delivery(1, delivery_step)  # delivered exactly at the hard deadline: late, not missed
    assert env.cargo_delivered(env.cargo_by_id[0])
    assert env.metrics.missed_deliveries == 0
    assert env.metrics.total_lateness == delivery_step - 1

    env, rewards = delivery(1, delivery_step - 1)  # one step after the hard deadline: missed
    assert not env.cargo_delivered(env.cargo_by_id[0])
    assert env.metrics.missed_deliveries == 1
    assert sum(1 for r in rewards if r <= -10) == 1  # the miss penalty is charged once


def test_missed_cargo_stays_missed_after_reaching_its_destination(delivery_step):
    # Item 1 keeps the episode running after item 0 is missed, so item 0 is still
    # unloaded at its destination afterwards. It must stay missed (it used to turn
    # into a late delivery, after its -10 penalty had already been charged).
    env, rewards = delivery(1, delivery_step - 3, extra_cargo=[(1, 2, 1, 1, 10 ** 4, 10 ** 4)])
    item = env.cargo_by_id[0]
    assert item in env.routemap.airports_by_id[2].cargo  # it did reach its destination
    assert env.cargo_missed(item) and item.delivery_time is None
    assert env.metrics.missed_deliveries == 1  # item 1 is still pending when the episode is truncated
    assert env.metrics.total_lateness == 0
