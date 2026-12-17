"""Terminal cargo lifecycle (1.1.0.dev4): delivered and missed cargo can never be picked up again.

Up to 1.1.0.dev3 ``EnvAgent.load_cargo`` only checked the release time, and
``cargo_at_current_airport`` listed every released item at the airport. A plane could
therefore reload delivered cargo at its destination and fly it away while it still
counted as delivered (RandomAgent did this in 66 of 100 cases of the fixed validation
sweep, scripts/validate_policy_episodes.py), and could load cargo that had already
missed its hard deadline. Missed cargo on board is still unloaded automatically at the
plane's next processing, so that clean-up keeps working.
"""
import numpy as np
import pytest

from airlift.envs import ActionHelper, ObservationHelper, PlaneState
from airlift.tests.test_invariants import check_invariants
from airlift.tests.util import handmade_environment

W = ObservationHelper.ObservationWarnings
FAR = 10 ** 6


def wait_until(env, condition, limit=100):
    history = {"ids": [], "delivered": {}, "missed": set()}
    for _ in range(limit):
        check_invariants(env, history)
        if condition():
            return
        env.step({})  # keep every plane's current orders
    raise AssertionError("condition not reached")


def ready(env, agent):
    return lambda: env.observe(agent)["state"] in (PlaneState.READY_FOR_TAKEOFF, PlaneState.WAITING) \
        and ObservationHelper.needs_orders(env.observe(agent))


def deliver(env, agent="a_0", cargo_id=0, source=1, destination=2):
    """Plane ``agent`` (at ``source``) carries ``cargo_id`` to ``destination`` and unloads it."""
    env.step({agent: ActionHelper.load_action(cargo_id)})
    wait_until(env, ready(env, agent))
    env.step({agent: ActionHelper.takeoff_action(destination)})
    wait_until(env, ready(env, agent))
    assert env.observe(agent)["current_airport"] == destination
    env.step({agent: ActionHelper.unload_action(cargo_id)})
    wait_until(env, ready(env, agent))


def courier_env(extra_cargo=(), planes=((1, 0),), **kwargs):
    # Item 9 is released after the horizon, so the episode keeps running after item 0 is delivered.
    cargo = [(0, 1, 2, 1, FAR, FAR), (9, 1, 2, 1, FAR, FAR, FAR), *extra_cargo]
    env = handmade_environment(2, [(1, 2, 2)], cargo, planes=list(planes), max_cycles=300, **kwargs)
    env.reset(seed=1)
    return env


def test_delivered_cargo_is_not_offered_and_cannot_be_reloaded():
    env = courier_env()
    deliver(env)
    item = env.cargo_by_id[0]
    delivered_at = item.delivery_time
    assert delivered_at is not None
    destination = env.routemap.airports_by_id[2]

    obs = env.observe("a_0")
    assert 0 not in obs["cargo_at_current_airport"]
    valid, warnings = ActionHelper.is_action_valid(ActionHelper.load_action(0), obs)
    assert not valid and W.ATTEMPTING_TO_LOAD_CARGO_NOT_AT_AIRPORT in warnings

    # A manual order is refused by the simulator: the item stays at its destination, still delivered.
    env.step({"a_0": ActionHelper.load_action(0)})
    assert any("already been delivered" in w for w in env.info["a_0"]["warnings"])
    assert item in destination.cargo and not env._agents["a_0"].cargo_being_loaded
    wait_until(env, ready(env, "a_0"))
    env.step({"a_0": ActionHelper.takeoff_action(1)})
    wait_until(env, lambda: env.observe("a_0")["current_airport"] == 1 and ready(env, "a_0")())
    assert item in destination.cargo and item.delivery_time == delivered_at
    assert env.observe("a_0")["cargo_onboard"] == []


@pytest.mark.parametrize("receiver", ["a_0", "a_1"])
def test_a_queued_load_order_cannot_take_cargo_delivered_meanwhile(receiver):
    """A plane waiting at the destination holds an order for an item that another plane delivers there.

    With ``receiver == "a_1"`` the waiting plane processes in the same step in which the item is unloaded,
    before deliveries are recorded at the end of the step; it must not take the item either.
    """
    courier = "a_1" if receiver == "a_0" else "a_0"
    planes = {"a_0": None, "a_1": None}
    planes[courier], planes[receiver] = (1, 0), (2, 0)
    env = courier_env(planes=[planes["a_0"], planes["a_1"]], working_capacity=1, processing_time=3)
    item = env.cargo_by_id[0]
    destination = env.routemap.airports_by_id[2]

    env.step({courier: ActionHelper.load_action(0)})
    wait_until(env, ready(env, courier))
    env.step({courier: ActionHelper.takeoff_action(2)})
    wait_until(env, ready(env, courier))
    env.step({courier: ActionHelper.unload_action(0)})
    assert env.observe(courier)["state"] == PlaneState.PROCESSING  # occupies the only processing slot
    # The receiver is told to load the item; it has to queue until the courier finishes.
    env.step({receiver: ActionHelper.load_action(0)})
    assert env.observe(receiver)["state"] == PlaneState.WAITING
    wait_until(env, lambda: env.observe(receiver)["state"] != PlaneState.WAITING, limit=20)

    assert item.delivery_time is not None
    assert item in destination.cargo
    assert not env._agents[receiver].cargo_being_loaded and not env._agents[receiver].cargo
    wait_until(env, ready(env, receiver))
    assert item in destination.cargo


@pytest.mark.parametrize("ordered_at, loaded", [("deadline - 1", True), ("deadline", False)])
def test_load_orders_are_checked_against_the_hard_deadline_when_carried_out(ordered_at, loaded):
    """An order given at step t is carried out at step t + 1. Item 0 is missed from step ``deadline + 1``."""
    deadline = 5
    env = courier_env(extra_cargo=[(1, 1, 2, 1, 2, deadline)])
    item = env.cargo_by_id[1]
    order_step = deadline - 1 if ordered_at == "deadline - 1" else deadline
    wait_until(env, lambda: env._elapsed_steps == order_step)
    obs = env.observe("a_0")
    assert 1 in obs["cargo_at_current_airport"]  # still active when the order is given
    assert ActionHelper.is_action_valid(ActionHelper.load_action(1), obs)[0]

    env.step({"a_0": ActionHelper.load_action(1)})
    assert (item in env._agents["a_0"].cargo_being_loaded) == loaded
    assert any("missed its hard deadline" in w for w in env.info["a_0"]["warnings"]) != loaded
    assert env.cargo_missed(item) == (not loaded)
    # Missed cargo is no longer offered, and is still in custody at its airport.
    wait_until(env, lambda: env._elapsed_steps > deadline)
    assert 1 not in env.observe("a_0")["cargo_at_current_airport"]
    if not loaded:
        assert item in env.routemap.airports_by_id[1].cargo


def test_missed_cargo_on_board_is_still_cleaned_up_at_the_next_processing():
    deadline = 5
    env = courier_env(extra_cargo=[(1, 1, 2, 1, 2, deadline)])
    env.step({"a_0": ActionHelper.load_action(1)})
    wait_until(env, ready(env, "a_0"))
    assert env.observe("a_0")["cargo_onboard"] == [1]
    wait_until(env, lambda: env._elapsed_steps > deadline + 2)
    item = env.cargo_by_id[1]
    assert env.cargo_missed(item) and env.observe("a_0")["cargo_onboard"] == [1]
    assert env.transition_state()["agents"]["a_0"]["missed_cargo_onboard"] == [1]
    # Any processing (here: loading another item) unloads the missed item without being asked.
    env.step({"a_0": ActionHelper.load_action(0)})
    wait_until(env, ready(env, "a_0"))
    assert env.observe("a_0")["cargo_onboard"] == [0]
    assert item in env.routemap.airports_by_id[1].cargo and env.cargo_missed(item)


def test_cargo_missed_in_the_step_a_plane_starts_processing_is_cleaned_up_in_that_processing():
    """The ``missed_hardeadline`` flag is set at the end of a step; clean-up uses the deadline itself."""
    deadline = 5
    env = courier_env(extra_cargo=[(1, 1, 2, 1, 2, deadline)])
    env.step({"a_0": ActionHelper.load_action(1)})
    wait_until(env, lambda: env._elapsed_steps == deadline)
    assert env.observe("a_0")["cargo_onboard"] == [1]
    env.step({"a_0": ActionHelper.load_action(0)})  # processing starts at step deadline + 1
    assert env.observe("a_0")["state"] == PlaneState.PROCESSING
    assert env.transition_state()["agents"]["a_0"]["cargo_being_unloaded"] == [1]


def test_random_policy_never_reloads_terminal_cargo():
    from airlift.solutions.baselines import RandomAgent
    env = courier_env(extra_cargo=[(1, 1, 2, 1, 2, 5), (2, 2, 1, 1, FAR, FAR)])
    env.step({"a_0": ActionHelper.load_action(0)})
    policy = RandomAgent()
    policy.reset(env.observe(), seed=3)
    history = {"ids": [], "delivered": {}, "missed": set()}
    while not all(env.dones.values()):
        for obs in env.observe().values():
            assert all(env.cargo_by_id[c].is_loadable(env._elapsed_steps) for c in obs["cargo_at_current_airport"])
        env.step(policy.policies(env.observe(), env.dones))
        check_invariants(env, history)


def test_adapter_masks_loads_that_would_be_carried_out_after_the_hard_deadline():
    pytest.importorskip("gymnasium")
    from airlift.rl import AirliftGymnasiumEnv
    deadline = 5
    env = AirliftGymnasiumEnv(handmade_environment(
        2, [(1, 2, 2)], [(0, 1, 2, 1, 2, deadline), (9, 1, 2, 1, FAR, FAR, FAR)], planes=[(1, 0)], max_cycles=50))
    env.reset(seed=1)
    slot = int(np.flatnonzero(env.cargo_slot_ids == 0)[0])
    while env.airlift_env._elapsed_steps < deadline - 1:
        env.step(env.keep_action())
    assert env._load_ok[0, slot]  # carried out at step deadline: still allowed
    env.step(env.keep_action())
    assert env.airlift_env._elapsed_steps == deadline
    assert not env._load_ok[0, slot]  # carried out at step deadline + 1: missed
    _, _, _, _, info = env.step(env.encode_action({"a_0": {"load": [0]}}))
    assert info["invalid_action_parts"]["load"] == 1
    assert env.airlift_env.cargo_by_id[0] in env.airlift_env.routemap.airports_by_id[1].cargo
