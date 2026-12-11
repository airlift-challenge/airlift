"""Tests of the opt-in Gymnasium adapter (airlift.rl). Skipped when Gymnasium is not installed.

Contract: docs/RL-INTERFACE.md.
"""
import warnings

import numpy as np
import pytest

gymnasium = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from airlift.envs import (AirliftEnv, AirliftWorldGenerator, CargoInfo, FlatRenderer, HardcodedCargoGenerator,  # noqa: E402
                          HardcodedRouteGenerator, PlaneState, PlaneType, RouteInfo)
from airlift.envs.airlift_env import InvalidActionError  # noqa: E402
from airlift.envs.airport import Airport  # noqa: E402
from airlift.envs.generators.airport_generators import HardcodedAirportGenerator  # noqa: E402
from airlift.envs.generators.cargo_generators import NoCargoGenerator, StaticCargoGenerator  # noqa: E402
from airlift.envs.world_map import FlatCoordinate  # noqa: E402
from airlift.rl import AdapterOverflowError, AirliftGymnasiumEnv, StateInvalidActionError  # noqa: E402
from airlift.tests.test_environment_audit import disrupted_env, fingerprint  # noqa: E402
from airlift.tests.util import FixedAirplaneGenerator, generate_environment, handmade_environment  # noqa: E402


def static_env():
    return generate_environment(num_of_agents=2, num_of_airports=6, processing_time=1,
                                cargo_generator=StaticCargoGenerator(4, max_weight=3), max_cycles=300)


def heterogeneous_env():
    return generate_environment(num_of_agents=3, num_of_airports=8, processing_time=1,
                                cargo_generator=StaticCargoGenerator(5, max_weight=2),
                                plane_types=[PlaneType(0, max_range=2.0, speed=0.1, max_weight=3),
                                             PlaneType(1, max_range=0.5, speed=0.2, max_weight=1)],
                                max_cycles=300)


def sparse_env():
    """Sparse airport, cargo and plane-type IDs, float weights and the default 2**32 deadlines."""
    airports = [Airport(FlatCoordinate((0.1, 0.1)), 10, processing_time=1),
                Airport(FlatCoordinate((0.3, 0.1)), 40, processing_time=2),
                Airport(FlatCoordinate((0.5, 0.2)), 25, processing_time=1)]
    return AirliftEnv(AirliftWorldGenerator(
        plane_types=[PlaneType(3, max_weight=2.5)],
        airport_generator=HardcodedAirportGenerator(airports),
        route_generator=HardcodedRouteGenerator([RouteInfo(10, 40, plane_id=3, time=3, cost=2.0),
                                                 RouteInfo(40, 25, plane_id=3, time=2, cost=1.5)]),
        cargo_generator=HardcodedCargoGenerator([CargoInfo(7, 10, 25, weight=1.5),
                                                 CargoInfo(30, 40, 10, weight=0.75, soft_deadline=40,
                                                           hard_deadline=80, time_available=5)]),
        airplane_generator=FixedAirplaneGenerator([(10, 3), (40, 3)]), max_cycles=200),
        renderer=FlatRenderer(show_routes=False))


def zero_cargo_env():
    return generate_environment(num_of_agents=1, cargo_generator=NoCargoGenerator(), max_cycles=20)


SCENARIOS = {"static": static_env, "dynamic-disrupted": lambda: disrupted_env(max_cycles=300),
             "heterogeneous": heterogeneous_env, "sparse-ids": sparse_env, "zero-cargo": zero_cargo_env}


def courier_env(**kwargs):
    """One plane at airport 1, one item 1 -> 2 (weight 1), a 2-step route."""
    return handmade_environment(2, [(1, 2, 2)], [(0, 1, 2, 1, 50, 100)], planes=[(1, 0)], **kwargs)


@pytest.mark.parametrize("option", ["max_cargo_slots", "max_airport_slots"])
@pytest.mark.parametrize("value", [0, False])
def test_explicit_invalid_slot_counts_are_rejected(option, value):
    with pytest.raises(ValueError, match="positive integer"):
        AirliftGymnasiumEnv(courier_env(), **{option: value})


def test_failed_reset_requires_a_successful_reset_before_stepping(monkeypatch):
    env = AirliftGymnasiumEnv(courier_env())
    env.reset(seed=1)
    original = env.airlift_env.reset
    def fail(**kwargs):
        raise RuntimeError("failed reset")
    monkeypatch.setattr(env.airlift_env, "reset", fail)
    with pytest.raises(RuntimeError, match="failed reset"):
        env.reset(seed=2)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.keep_action())
    with pytest.raises(RuntimeError, match="reset"):
        env.action_masks()
    monkeypatch.setattr(env.airlift_env, "reset", original)
    obs, _ = env.reset(seed=2)
    assert env.observation_space.contains(obs)
    env.close()


def test_encoding_failure_after_step_requires_reset(monkeypatch):
    env = AirliftGymnasiumEnv(courier_env())
    env.reset(seed=1)
    def fail():
        raise AdapterOverflowError("encoding failed")
    monkeypatch.setattr(env, "_observe", fail)
    with pytest.raises(AdapterOverflowError):
        env.step(env.keep_action())
    with pytest.raises(RuntimeError, match="reset"):
        env.step(env.keep_action())
    with pytest.raises(RuntimeError, match="reset"):
        env.action_masks()
    env.close()


def test_cargo_at_its_declared_bound_survives_float32_encoding():
    native = handmade_environment(2, [(1, 2, 2)], [(0, 1, 2, 5, 50, 100)],
                                   planes=[(1, 0)], plane_types=[PlaneType(0, max_weight=6)])
    env = AirliftGymnasiumEnv(native)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert obs["cargo_scalars"][0, 0] == np.float32(5 / 6)
    env.close()


def masked_sample(env, rng):
    """A random action using only values that action_masks() allows."""
    mask, action, start = env.action_masks(), [], 0
    for size in env.action_space.nvec:
        allowed = np.flatnonzero(mask[start:start + size])
        action.append(rng.choice(allowed))
        start += size
    return np.asarray(action, dtype=np.int64)


def rollout(env, seed, actions, steps=None):
    obs, info = env.reset(seed=seed)
    trace = [(obs, None, info["cargo_slot_ids"])]
    rng = np.random.default_rng(seed)
    for _ in range(steps or 10 ** 9):
        obs, reward, terminated, truncated, info = env.step(actions(env, rng))
        trace.append((obs, reward, info["cargo_slot_ids"]))
        if terminated or truncated:
            break
    return trace


def same_trace(a, b):
    assert len(a) == len(b)
    for (oa, ra, sa), (ob, rb, sb) in zip(a, b):
        assert ra == rb and np.array_equal(sa, sb)
        assert all(np.array_equal(oa[k], ob[k]) for k in oa)


# ------------------------------------------------------------------ Gymnasium contract

@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_gymnasium_env_checker(name):
    env = AirliftGymnasiumEnv(SCENARIOS[name]())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # unbounded Box maxima are reported as warnings, by design
        check_env(env, skip_render_check=True)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
@pytest.mark.parametrize("sampler", ["masked", "unmasked"])
def test_episodes_stay_in_the_spaces_and_rewards_match_the_native_components(name, sampler):
    env = AirliftGymnasiumEnv(SCENARIOS[name]())
    native = env.airlift_env
    obs, info = env.reset(seed=4)
    assert env.observation_space.contains(obs)
    env.action_space.seed(4)
    rng = np.random.default_rng(4)
    while True:
        action = masked_sample(env, rng) if sampler == "masked" else env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs), [k for k in obs if not env.observation_space[k].contains(obs[k])]
        c = native.reward_components
        assert reward == pytest.approx(-(c["cargo_penalty"] + sum(c["movement_penalty"].values())))
        assert info["cargo_penalty"] == c["cargo_penalty"]
        for agent, r in info["native_rewards"].items():
            assert r == pytest.approx(-(c["cargo_penalty"] + c["movement_penalty"].get(agent, 0)))
        if sampler == "masked":
            parts = info["invalid_action_parts"]
            assert parts["busy"] == parts["destination"] == parts["load"] == parts["unload"] == 0
        assert np.array_equal(info["action_mask"], env.action_masks())
        assert env.action_masks().shape == (int(env.action_space.nvec.sum()),)
        if terminated or truncated:
            break
    assert terminated != truncated
    assert info["end_reason"] == ("completed" if terminated else "truncated")
    assert terminated == (native.episode_end_reason() == "completed")


def test_zero_cargo_episode_terminates_immediately():
    env = AirliftGymnasiumEnv(zero_cargo_env())
    obs, _ = env.reset(seed=1)
    assert obs["cargo_mask"].sum() == 0
    _, reward, terminated, truncated, info = env.step(env.keep_action())
    assert terminated and not truncated and reward == 0


def test_sparse_ids_map_to_stable_slots():
    env = AirliftGymnasiumEnv(sparse_env())
    obs, info = env.reset(seed=2)
    assert env.airport_slot_ids[:3].tolist() == [10, 25, 40]
    assert info["cargo_slot_ids"].tolist() == [7, 30]
    assert obs["airport_mask"].tolist()[:3] == [1, 1, 1] and obs["airport_mask"][3:].sum() == 0
    # The default 2**32 deadlines are clipped to the horizon, the only range that can matter in the episode.
    assert obs["cargo_scalars"][0, 3] == pytest.approx(1.0)
    assert obs["plane_type"].tolist() == [[1.0], [1.0]]


# ------------------------------------------------------------------ seeding, reuse and snapshots

def test_reset_with_a_seed_is_reproducible_in_reused_and_fresh_adapters():
    reused = AirliftGymnasiumEnv(disrupted_env(max_cycles=200))
    rollout(reused, 11, masked_sample, steps=80)
    first = rollout(reused, 5, masked_sample)
    second = rollout(reused, 5, masked_sample)
    fresh = rollout(AirliftGymnasiumEnv(disrupted_env(max_cycles=200)), 5, masked_sample)
    same_trace(first, second)
    same_trace(first, fresh)


def test_observations_and_infos_are_snapshots():
    env = AirliftGymnasiumEnv(disrupted_env(max_cycles=200))
    obs, info = env.reset(seed=3)
    kept = {k: v.copy() for k, v in obs.items()}
    kept_slots = info["cargo_slot_ids"].copy()
    rng = np.random.default_rng(0)
    for _ in range(40):
        new_obs, _, _, _, new_info = env.step(masked_sample(env, rng))
    assert all(np.array_equal(obs[k], kept[k]) for k in obs)
    assert np.array_equal(info["cargo_slot_ids"], kept_slots)
    # Writing into returned arrays does not change the environment.
    digest = fingerprint(env.airlift_env)
    for value in new_obs.values():
        value[...] = 0
    new_info["action_mask"][...] = False
    new_info["cargo_slot_ids"][...] = 99
    assert fingerprint(env.airlift_env) == digest
    assert env.action_masks().any() and (env.cargo_slot_ids != 99).any()


# ------------------------------------------------------------------ actions

@pytest.mark.parametrize("make_bad", [
    lambda a: a[:-1],
    lambda a: a.astype(float) + 0.5,
    lambda a: np.where(np.arange(a.size) == 0, np.nan, a.astype(float)),
    lambda a: np.where(np.arange(a.size) == 1, np.inf, a.astype(float)),
    lambda a: np.where(np.arange(a.size) == 0, -1, a),
    lambda a: np.where(np.arange(a.size) == 1, 10 ** 6, a),
    lambda a: a.astype(bool),
    lambda a: a.astype(str),
    lambda a: [a.tolist(), [1]],
])
def test_structurally_invalid_actions_raise_before_the_simulator_changes(make_bad):
    env = AirliftGymnasiumEnv(disrupted_env(max_cycles=200))
    env.reset(seed=1)
    digest = fingerprint(env.airlift_env)
    with pytest.raises(InvalidActionError):
        env.step(make_bad(env.keep_action()))
    assert fingerprint(env.airlift_env) == digest
    env.step(env.keep_action())  # the episode continues normally


def test_integral_floats_are_accepted():
    env = AirliftGymnasiumEnv(courier_env())
    env.reset(seed=1)
    env.step(env.encode_action({"a_0": {"load": [0]}}).astype(np.float64))
    assert env.airlift_env.observe("a_0")["state"] == PlaneState.PROCESSING


def test_courier_episode_terminates_with_the_item_delivered():
    env = AirliftGymnasiumEnv(courier_env())
    env.reset(seed=1)
    native = env.airlift_env
    plan = [{"load": [0], "destination": 2}, {"unload": [0]}]
    rewards, terminated, truncated = [], False, False
    while not (terminated or truncated):
        obs = native.observe("a_0")
        order = None
        if obs["state"] in (PlaneState.WAITING, PlaneState.READY_FOR_TAKEOFF) and not any(
                (obs["next_action"]["cargo_to_load"], obs["next_action"]["cargo_to_unload"],
                 obs["next_action"]["destination"])) and plan:
            if (obs["current_airport"] == 1) == ("load" in plan[0]):
                order = plan.pop(0)
        _, reward, terminated, truncated, info = env.step(env.encode_action({"a_0": order}))
        rewards.append(reward)
        assert sum(info["invalid_action_parts"].values()) == 0
    assert terminated and not truncated and info["end_reason"] == "completed"
    assert native.cargo_by_id[0].delivery_time is not None
    # Movement penalty only (no lateness): two flight steps at cost/time = 1, plus the landing step.
    assert sum(rewards) == pytest.approx(-3 * native.REWARD_MOVEMENT_PENALTY)
    with pytest.raises(RuntimeError):
        env.step(env.keep_action())


def test_truncation_at_max_cycles():
    env = AirliftGymnasiumEnv(courier_env(max_cycles=5))
    env.reset(seed=1)
    results = [env.step(env.keep_action())[2:4] for _ in range(5)]
    assert results[-1] == (False, True) and all(r == (False, False) for r in results[:-1])


def test_busy_planes_keep_their_orders_and_state_invalid_parts_are_dropped():
    env = AirliftGymnasiumEnv(courier_env())
    env.reset(seed=1)
    native = env.airlift_env
    env.step(env.encode_action({"a_0": {"load": [0], "destination": 2}}))
    assert native.observe("a_0")["state"] == PlaneState.PROCESSING
    mask = env.action_masks()
    assert mask[:2].tolist() == [True, False]  # a processing plane can only keep its orders
    pending = native.observe("a_0")["next_action"]
    _, _, _, _, info = env.step(env.encode_action({"a_0": {}}))  # an order for a busy plane
    assert info["invalid_action_parts"]["busy"] == 1
    assert native.observe("a_0")["next_action"] == pending  # treated as "keep", the take-off is still pending


def test_raise_mode_rejects_state_invalid_actions_before_the_simulator_changes():
    env = AirliftGymnasiumEnv(courier_env(), invalid_action="raise")
    env.reset(seed=1)
    digest = fingerprint(env.airlift_env)
    for order in ({"unload": [0]}, {"destination": 1}):  # not on board; no route 1 -> 1
        with pytest.raises(StateInvalidActionError):
            env.step(env.encode_action({"a_0": order}))
        assert fingerprint(env.airlift_env) == digest


def test_hold_clears_pending_orders_and_keep_does_not():
    # Capacity 1: a_0 processes first, a_1 waits in the queue with a pending load order.
    env = AirliftGymnasiumEnv(handmade_environment(
        2, [(1, 2, 2)], [(0, 1, 2), (1, 1, 2)], planes=[(1, 0), (1, 0)], working_capacity=1, processing_time=3))
    env.reset(seed=1)
    native = env.airlift_env
    env.step(env.encode_action({"a_0": {"load": [0]}, "a_1": {"load": [1], "destination": 2}}))
    assert native.observe("a_1")["state"] == PlaneState.WAITING
    env.step(env.keep_action())
    assert native.observe("a_1")["next_action"]["cargo_to_load"] == [1]
    assert native.observe("a_1")["next_action"]["destination"] == 2
    env.step(env.encode_action({"a_1": {}}))  # issue an empty order: hold
    assert native.observe("a_1")["next_action"]["cargo_to_load"] == []
    assert native.observe("a_1")["next_action"]["destination"] == 0


def test_capacity_and_cross_plane_claims_are_resolved_in_slot_and_agent_order():
    env = AirliftGymnasiumEnv(handmade_environment(
        2, [(1, 2, 2)], [(0, 1, 2, 1, 50, 100), (1, 1, 2, 1, 50, 100), (2, 1, 2, 1, 50, 100)],
        planes=[(1, 0), (1, 0)], working_capacity=2, plane_types=[PlaneType(0, max_weight=2)]))
    env.reset(seed=1)
    native = env.airlift_env
    # a_0 asks for all three items (only two fit); a_1 asks for item 0, which a_0 claims first.
    _, _, _, _, info = env.step(env.encode_action({"a_0": {"load": [0, 1, 2]}, "a_1": {"load": [0, 2]}}))
    assert info["invalid_action_parts"]["capacity"] == 1
    assert info["invalid_action_parts"]["claimed"] == 1
    hidden = native.transition_state()["agents"]
    assert hidden["a_0"]["cargo_being_loaded"] == [0, 1]
    assert hidden["a_1"]["cargo_being_loaded"] == [2]
    assert not any(w for a in native.agents for w in native.info[a]["warnings"])  # the simulator agreed


def test_pending_claims_are_masked_for_other_planes():
    # Capacity 1: a_0 processes, a_1 waits in the queue with a pending claim on item 1.
    env = AirliftGymnasiumEnv(handmade_environment(
        2, [(1, 2, 2)], [(0, 1, 2), (1, 1, 2), (2, 1, 2)], planes=[(1, 0), (1, 0)], working_capacity=1,
        processing_time=3))
    env.reset(seed=1)
    env.step(env.encode_action({"a_0": {"load": [0]}, "a_1": {"load": [1]}}))
    obs = env._observe()
    slot = int(np.flatnonzero(env.cargo_slot_ids == 1)[0])
    assert obs["cargo_pending_load"][slot, 1] == 1
    assert env.airlift_env.transition_state()["agents"]["a_1"]["queue_position"] == 0
    # a_1 is WAITING (it can take new orders) but a_0 is PROCESSING and so cannot claim anything.
    assert env._load_ok[1, slot] and not env._load_ok[0].any()


def test_overflow_fails_clearly():
    with pytest.raises(AdapterOverflowError, match="cargo slots"):
        AirliftGymnasiumEnv(static_env(), max_cargo_slots=2).reset(seed=1)
    with pytest.raises(AdapterOverflowError, match="airport slots"):
        AirliftGymnasiumEnv(static_env(), max_airport_slots=3).reset(seed=1)


def test_unsupported_configurations_are_rejected():
    with pytest.raises(ValueError, match="no options"):
        AirliftGymnasiumEnv(courier_env()).reset(options={"x": 1})
    with pytest.raises(ValueError, match="pickuponly"):
        env = courier_env()
        env.pickuponly = True
        AirliftGymnasiumEnv(env)
    with pytest.raises(ValueError):
        AirliftGymnasiumEnv(courier_env(), invalid_action="clip")
    with pytest.raises(TypeError):
        AirliftGymnasiumEnv(object())
    with pytest.raises(RuntimeError):
        AirliftGymnasiumEnv(courier_env()).step([0, 0, 0, 0])


def test_shared_cargo_penalty_is_counted_once():
    # Three planes, one item whose soft deadline passes: the native reward charges it to all three planes.
    env = AirliftGymnasiumEnv(handmade_environment(2, [(1, 2, 2)], [(0, 1, 2, 1, 1, 100)],
                                                   planes=[(1, 0), (1, 0), (2, 0)]))
    env.reset(seed=1)
    _, reward, _, _, info = env.step(env.keep_action())
    _, reward, _, _, info = env.step(env.keep_action())
    assert info["cargo_penalty"] == 1 and reward == -1
    assert sum(info["native_rewards"].values()) == -3
