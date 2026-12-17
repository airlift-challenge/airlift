"""A centralised Gymnasium interface to the Airlift simulator (opt-in; needs the ``rl`` extra).

:class:`AirliftGymnasiumEnv` wraps one :class:`~airlift.envs.AirliftEnv` and exposes it as a *single-agent*
Gymnasium environment: one policy sees the whole fleet and chooses an order for every plane at every
simulator step. This is centralised control, not decentralised multi-agent RL. The full contract,
including what is and is not supported, is in ``docs/RL-INTERFACE.md``; the summary:

* **Observation** (``OBSERVATION_VERSION``): a ``Dict`` of ``float32`` ``Box`` arrays with fixed shapes.
  Airports, cargo and planes occupy fixed *slots* with presence masks. Airport slots follow ascending
  airport ID (sparse IDs are fine). A cargo item keeps its slot from the step it appears until it is
  delivered or missed; a freed slot is reused by the next new item (lowest free slot first, new items in
  ID order). Slot-to-ID maps are in ``info``. More airports or simultaneously active cargo items than
  slots raise :class:`AdapterOverflowError`; nothing is dropped silently.
* **Action**: ``MultiDiscrete``, per plane ``[issue (2), destination (1 + airport slots),
  load bit per cargo slot (2 each), unload bit per cargo slot (2 each)]``, concatenated in agent order.
  ``issue = 0`` keeps the plane's pending orders (the native ``None``); ``issue = 1`` replaces them with
  "unload the selected items, load the selected items, then fly to the destination (0 = stay)", which is
  exactly one native order. Priority is never changed (every plane keeps priority 1).
* **Invalid actions**: malformed arrays (wrong shape, out of range, NaN/inf, non-integral, bool) raise
  :class:`~airlift.envs.airlift_env.InvalidActionError` before the simulator changes. Well-formed parts
  that the current state does not allow (ordering a busy plane, a destination without a route, cargo that is
  not at the airport, not on board, claimed by another plane or over the weight limit) are dropped and
  counted in ``info["invalid_action_parts"]`` (``invalid_action="ignore"``, the default) or raise
  :class:`StateInvalidActionError` before the simulator changes (``invalid_action="raise"``).
  :meth:`AirliftGymnasiumEnv.action_masks` gives the per-component legality masks.
* **Reward**: ``-(shared cargo penalty counted once + sum of every plane's movement penalty)`` for the
  step. The native per-agent rewards charge the shared cargo penalty to every live plane, so summing them
  would scale cargo penalties with fleet size. The native rewards are unchanged and are in ``info``.
* **Episode end**: ``terminated`` when all cargo is delivered or missed and no more will be generated;
  ``truncated`` when ``max_cycles`` is reached first. One adapter step is one simulator step.
"""
import numbers
from typing import Dict, List, Optional

import numpy as np
import gymnasium
from gymnasium import spaces

from airlift.envs.agents import PlaneState
from airlift.envs.airlift_env import AirliftEnv, InvalidActionError
from airlift.envs.airport import NOAIRPORT_ID
from airlift.envs.generators.cargo_generators import CargoGenerator, HardcodedCargoGenerator, NoCargoGenerator

OBSERVATION_VERSION = "airlift-centralized-v1"

INVALID_REASONS = ("busy", "destination", "load", "unload", "claimed", "capacity")

PLANE_SCALARS = ("current_weight", "max_weight", "missed_cargo_weight", "flight_steps_remaining",
                 "flight_progress", "processing_steps_remaining", "queue_position", "done", "has_pending_orders")
CARGO_SCALARS = ("weight", "available", "steps_until_pickup", "soft_deadline_slack", "hard_deadline_slack",
                 "in_processing")
AIRPORT_SCALARS = ("capacity", "processing", "queue_length", "processing_time")
ROUTE_FEATURES = ("exists", "available", "time", "cost", "disruption_remaining", "expected_disruption")
GLOBAL_FEATURES = ("time", "cargo_budget_remaining", "will_generate_more")

_DECISION_STATES = (PlaneState.WAITING, PlaneState.READY_FOR_TAKEOFF)


class AdapterOverflowError(RuntimeError):
    """The episode has more airports or simultaneously active cargo items than the adapter has slots."""


class StateInvalidActionError(ValueError):
    """``invalid_action="raise"``: a well-formed action asks for something the current state does not allow.
    Raised before the simulator changes."""


def _cargo_weight_bound(generator) -> float:
    """An upper bound on cargo weights that ``generator`` can produce, or ``inf`` if it is not known."""
    if isinstance(generator, NoCargoGenerator):
        return 0.0
    if isinstance(generator, HardcodedCargoGenerator):
        return float(max((c.weight for c in generator._initialcargoinfo), default=0))
    if type(generator).generate_cargo_weight is CargoGenerator.generate_cargo_weight:
        # Weights are drawn from integers(1, max_weight) when max_weight > 1, otherwise 1.
        return float(max(1, generator.max_weight))
    return np.inf


class AirliftGymnasiumEnv(gymnasium.Env):
    """Centralised single-agent Gymnasium environment over an :class:`~airlift.envs.AirliftEnv`.

    :param env: the simulator environment. The adapter owns it: do not step or reset it directly.
    :param max_cargo_slots: number of cargo slots. Default: the scenario's maximum number of cargo items per
        episode, which can never overflow. A smaller value shrinks the spaces, but an episode with more
        simultaneously active items then raises :class:`AdapterOverflowError`.
    :param max_airport_slots: number of airport slots. Default: the airport generator's ``max_airports``.
    :param time_scale: divisor for time features. Default: ``max_cycles``.
    :param cost_scale: divisor for route costs. Default: 1.
    :param invalid_action: ``"ignore"`` (drop state-invalid parts and count them in ``info``) or ``"raise"``.
    """

    metadata = {"render_modes": []}

    def __init__(self, env: AirliftEnv, *, max_cargo_slots: Optional[int] = None,
                 max_airport_slots: Optional[int] = None, time_scale: Optional[float] = None,
                 cost_scale: float = 1.0, invalid_action: str = "ignore"):
        if not isinstance(env, AirliftEnv):
            raise TypeError("env must be an AirliftEnv, got {}".format(type(env).__name__))
        if env.pickuponly:
            raise ValueError("pickuponly environments are not supported by the Gymnasium adapter")
        if invalid_action not in ("ignore", "raise"):
            raise ValueError("invalid_action must be 'ignore' or 'raise', got {!r}".format(invalid_action))
        world = env.world_generator
        self.airlift_env = env
        self.invalid_action = invalid_action
        self.agent_ids: List[str] = list(env.possible_agents)
        self.plane_type_ids = sorted(pt.id for pt in world.plane_types)
        self._type_index = {pid: i for i, pid in enumerate(self.plane_type_ids)}
        self.n_planes = len(self.agent_ids)
        self.n_plane_types = len(self.plane_type_ids)
        self.n_airports = self._positive_int(world.max_airports if max_airport_slots is None else max_airport_slots,
                                             "max_airport_slots")
        self.n_cargo = self._positive_int(max(1, world.max_cargo_per_episode) if max_cargo_slots is None else max_cargo_slots,
                                          "max_cargo_slots")
        self.horizon = self._positive_int(world.max_cycles, "max_cycles")
        self.time_scale = float(time_scale if time_scale is not None else self.horizon)
        self.cost_scale = float(cost_scale)
        if not (np.isfinite(self.time_scale) and self.time_scale > 0 and np.isfinite(self.cost_scale)
                and self.cost_scale > 0):
            raise ValueError("time_scale and cost_scale must be finite and positive")
        self.weight_scale = float(max(pt.max_weight for pt in world.plane_types))
        if not self.weight_scale > 0:
            raise ValueError("plane types must have a positive max_weight")
        self.cargo_weight_bound = _cargo_weight_bound(world.cargo_generator)

        self.observation_space = self._build_observation_space()
        self._plane_width = 2 + 2 * self.n_cargo
        nvec = []
        for _ in self.agent_ids:
            nvec += [2, self.n_airports + 1] + [2] * (2 * self.n_cargo)
        self.action_space = spaces.MultiDiscrete(np.asarray(nvec, dtype=np.int64))

        self._needs_reset = True
        self._airport_ids: List[int] = []
        self._airport_slot: Dict[int, int] = {}
        self._cargo_slot_ids = np.full(self.n_cargo, -1, dtype=np.int64)
        self._cargo_slot: Dict[int, int] = {}
        self._masks = None

    # ------------------------------------------------------------------ spaces

    @staticmethod
    def _positive_int(value, name):
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 1:
            raise ValueError("{} must be a positive integer, got {!r}".format(name, value))
        return int(value)

    def _build_observation_space(self):
        N, P, A, C = self.n_planes, self.n_plane_types, self.n_airports, self.n_cargo
        h = self.horizon / self.time_scale
        inf = np.inf

        def box(shape, low=0.0, high=1.0):
            low = np.broadcast_to(np.asarray(low, dtype=np.float32), shape).copy()
            high = np.broadcast_to(np.asarray(high, dtype=np.float32), shape).copy()
            return spaces.Box(low=low, high=high, shape=shape, dtype=np.float32)

        weight_high = self.cargo_weight_bound / self.weight_scale
        return spaces.Dict({
            "globals": box((len(GLOBAL_FEATURES),)),
            "plane_state": box((N, 4)),
            "plane_type": box((N, P)),
            "plane_location": box((N, A)),
            "plane_destination": box((N, A)),
            "plane_pending_destination": box((N, A)),
            "plane_scalars": box((N, len(PLANE_SCALARS)), 0.0, [1, 1, 1, inf, 1, inf, 1, 1, 1]),
            "cargo_mask": box((C,)),
            "cargo_location": box((C, A)),
            "cargo_destination": box((C, A)),
            "cargo_on_plane": box((C, N)),
            "cargo_pending_load": box((C, N)),
            "cargo_pending_unload": box((C, N)),
            "cargo_scalars": box((C, len(CARGO_SCALARS)), [0, 0, 0, -h, -h, 0], [weight_high, 1, h, h, h, 1]),
            "airport_mask": box((A,)),
            "airport_scalars": box((A, len(AIRPORT_SCALARS)), 0.0, [1, 1, 1, inf]),
            "routes": box((P, A, A, len(ROUTE_FEATURES)), 0.0, [1, 1, inf, inf, inf, inf]),
        })

    # ------------------------------------------------------------------ Gymnasium API

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        """Start a new episode. ``seed`` seeds the simulator (``AirliftEnv.reset(seed)``); without it the simulator
        continues its random stream (a fresh environment draws a seed from the OS). No options are supported."""
        if options:
            raise ValueError("AirliftGymnasiumEnv.reset supports no options, got {}".format(sorted(options)))
        self._needs_reset = True
        self._masks = None
        super().reset(seed=seed)
        self.airlift_env.reset(seed=seed)
        self._assign_airport_slots()
        self._cargo_slot_ids = np.full(self.n_cargo, -1, dtype=np.int64)
        self._cargo_slot = {}
        self._update_cargo_slots()
        observation = self._observe()
        self._needs_reset = False
        return observation, self._info(rewards={}, invalid=None)

    def step(self, action):
        if self._needs_reset:
            raise RuntimeError("Call reset() before step() (the episode has not started or has ended)")
        action = self._check_structure(action)
        native, invalid, details = self._translate(action)
        if self.invalid_action == "raise" and details:
            raise StateInvalidActionError("; ".join(details))

        env = self.airlift_env
        _, rewards, _, _ = env.step(native)
        # If encoding/overflow checks fail after the simulator advances, callers must reset.
        self._needs_reset = True
        self._masks = None
        components = env.reward_components
        reward = -(components["cargo_penalty"] + sum(components["movement_penalty"].values()))

        end = env.episode_end_reason()
        terminated = end == "completed"
        truncated = end == "truncated"
        if end is not None:
            self._needs_reset = True
        self._update_cargo_slots()
        observation = self._observe()
        self._needs_reset = end is not None
        return observation, float(reward), terminated, truncated, self._info(rewards, invalid, end)

    def close(self):
        if self.airlift_env.num_resets > 0:
            self.airlift_env.close()

    def action_masks(self) -> np.ndarray:
        """Legal values of every action component for the current state, concatenated in the order of
        ``action_space.nvec`` (the format of ``sb3_contrib``'s ``MaskablePPO`` for ``MultiDiscrete``).

        Masks are per component. A load bit is allowed when that item alone could be loaded; a set of load
        bits can still exceed the weight limit or collide with another plane's claim in the same step, which
        the adapter then resolves (see :meth:`step`)."""
        if self._masks is None:
            raise RuntimeError("Call reset() first")
        return self._masks.copy()

    # ------------------------------------------------------------------ helpers for policies and tests

    @property
    def airport_slot_ids(self) -> np.ndarray:
        """Airport ID in each slot (0 for an unused slot)."""
        ids = np.zeros(self.n_airports, dtype=np.int64)
        ids[:len(self._airport_ids)] = self._airport_ids
        return ids

    @property
    def cargo_slot_ids(self) -> np.ndarray:
        """Cargo ID in each slot (-1 for an empty slot)."""
        return self._cargo_slot_ids.copy()

    def keep_action(self) -> np.ndarray:
        """An action that keeps every plane's pending orders (the native ``None`` for every plane)."""
        return np.zeros(self.action_space.shape, dtype=np.int64)

    def encode_action(self, orders: Dict[str, Optional[dict]]) -> np.ndarray:
        """Encode native-ID orders as an action array.

        ``orders`` maps agent IDs to ``None`` (keep the pending orders, also the default for omitted agents) or
        to ``{"destination": airport ID or 0, "load": [cargo IDs], "unload": [cargo IDs]}`` (all keys optional).
        Raises ``KeyError`` for an unknown agent, an airport or cargo item without a slot. The result is only
        encoded, not checked against the state: :meth:`step` does that.
        """
        action = self.keep_action()
        for agent, order in orders.items():
            i = self.agent_ids.index(agent) if agent in self.agent_ids else None
            if i is None:
                raise KeyError("Unknown agent {!r}".format(agent))
            if order is None:
                continue
            base = i * self._plane_width
            action[base] = 1
            destination = order.get("destination", NOAIRPORT_ID)
            if destination != NOAIRPORT_ID:
                action[base + 1] = self._airport_slot[destination] + 1
            for c in order.get("load", ()):
                action[base + 2 + self._cargo_slot[c]] = 1
            for c in order.get("unload", ()):
                action[base + 2 + self.n_cargo + self._cargo_slot[c]] = 1
        return action

    # ------------------------------------------------------------------ slots

    def _assign_airport_slots(self):
        ids = sorted(a.id for a in self.airlift_env.routemap.airports)
        if len(ids) > self.n_airports:
            raise AdapterOverflowError("The episode has {} airports but the adapter has {} airport slots "
                                       "(max_airport_slots)".format(len(ids), self.n_airports))
        self._airport_ids = ids
        self._airport_slot = {a: i for i, a in enumerate(ids)}

    def _update_cargo_slots(self):
        active = sorted(c.id for c in self.airlift_env.state()["active_cargo"])
        active_set = set(active)
        for cargo_id, slot in list(self._cargo_slot.items()):
            if cargo_id not in active_set:
                del self._cargo_slot[cargo_id]
                self._cargo_slot_ids[slot] = -1
        new = [c for c in active if c not in self._cargo_slot]
        free = [int(s) for s in np.flatnonzero(self._cargo_slot_ids < 0)]
        if len(new) > len(free):
            raise AdapterOverflowError(
                "{} cargo items are active at step {} but the adapter has {} cargo slots (max_cargo_slots)".format(
                    len(active), self.airlift_env.state()["time_step"], self.n_cargo))
        for cargo_id, slot in zip(new, free):
            self._cargo_slot[cargo_id] = slot
            self._cargo_slot_ids[slot] = cargo_id

    # ------------------------------------------------------------------ observation

    def _observe(self):
        env = self.airlift_env
        state = env.state()
        hidden = env.transition_state()
        t = state["time_step"]
        N, A, C = self.n_planes, self.n_airports, self.n_cargo
        ts, H, W = self.time_scale, self.horizon, self.weight_scale
        obs = {k: np.zeros(s.shape, dtype=np.float32) for k, s in self.observation_space.spaces.items()}
        cargo_by_id = env.cargo_by_id

        generation = hidden["cargo_generation"]
        budget = max(generation["max_cargo"], 1)
        obs["globals"][:] = [t / H, (generation["max_cargo"] - generation["generated"]) / budget,
                             float(generation["will_generate_more"])]

        # Airports
        any_graph = state["route_map"][self.plane_type_ids[0]]
        for airport_id, slot in self._airport_slot.items():
            info = hidden["airports"][airport_id]
            obs["airport_mask"][slot] = 1
            obs["airport_scalars"][slot] = [min(info["capacity"], N) / N, len(info["processing"]) / N,
                                            len(info["queue"]) / N,
                                            any_graph.nodes[airport_id]["processing_time"] / ts]

        # Routes
        for p, type_id in enumerate(self.plane_type_ids):
            for u, v, d in state["route_map"][type_id].edges(data=True):
                i, j = self._airport_slot[u], self._airport_slot[v]
                obs["routes"][p, i, j] = [1.0, float(d["route_available"]), d["time"] / ts, d["cost"] / self.cost_scale,
                                          (d["mal"] or 0) / ts, d["expected_mal_steps"] / ts]

        # Planes
        holder = {}
        for n, agent in enumerate(self.agent_ids):
            a_obs = state["agents"][agent]
            a_hidden = hidden["agents"][agent]
            obs["plane_state"][n, int(a_obs["state"])] = 1
            obs["plane_type"][n, self._type_index[a_obs["plane_type"]]] = 1
            obs["plane_location"][n, self._airport_slot[a_obs["current_airport"]]] = 1
            if a_obs["destination"] != NOAIRPORT_ID:
                obs["plane_destination"][n, self._airport_slot[a_obs["destination"]]] = 1
            pending = a_obs["next_action"]
            if pending["destination"] in self._airport_slot:
                obs["plane_pending_destination"][n, self._airport_slot[pending["destination"]]] = 1
            has_pending = bool(pending["cargo_to_load"] or pending["cargo_to_unload"]
                               or pending["destination"] != NOAIRPORT_ID)
            missed_weight = sum(cargo_by_id[c].weight for c in a_hidden["missed_cargo_onboard"])
            flight_remaining = a_hidden["flight_steps_remaining"]
            progress = 0.0
            if flight_remaining is not None:
                progress = a_hidden["flight_steps_elapsed"] / (a_hidden["flight_time"] + 1)
            processing_remaining = a_hidden["processing_steps_remaining"]
            position = a_hidden["queue_position"]
            obs["plane_scalars"][n] = [a_obs["current_weight"] / W, a_obs["max_weight"] / W, missed_weight / W,
                                       (flight_remaining or 0) / ts, progress, (processing_remaining or 0) / ts,
                                       0.0 if position is None else (position + 1) / N,
                                       float(a_hidden["done"]), float(has_pending)]
            for c in a_obs["cargo_onboard"]:
                holder[c] = (n, False)
            for c in a_hidden["cargo_being_loaded"] + a_hidden["cargo_being_unloaded"]:
                holder[c] = (n, True)
            for c in pending["cargo_to_load"]:
                if c in self._cargo_slot:
                    obs["cargo_pending_load"][self._cargo_slot[c], n] = 1
            for c in pending["cargo_to_unload"]:
                if c in self._cargo_slot:
                    obs["cargo_pending_unload"][self._cargo_slot[c], n] = 1

        # Cargo
        for c in state["active_cargo"]:
            slot = self._cargo_slot[c.id]
            obs["cargo_mask"][slot] = 1
            if c.location != NOAIRPORT_ID:
                obs["cargo_location"][slot, self._airport_slot[c.location]] = 1
            obs["cargo_destination"][slot, self._airport_slot[c.destination]] = 1
            in_processing = 0.0
            if c.id in holder:
                n, in_processing = holder[c.id]
                obs["cargo_on_plane"][slot, n] = 1
            weight = c.weight / W
            if c.weight > self.cargo_weight_bound:
                raise AdapterOverflowError("Cargo {} weighs {}, above the bound {} declared from the cargo generator"
                                           .format(c.id, c.weight, self.cargo_weight_bound))
            # Deadlines and pickup times are clipped to the episode horizon: a deadline more than max_cycles away
            # cannot change rewards or dynamics within the episode (e.g. the 2**32 defaults).
            obs["cargo_scalars"][slot] = [weight, float(c.is_available),
                                          min(max(c.earliest_pickup_time - t, 0), H) / ts,
                                          min(max(c.soft_deadline - t, -H), H) / ts,
                                          min(max(c.hard_deadline - t, -H), H) / ts,
                                          float(in_processing)]
        self._masks = self._compute_masks(state)
        return obs

    def _info(self, rewards, invalid, end_reason=None):
        env = self.airlift_env
        components = env.reward_components
        return {
            "observation_version": OBSERVATION_VERSION,
            "elapsed_steps": env.state()["time_step"],
            "end_reason": end_reason,
            "cargo_penalty": float(components["cargo_penalty"]),
            "movement_penalty": float(sum(components["movement_penalty"].values())),
            "native_rewards": {a: float(r) for a, r in rewards.items()},
            "native_warnings": {a: list(env.info[a]["warnings"]) for a in self.agent_ids if a in env.info},
            "invalid_action_parts": dict(invalid) if invalid is not None else {r: 0 for r in INVALID_REASONS},
            "airport_slot_ids": self.airport_slot_ids,
            "cargo_slot_ids": self.cargo_slot_ids,
            "action_mask": self._masks.copy(),
        }

    # ------------------------------------------------------------------ actions

    def _compute_masks(self, state):
        """Per-plane legality, kept in structured form for _translate and flattened for action_masks()."""
        A, C = self.n_airports, self.n_cargo
        weights = {c.id: c.weight for c in state["active_cargo"]}
        location = {c.id: c.location for c in state["active_cargo"]}
        # An order given now is carried out at the next step (t + 1), so cargo whose hard deadline is t can no
        # longer be loaded: the simulator refuses loads of missed cargo (1.1.0.dev4).
        t = state["time_step"]
        available = {c.id: bool(c.is_available) and c.hard_deadline > t for c in state["active_cargo"]}
        claims = {}
        for n, agent in enumerate(self.agent_ids):
            for c in state["agents"][agent]["next_action"]["cargo_to_load"]:
                claims.setdefault(c, n)
        live = set(self.airlift_env.agents or [])

        self._decision_ok = np.zeros(self.n_planes, dtype=bool)
        self._dest_ok = np.zeros((self.n_planes, A + 1), dtype=bool)
        self._dest_ok[:, 0] = True
        self._load_ok = np.zeros((self.n_planes, C), dtype=bool)
        self._unload_ok = np.zeros((self.n_planes, C), dtype=bool)
        for n, agent in enumerate(self.agent_ids):
            a_obs = state["agents"][agent]
            if agent not in live or a_obs["state"] not in _DECISION_STATES:
                continue
            self._decision_ok[n] = True
            here = a_obs["current_airport"]
            graph = state["route_map"][a_obs["plane_type"]]
            for dest in graph.successors(here):
                self._dest_ok[n, self._airport_slot[dest] + 1] = True
            for slot, cargo_id in enumerate(self._cargo_slot_ids):
                if cargo_id < 0:
                    continue
                cargo_id = int(cargo_id)
                if (location[cargo_id] == here and available[cargo_id] and claims.get(cargo_id, n) == n
                        and weights[cargo_id] <= a_obs["max_weight"]):
                    self._load_ok[n, slot] = True
            for cargo_id in a_obs["cargo_onboard"]:
                if cargo_id in self._cargo_slot:
                    self._unload_ok[n, self._cargo_slot[cargo_id]] = True
        self._claims = claims
        self._weights = weights

        parts = []
        for n in range(self.n_planes):
            parts.append([True, bool(self._decision_ok[n])])
            parts.append(self._dest_ok[n])
            for slot in range(C):
                parts.append([True, bool(self._load_ok[n, slot])])
            for slot in range(C):
                parts.append([True, bool(self._unload_ok[n, slot])])
        return np.concatenate([np.asarray(p, dtype=bool) for p in parts])

    def _check_structure(self, action):
        """Return the action as an int64 array, or raise InvalidActionError. Nothing is changed."""
        try:
            array = np.asarray(action)
        except Exception as exc:  # e.g. ragged sequences
            raise InvalidActionError("Action is not array-like: {}".format(exc)) from exc
        if array.shape != self.action_space.shape:
            raise InvalidActionError("Action must have shape {}, got {}".format(self.action_space.shape, array.shape))
        if array.dtype.kind in "iu":
            ints = array.astype(np.int64)
        elif array.dtype.kind == "f":
            if not np.all(np.isfinite(array)):
                raise InvalidActionError("Action contains NaN or infinite values")
            if not np.all(array == np.floor(array)):
                raise InvalidActionError("Action contains non-integral values")
            ints = array.astype(np.int64)
        else:
            raise InvalidActionError("Action must contain integers, got dtype {}".format(array.dtype))
        nvec = self.action_space.nvec
        bad = np.flatnonzero((ints < 0) | (ints >= nvec))
        if bad.size:
            raise InvalidActionError("Action components out of range at indices {} (values {}, sizes {})".format(
                bad[:10].tolist(), ints[bad[:10]].tolist(), nvec[bad[:10]].tolist()))
        return ints

    def _translate(self, action):
        """Map a structurally valid action to native orders. State-invalid parts are dropped and reported."""
        state = self.airlift_env.state()
        C = self.n_cargo
        claims = dict(self._claims)
        invalid = {r: 0 for r in INVALID_REASONS}
        details = []
        native = {}
        for n, agent in enumerate(self.agent_ids):
            base = n * self._plane_width
            issue, dest = action[base], action[base + 1]
            load_slots = np.flatnonzero(action[base + 2: base + 2 + C])
            unload_slots = np.flatnonzero(action[base + 2 + C: base + 2 + 2 * C])
            if issue == 0:
                native[agent] = None  # keep the pending orders
                continue
            if not self._decision_ok[n]:
                invalid["busy"] += 1
                details.append("{} cannot take orders now (state {})".format(
                    agent, PlaneState(state["agents"][agent]["state"]).name if agent in state["agents"] else "done"))
                native[agent] = None
                continue
            for c, owner in list(claims.items()):
                if owner == n:
                    del claims[c]  # the new order replaces this plane's pending claims
            destination = NOAIRPORT_ID
            if dest > 0:
                if self._dest_ok[n, dest]:
                    destination = self._airport_ids[dest - 1]
                else:
                    invalid["destination"] += 1
                    details.append("{}: no route to airport slot {}".format(agent, dest - 1))
            a_obs = state["agents"][agent]
            unload_ids = []
            for slot in unload_slots:
                if self._unload_ok[n, slot]:
                    unload_ids.append(int(self._cargo_slot_ids[slot]))
                else:
                    invalid["unload"] += 1
                    details.append("{}: cargo slot {} is not on board".format(agent, slot))
            remaining = sum(self.airlift_env.cargo_by_id[c].weight for c in a_obs["cargo_onboard"]
                            if c not in unload_ids)
            loaded = 0
            load_ids = []
            for slot in load_slots:
                cargo_id = int(self._cargo_slot_ids[slot])
                if not self._load_ok[n, slot] and claims.get(cargo_id, n) == n:
                    invalid["load"] += 1
                    details.append("{}: cargo slot {} cannot be loaded here now".format(agent, slot))
                    continue
                if claims.get(cargo_id, n) != n:
                    invalid["claimed"] += 1
                    details.append("{}: cargo {} is claimed by {}".format(agent, cargo_id,
                                                                          self.agent_ids[claims[cargo_id]]))
                    continue
                weight = self._weights[cargo_id]
                if weight + loaded + remaining > a_obs["max_weight"]:
                    invalid["capacity"] += 1
                    details.append("{}: cargo {} exceeds the weight limit".format(agent, cargo_id))
                    continue
                loaded += weight
                load_ids.append(cargo_id)
                claims[cargo_id] = n
            native[agent] = {"priority": None, "cargo_to_load": load_ids, "cargo_to_unload": unload_ids,
                             "destination": destination}
        return native, invalid, details
