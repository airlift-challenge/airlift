# Reinforcement-learning interface (1.1.0.dev3)

This document is the contract of the opt-in Gymnasium adapter `airlift.rl.AirliftGymnasiumEnv`
(observation version `airlift-centralized-v1`) and lists the native-environment fixes made while
checking the simulator for RL use.

The native interface (`AirliftEnv`, gym 0.23.1 spaces, PettingZoo 1.18.1 `ParallelEnv`) is unchanged
for existing users apart from the fixes in [Native environment changes](#native-environment-changes).

## Install

```console
$ python -m pip install ".[rl]"        # from a checkout; adds gymnasium>=1.0,<2
```

Gymnasium is a separate package from the pinned gym 0.23.1; both install side by side, and the
core simulator never imports Gymnasium. `import airlift.rl` without the extra raises an
`ImportError` that names the extra.

**Python versions.** The package declares Python 3.10–3.13, but PettingZoo 1.18.1's metadata says
`Requires-Python <3.11`, so **plain `pip` installs only on Python 3.10**. On 3.11–3.13, pip refuses
the PettingZoo pin unless it is installed first with
`python -m pip install --ignore-requires-python "pettingzoo==1.18.1"`; uv does not apply that upper
bound. The RL path was installed with plain pip and exercised on Python 3.10 only (see the validation
record); the adapter's tests also ran on 3.12 in a uv-managed environment.

## Control model

`AirliftGymnasiumEnv(env)` turns one `AirliftEnv` into a **single-agent, centralised** Gymnasium
environment: one policy observes the whole fleet and chooses an order for every plane at every step.
This is not decentralised multi-agent RL. Every plane's observation in the native environment is
already shared global information, but this does not imply full observability of simulator state;
see the observation limitations below. The adapter factors the joint action per plane. For independent
per-plane learners use the native PettingZoo interface, with its legacy spaces and shared global observations.

```python
from airlift.rl import AirliftGymnasiumEnv
env = AirliftGymnasiumEnv(make_airlift_env())        # any AirliftEnv; the adapter owns it
obs, info = env.reset(seed=7)
obs, reward, terminated, truncated, info = env.step(env.keep_action())
env.action_masks()                                    # legal values per action component
env.airlift_env.metrics.score                         # native score of the episode
```

**Time.** One adapter step is one simulator step. Most steps have every plane flying or processing,
so most actions are "keep". The adapter does not skip steps: an event-driven wrapper would have to
report the elapsed steps and discount rewards within the skipped interval (a transition spanning `k`
steps is worth `sum_{i<k} gamma^i r_i` and the next value is discounted by `gamma^k`), which this
milestone does not implement. Choose `gamma` per simulator step; episodes last up to `max_cycles`
steps (300 in the starter kit's `tiny` scenario, thousands in competition scenarios).

## Observation (`airlift-centralized-v1`)

A `gymnasium.spaces.Dict` of `float32` `Box` arrays with fixed shapes. `N` planes (agent order
`a_0, a_1, ...`), `P` plane types (ascending type ID), `A` airport slots, `C` cargo slots.
`H = max_cycles`, `ts = time_scale` (default `H`), `W` = the largest plane-type `max_weight`,
`cs = cost_scale` (default 1).

| Key | Shape | Content and bounds |
|---|---|---|
| `globals` | (3,) | `t / H`; remaining dynamic-cargo budget `(max_cargo - generated) / max_cargo`; generator will create more cargo (0/1). All in [0, 1]. |
| `plane_state` | (N, 4) | one-hot `PlaneState` (waiting, processing, moving, ready) |
| `plane_type` | (N, P) | one-hot plane type |
| `plane_location` | (N, A) | one-hot current airport (while moving: the airport it left) |
| `plane_destination` | (N, A) | one-hot destination of the current flight |
| `plane_pending_destination` | (N, A) | one-hot destination in the pending orders |
| `plane_scalars` | (N, 9) | `current_weight/W`, `max_weight/W`, `missed_cargo_weight/W` (onboard cargo past its hard deadline, unloaded at the next processing), `flight_steps_remaining/ts` (≥ 0, unbounded), `flight_progress` in [0, 1], `processing_steps_remaining/ts` (≥ 0, unbounded), queue position `(rank + 1)/N` (0 = not queued), done, has pending orders |
| `cargo_mask` | (C,) | slot occupied |
| `cargo_location` | (C, A) | one-hot airport where the item waits (zeros while on a plane) |
| `cargo_destination` | (C, A) | one-hot destination |
| `cargo_on_plane` | (C, N) | plane holding the item (on board, or being loaded/unloaded) |
| `cargo_pending_load`, `cargo_pending_unload` | (C, N) | item named in that plane's pending orders |
| `cargo_scalars` | (C, 6) | `weight/W` (bounded by the cargo generator's maximum weight, `inf` if unknown), available now, `steps_until_pickup/ts`, `soft_deadline_slack/ts`, `hard_deadline_slack/ts`, being loaded/unloaded. Slacks are `deadline - t`. |
| `airport_mask` | (A,) | slot occupied |
| `airport_scalars` | (A, 4) | `min(capacity, N)/N`, planes processing `/N`, queue length `/N`, `processing_time/ts` (unbounded) |
| `routes` | (P, A, A, 6) | per directed route: exists, available, `time/ts`, `cost/cs`, remaining disruption steps `/ts` (`mal`), expected disruption length `/ts`. Last four unbounded. |

**Bounds are accurate, not clipped to fit.** Quantities without an a-priori bound (route times and
costs, processing times, disruption counters, flight and processing remaining, and cargo weight when
the generator's maximum is unknown) have an infinite upper bound; Gymnasium's checker warns about
those, by design. Two transformations are deliberate and lossless within an episode: deadlines and
pickup times are expressed relative to `t` and clipped to `[-H, H]` (a deadline more than `H` steps
away, such as the `2**32` default, cannot affect rewards or dynamics within the episode), and airport
capacity is clipped at `N` (no more than `N` planes can use it). A cargo weight above the declared bound
raises `AdapterOverflowError` rather than being clipped.

**Slots.** Airport slots follow ascending airport ID, so sparse IDs (10, 25, 40) work. A cargo item
gets a slot when it appears (initial items and dynamic items in ID order, lowest free slot first) and
keeps it until it is delivered or misses its hard deadline; the slot is then reused. The default number
of cargo slots is the scenario's maximum number of cargo items per episode, so it cannot overflow. With
`max_cargo_slots` or `max_airport_slots` smaller than an episode needs, `reset`/`step` raise
`AdapterOverflowError`; nothing is dropped. `info["airport_slot_ids"]` and `info["cargo_slot_ids"]`
give the IDs per slot (0 / -1 for empty slots).

**Observability (not a guarantee of a Markov representation).** Together with the pending orders, the
observation includes the state that the native observation lacks: flight and processing progress,
airport queue order and capacity use, who holds cargo being loaded or unloaded, and the cargo
generator's remaining budget. This supplies more transition-relevant information than the native
observation, but it has not been proved sufficient to determine the distribution of every next
observation. In particular, horizon-clipped deadlines can later become distinguishable, and cargo
being loaded and unloaded shares a single processing indicator. Not included, by design:

* random-generator states (future cargo and disruptions stay random);
* the scenario family's fixed parameters (cargo creation rate, disruption rate and duration range,
  deadline multipliers). They are constant within a family; training on a mixture of families makes them
  hidden variables;
* queue priority: the adapter never changes it, so every plane keeps priority 1;
* cargo that has missed its hard deadline (only its weight on a plane is shown; such items cannot be
  ordered through the adapter);
* airport coordinates (route time and cost carry what the dynamics use).

Exact remaining disruption lengths (`mal`) are visible, as in the native observation; whether
planners should see them is a benchmark-design question for users to specify explicitly.

Observations and info values are new arrays at every step; changing them does not affect the
environment, and stored observations keep their values.

## Action

`MultiDiscrete`, concatenated per plane in agent order. Per plane, `2 + 2C` components:

| Component | Values | Meaning |
|---|---|---|
| issue | 0, 1 | 0 = **keep** the pending orders (the native `None`); 1 = replace them with this order |
| destination | 0..A | 0 = stay; `j` = fly to the airport in slot `j - 1` after any loading/unloading |
| load bit `i` | 0, 1 | load the item in cargo slot `i` |
| unload bit `i` | 0, 1 | unload the item in cargo slot `i` |

An issued order is exactly one native order (`priority=None`, the selected cargo lists, the
destination): the plane unloads, then loads (both while processing), then takes off. Issuing an empty
order is **hold**: it cancels pending orders. Keeping and holding therefore differ, as in the native
interface. `keep_action()` returns all zeros and `encode_action({agent: {"destination": id, "load":
[ids], "unload": [ids]}})` builds an action from native IDs.

**Granularity compared with the native interface.** The order per plane and step is the same native
batch order (several items per processing), so the adapter does not change macro-action granularity,
with three restrictions: priority cannot be set, only items with a slot (active cargo) can be ordered,
and orders can only be issued to planes that can take them (below). The adapter does **not** offer the
one-item-per-decision macro actions discussed as future design options.

**When a plane can take orders.** Only while `WAITING` (landed, before processing starts) or
`READY_FOR_TAKEOFF`, and not after the episode ended. For a plane that is `MOVING` or `PROCESSING`, any
issued order is state-invalid and is treated as keep; this avoids the native pitfall in which an
order sent during a flight silently replaces the orders queued for after landing. A `WAITING` plane that
is queued can be re-ordered until its processing starts.

### Invalid actions

*Structural* errors raise `airlift.envs.airlift_env.InvalidActionError` (a `ValueError`) before the
simulator changes: wrong shape, a value outside `0..nvec-1`, NaN or infinity, non-integral floats,
bool or non-numeric dtypes. Integral floats are accepted.

*State-invalid* parts are well-formed but not possible now. With `invalid_action="ignore"` (default)
they are dropped and counted in `info["invalid_action_parts"]`; with `invalid_action="raise"` the step
raises `StateInvalidActionError` before the simulator changes. No reward penalty is added in either mode.

| Reason | Cause | Effect when ignored |
|---|---|---|
| `busy` | order issued to a moving/processing/finished plane | the whole order is "keep" |
| `destination` | no route from the plane's airport to that airport for its type | destination 0 (stay); the rest of the order stands, and it still replaces the pending orders |
| `unload` | item not on board this plane | item skipped |
| `load` | empty slot, item not at this airport, not yet released, heavier than the plane's limit, or its hard deadline is the current step (the order is carried out at the next step, when the item is missed; 1.1.0.dev4) | item skipped |
| `claimed` | item in another plane's pending load order, or claimed by a lower-numbered plane this step | item skipped |
| `capacity` | selected loads exceed the weight limit after the selected unloads | later loads (higher slots) skipped |

Resolution order: planes in agent order; per plane, unloads, then loads in ascending slot order, each
kept while it fits. Capacity is checked conservatively (missed cargo that the simulator unloads
automatically is not counted as freed), so the simulator never refuses a load for weight. A disrupted
but existing route is a valid destination: the plane waits for it, as in the native interface.

### Action masks

`action_masks()` (also `info["action_mask"]`) is a boolean vector of length `sum(nvec)`: the legal
values of each component in order, the format `sb3_contrib.MaskablePPO` expects for `MultiDiscrete`.
Masks are per component: with masked sampling `busy`, `destination`, `load` and `unload` never occur,
but `capacity` and `claimed` still can, because a mask cannot express a joint weight limit or two planes
choosing the same item in one step.

Masks help only if the learning algorithm uses them. Stable-Baselines3's `PPO` ignores them: it samples
illegal values, the adapter drops them, and those samples carry no learning signal except that nothing
happened. `MaskablePPO` (sb3-contrib) samples only allowed values. The starter kit has both.

## Reward

```
reward_t = -( shared cargo penalty at t  +  sum over planes of movement penalty at t )
```

The native `AirliftEnv` charges every late/missed cargo penalty to *every* live plane and each moving
plane its own movement cost, so the sum of native per-plane rewards would multiply cargo penalties by
the fleet size. The adapter counts the shared penalty once. For one plane both are equal. The native
rewards are unchanged and reported in `info["native_rewards"]`, with `info["cargo_penalty"]` and
`info["movement_penalty"]`; `AirliftEnv.reward_components` holds the same decomposition natively.

The episode return is not the benchmark score. The score (`env.airlift_env.metrics.score`) scales
lateness per item and cost by route diameter and capacity; compare policies by score and the cargo
outcome, not by adapter return.

## Episodes and seeding

* `terminated`: all cargo is delivered or missed and no more will be generated
  (`AirliftEnv.episode_end_reason() == "completed"`).
* `truncated`: `max_cycles` reached first (`"truncated"`). When both happen at the same step, the
  episode is terminated, as in the runner's `completed` status.
* `step()` after the end raises `RuntimeError`; call `reset()`.
* `reset(seed=s)` calls `AirliftEnv.reset(seed=s)`; it reproduces the same episode whether or not the
  environment was used before (this needed the reseeding fix below). `reset()` without a seed continues
  the simulator's random stream. `options` must be empty or `None`.

## Not supported

Rejected explicitly or not implemented:

* `pickuponly=True` environments (`ValueError`).
* Rendering through the adapter (`render_mode` is always `None`); use `env.airlift_env.render(...)`.
* Setting queue priorities, event-driven step skipping, per-plane (decentralised) observation or reward,
  and PettingZoo 1.24+/Gymnasium multi-agent APIs.
* Varying fleet size, plane types or slot counts within one adapter: spaces are fixed at construction
  from the world generator; build one adapter per scenario family.
* Large maps: `routes` has `P * A * A * 6` entries (540,000 for 300 airports and one plane type). The
  adapter targets small and medium scenarios; a sparse edge-list encoding is future work.
* Vectorised environments beyond what a library builds from independent adapters (each adapter owns one
  `AirliftEnv`; `AirliftEnv` objects must not be shared).

## Research comparison implications

* Results produced through the adapter use the same simulator dynamics, cargo outcomes and score as
  native planners on the same scenario seeds; report `metrics.score` and the cargo outcome, the
  observation version and the airlift version.
* RL training seeds and evaluation seeds must be kept apart, and benchmark held-out seeds must not be
  used during development.
* Planners that keep their orders between decisions and adapter policies act at the same granularity
  (one native order per plane per decision), but adapter policies cannot change priorities.

## Native environment changes

Found while checking the native environment for RL use (tests: `airlift/tests/test_rl_readiness.py`,
`test_gymnasium_adapter.py`, `test_render_window.py`):

1. **Reseeding kept cached random draws (behaviour fix).** `EventIntervalGenerator` (disruption
   durations) and `EventGenerator` (dynamic cargo arrivals) cache 1,000 draws and did not discard them
   when re-seeded, so `reset(seed=s)` on a reused environment gave different disruptions and cargo
   arrivals from a fresh environment with the same seed. Found by Gymnasium's step-determinism check.
   Fresh environments are unaffected: the golden trajectories and all 150 development-benchmark
   episodes are identical to `a22f778` apart from the version string and timing. Runs that reset one
   environment repeatedly with explicit seeds now produce what a fresh environment would.
2. **Space declarations (contract change).** Weights, deadlines, earliest pickup times and processing
   times were declared `Discrete(10000)`, `Discrete(100000)` and `Discrete(1000)`, so
   `observation_space.contains` rejected valid data: float weights, the `2**32` default deadlines and
   long episodes. They are now `airlift.envs.spaces.Number` (finite reals in `[0, inf)`, integral where
   the quantity is). `flatdim` of these fields is 1 instead of a one-hot of up to 100,000 entries. Plane
   type IDs were declared `Discrete(number of types)`, which rejected sparse IDs; the bound is now the
   largest ID + 1.
3. **Spaces of a loaded, finished environment.** The per-instance space cache was built from
   `self.agents`, which is empty after an episode ends; after pickling, `observation_space(a)` raised
   `KeyError`. It is now built from `possible_agents`.
4. **Additive:** `AirliftEnv.transition_state()` (flight/processing progress, queue order, capacity use,
   cargo being loaded/unloaded, missed cargo on board, cargo-generator budget), `episode_end_reason()`
   (`completed`/`truncated`/`pickup_complete`), `reward_components` (the shared/per-plane split of the
   last step's rewards) and `ObservationHelper.snapshot()` (a deep copy including the live route graphs).
5. **Renderer** (review of `a22f778`, whose re-entry guard and deferred resize are kept): closing the
   window now also forgets its last frame and any pending resize, so a window opened later does not
   repaint a stale frame. Tested without opening a window.

6. **Terminal cargo lifecycle (1.1.0.dev4, behaviour fix).** Found by the fixed 200-case policy sweep
   (`scripts/validate_policy_episodes.py`): the simulator accepted loads of
   delivered cargo (RandomAgent reloaded delivered items at their destination and flew them away while
   they still counted as delivered) and of missed cargo. Such loads are now refused, and
   `cargo_at_current_airport` lists only cargo that can be picked up. The adapter's observation layout
   (`airlift-centralized-v1`) is unchanged; its load mask additionally excludes items whose hard deadline
   is the current step. Delivered items could not be selected through the adapter before either (only
   active cargo has slots), but adapter episodes can differ from 1.1.0.dev3 where a plane was ordered to
   load an item at its deadline step. Tests: `airlift/tests/test_cargo_lifecycle.py`.

Re-checked without finding a defect: the terminal step's reward (penalties of the final step are
included before agents are removed), termination versus truncation (now exposed by
`episode_end_reason`), structural action validation before state changes (NaN/infinite/non-integral
values raise `InvalidActionError`), and observation snapshots (only the route graphs are shared, as
documented).
