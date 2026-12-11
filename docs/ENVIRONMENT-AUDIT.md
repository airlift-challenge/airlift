# Environment audit (1.1.0.dev2)

Scope: [ENVIRONMENT-AUDIT-SCOPE.md](ENVIRONMENT-AUDIT-SCOPE.md). Baseline: commit `95c7fa6`
(`1.1.0.dev1`). Exact commands and results: [ENVIRONMENT-AUDIT-VALIDATION.md](ENVIRONMENT-AUDIT-VALIDATION.md).

Each finding below was reproduced against the baseline before it was changed. "Inspected" means
the conclusion comes from reading the code only; everything else has an executable reproducer
or regression test (`airlift/tests/test_environment_audit.py` unless another file is named).

## Summary

* 18 findings fixed (F1–F14, F17–F20; several cover more than one defect) and two additive
  observation features (F15, F16). F19 and F20 were added after independent review. The package version is now `1.1.0.dev2`.
* Two fixes change results of runs that worked before: per-step **rewards** (F1) and **episode
  length/status** for dynamic-cargo episodes that finish early (F13). Neither changes plane
  movements, cargo outcomes, missed counts or scores in any golden or development-benchmark
  episode. Other behaviour changes affect only paths that crashed or were plainly wrong before:
  repeated reset (F2), hard-coded and static airports (F3, F4), space membership (F5, F6),
  malformed actions (F8), stepping after the end (F12) and the `expected_mal_steps` value (F14).
* Three additive interface changes: `globalstate["time_step"]`, a per-airport
  `processing_time` node attribute, and two new `ObservationWarnings` members.
* One deliberate compatibility change: observations returned by `reset()`/`step()` are now
  snapshots rather than one dictionary updated in place (F10), except the `route_map` graphs, which
  remain a live view shared with the environment. Code that kept the `reset()` observation and
  expected it to change will now see the old values (but current route graphs).
* Two further behaviour changes from review: the local evaluator refuses metadata whose reference
  scores make normalisation undefined (F19), and `ActionHelper.sample_valid_actions` /
  `AirliftEnv.sample_valid_actions` now respect the weight limit by default (F20). `RandomAgent`
  opts into the legacy sampler, so its seeded trajectories and the golden results are unchanged.
* Not fixed (documented under Remaining defects): graph-space flattening, some declared space
  bounds, and the hidden in-flight/processing/queue state. (1.1.0.dev3 corrects the bounds and exposes
  the hidden state through the opt-in `transition_state()`; see [RL-INTERFACE.md](RL-INTERFACE.md).)

## Severity scale

* **High**: wrong results (rewards, outcomes, scores) or a crash/corruption on a supported path.
* **Medium**: wrong results or crashes on less common but legitimate paths (repeated reset,
  hard-coded scenarios, remote evaluation of some scenarios), or contracts that silently lie.
* **Low**: robustness, diagnostics, resource use.

## Findings and fixes

### F1. Late penalty charged after delivery (High, rewards)

*Evidence.* `AirliftEnv.step` charged `REWARD_CARGO_LATE_PENALTY` to every agent at every step
`t > soft_deadline` for every cargo item that was not missed, whether or not it had been
delivered. An item delivered on time at step 8 with soft deadline 10 cost every agent -1 per step
from step 11 until the episode ended. In the golden `small/shortest` episode (all 11 items
delivered on time, lateness 0) the total reward was -3960.22, of which -3960 was this bug.

*Fix.* `AirliftEnv._cargo_penalty` defines the per-step cargo penalty exactly. For soft deadline
`s`, hard deadline `h` and step `t`:

| Condition at step `t` | Penalty to every live agent |
|---|---|
| `s < t <= h` and not delivered before `t` (delivery *at* `t` is still charged) | `REWARD_CARGO_LATE_PENALTY` (1) |
| `t == h + 1` and not delivered | `REWARD_CARGO_MISSED_PENALTY` (10), once |
| otherwise (on time, delivered earlier, or after the miss) | 0 |

Summed over an episode, the late penalties equal `cargo_lateness` for a delivered item and `h - s`
for a missed item (lateness in the score is 0 for missed items; that asymmetry is upstream design
and unchanged). Tests: exact per-step reward lists for on-time, late and missed items, and an
episode-level identity for RandomAgent and ShortestPath on a disrupted dynamic scenario.

*Compatibility.* Rewards change; nothing else does. Golden `small/shortest` reward total
-3960.221 → -0.221 and `small/random` -18046.864 → -9142.864; `demo/shortest` is unchanged (it
ends at step 3606, before the earliest soft deadline 6780). A new per-step "dynamics" hash (dones,
cargo, planes, routes) is identical to the baseline for all three cases, as are actions, steps,
scores and missed counts. Score, metrics other than the two reward totals, and the benchmark do
not use rewards. The previous missed-cargo fix (missed cargo stays missed) is re-validated by the
existing `test_invariants.py` boundary tests.

### F2. Reset compared new cargo with the previous episode's clock (High, repeated reset)

*Evidence.* `reset()` called `mark_cargo_delivered()` before setting `_elapsed_steps = 0`. After a
60-step episode, a reset flagged new cargo with hard deadline 20 as `missed_hardeadline`; that
flag blocks delivery, so the item could never be delivered in the new episode.
`total_steps_in_episode` (metric `total_steps`, `max_seconds_to_complete`) was never reset either.

*Fix.* Both counters are cleared first. Test: a reused environment now reproduces a fresh one
(rewards and all metrics). Fresh-environment trajectories are unaffected, so benchmark and golden
results are unchanged; the local evaluator loads a fresh environment per scenario.

### F3. `HardcodedAirportGenerator` reused airport objects across resets (Medium)

*Evidence.* `generate()` returned the template airports themselves: after two resets airport 1
held two cargo objects (one per episode), and queues/processing sets also carried over. The test
helper worked around it with a subclass. `drop_off_area=None`/`pick_up_area=None` (the defaults)
raised `AttributeError`. Sparse airport IDs (e.g. 10 and 40) gave `max_airports = 2`, so
`Discrete(3)` destination spaces could not express them. `processing_time` was `None`, which
`scenario_info` reported.

*Fix.* `Airport.fresh_copy()`; the generator returns fresh copies on every call, defaults the areas
to `EmptyArea()`, sets `max_airports` to the largest ID, and sets `processing_time` to the airports'
common value (the largest if they differ; see F15). Tests: two resets produce identical episodes and
the template stays empty; sparse IDs fit the spaces.

### F4. `static_airports=True` had no effect (Medium)

*Evidence.* `AirliftWorldGenerator.generate` tested `self.airports`, an attribute only ever set to
`None`; the generated airports were stored in `self._airports`. Every reset generated a new layout.

*Fix.* The check uses `_airports`. Kept airports are a template; each episode gets fresh copies
(the same aliasing as F3 would otherwise appear). `seed()` discards the template, so seeded resets
behave as before. Test: unseeded resets keep the layout with new objects and no leftover cargo.

### F5. `spaces.NamedTuple` sample/contains/equality/unflatten (Medium)

*Evidence.* `sample()` passed a generator as the first field (`TypeError` for every multi-field
tuple); `contains([..])` did the same; `__eq__` tested `isinstance(other, self.namedtuple)`, so two
identical spaces compared unequal; `unflatten` (inherited from `Tuple`) returned a plain tuple.

*Fix.* Unpack fields; compare spaces; register `unflatten` returning the named tuple. Flattening
was already correct through gym's `Tuple` handlers.

### F6. `spaces.List` and `spaces.DiGraph` contracts (Medium)

*Evidence.* `List` had no `__eq__` (identity only) and no `unflatten`; `flatten` silently wrote past
`maxsize` into a too-small array (raised a NumPy broadcast error). `DiGraph.contains` checked only
`type(x) == nx.DiGraph and len(x.nodes) < nnodes`: a graph with node ID 100 was "in" `DiGraph(3)`,
while a graph with exactly `nnodes` valid nodes was rejected; attributes were not checked. Half of
the observed route edges lacked the declared `expected_mal_steps` attribute (F14).

*Fix.* `List.__eq__`, `List` unflatten (inverse of the NaN-padded encoding), a clear error for
oversized lists, and `flatten_space(List)` raising with an explanation (a NaN-padded vector is not
a member of any `Box`). `DiGraph`: `nnodes` is documented and enforced as an exclusive bound on
integer node IDs; declared node and edge attributes must be present; `MultiDiGraph` and non-graphs
are rejected; `__eq__`, and explicit `NotImplementedError` with guidance for `sample`, `flatdim`,
`flatten`, `unflatten`, `flatten_space`. A test checks that the state and every observation are
inside their declared spaces at every step of a disrupted dynamic RandomAgent episode.

### F7. Helper defaults, shared RNG and in-place sorting (Medium)

*Evidence.* `ActionHelper.__init__(np_random=seeding.np_random()[0])` created one generator at
import time shared by every helper; `process_action(cargo_to_load=[], ...)` returned the default
list object itself, so appending to one action changed the next; `_sample_cargo` sorted the
observation's lists in place; `AirliftEnv.sample_valid_actions()` called the instance method on the
class and always raised `TypeError`.

*Fix.* Fresh generator per helper; new lists (also for a single NumPy integer ID); sort a copy;
`sample_valid_actions()` uses a helper seeded from the environment's action seed and samples only
live agents. Test: a full episode driven by `env.sample_valid_actions()` is reproducible. (This
finding originally left the sampler ignoring weight; F20 makes it capacity-aware.)

### F8. Malformed actions crashed mid-step and left the episode half-advanced (High)

*Evidence.* A missing key or a non-dict action raised `KeyError`/`TypeError`; a nonexistent
destination raised `KeyError` *after* time had advanced, routes had been disrupted and dynamic cargo
generated (elapsed 0 → 1 with the step aborted). An action dictionary omitting a live agent raised
`KeyError`. `check_priority_for_none` modified the caller's action dictionaries.

*Fix.* `step()` first validates and normalises every action (`_normalize_actions`) and only then
changes state. Contract:

* **Errors** (`InvalidActionError`, a subclass of both `ValueError` and `TypeError`; the episode is
  unchanged): `actions` not a dict or `None`; agent IDs outside `possible_agents`; an action that is
  not a dict or `None`; missing keys; non-integer priority/destination/cargo IDs (bools rejected;
  NumPy integers and integral floats accepted and converted); cargo fields that are not a list,
  tuple, set, frozenset or one-dimensional array. `step()` before `reset()` raises `RuntimeError`.
* **Normalisation**: `None` for the whole dictionary, for an agent, or an omitted live agent all
  mean "keep the current orders"; `priority=None` means "keep the plane's current priority" (the
  helpers produce it, so helper actions are deliberately *not* members of `action_space`, which
  describes normalised actions); keys of done agents are ignored; extra keys are ignored.
* **Warnings** in `info[agent]["warnings"]` (semantics, unchanged in kind): unknown cargo, cargo not
  at the airport or not on board, weight limit, unavailable or unreachable route, and now a
  nonexistent destination (dropped like an unreachable one) and a priority outside `0..9` (still
  applied, as before).

The caller's action objects are never modified. Tests cover eight malformed shapes (state
fingerprint, including the route RNG, unchanged), omitted agents, NumPy values, caller immutability
and the new warnings.

### F9. `is_action_valid` crashed on malformed input and mis-handled IDs (Low)

*Evidence.* `KeyError` on a missing key; `priority=None` (every helper action) reported as
`PRIORITY_OUT_OF_BOUNDS`; destination bounds compared with the node *count*, wrong for sparse IDs;
duplicates not reported.

*Fix.* Returns `MALFORMED_ACTION` instead of raising, accepts `priority=None`, checks destination
membership in the route graph, and reports `DUPLICATE_CARGO` (new enum members 9 and 10).
`test_valid_actions.py::valid_priority` had passed only because the observation it validated
against had been emptied in place by an earlier helper in the same test (see F10); it now checks
real priority bounds.

### F10. Observations aliased simulator data and each other (High for RL replay; Medium otherwise)

*Evidence.* Every `reset()`/`step()` returned the *same* dictionary objects, updated in place, so a
stored observation silently changed on the next step (a replay buffer holds N references to one
object). `obs[a]["next_action"]` was the simulator's own pending-order dictionary: editing it
changed what the plane did next.

*Fix.* Each step builds new observation, agent and global-state dictionaries and lists;
`next_action` is a copy. Test: tampering with every list and the `next_action` of each observation
leaves an 80-step ShortestPath trajectory identical; a stored observation keeps its values for 30
further steps.

*Retained borrowed view.* The `route_map` graphs are still the same objects, updated in place every
step (copying every route graph at every step would dominate step time). They are a live,
read-only view: copy them (`graph.copy()`) to keep history; editing them does not affect the
simulation but corrupts the caller's own view. `CargoObservation`/`PlaneTypeObservation` are
immutable named tuples. Cost: `env.step` on the demo episode went from 0.58 s to 0.66 s per 3,606
steps (about +20 µs per step), small against policy time.

*Compatibility.* Code that held the `reset()` observation and expected it to update must use the
returned or `env.observe()` observation instead. The runner, evaluators, baselines and examples
already did.

### F11. Metrics and `env_info` crashed without cargo (Medium)

*Evidence.* `metrics` divided by `total_cargo_generated` and by each plane type's total diameter:
`ZeroDivisionError` for an episode without cargo, and for a plane type without routes or planes.
`env_info.max_soft_deadline` used `max()` of an empty sequence (`ValueError`). The local evaluator
divided missed deliveries by cargo generated.

*Fix.* A plane type that never flew adds no scaled cost; with zero cargo the cost is scaled as for
one item (so flying without cargo still scores > 0); `max_*_deadline` is `None` without cargo; the
evaluator uses `max(total, 1)`. Unchanged whenever there is cargo and every plane type flies.

### F12. Stepping after the episode ended kept simulating (Medium)

*Evidence.* After all agents were done, `step()` warned but still advanced time, disrupted routes,
generated cargo and changed `metrics` (pending cargo lateness, `total_steps`).

*Fix.* It warns and returns the final observation, empty rewards and the final dones without
changing anything. Test: state fingerprint and metrics are identical before and after.

### F13. Dynamic-cargo episodes idled to `max_cycles` after generation stopped (Medium, termination)

*Evidence.* `DynamicCargoGenerator` stops creating cargo after 90% of `max_cycles`, but
`will_generate_more_cargo()` still answered "yes" while fewer than the maximum had been created.
An episode whose cargo was all resolved at step 901 of 1000 ran 99 idle steps and the runner
reported it as `truncated`.

*Fix.* The generator reports that it is closed after the cut-off; such an episode ends at the first
step after it and is `completed`. *Compatibility:* episode length, `total_steps`, status and any
per-step rewards for those idle steps change for affected episodes. None of the golden or
development-benchmark episodes is affected (all their dynamic cargo is created before the cut-off).

### F14. `expected_mal_steps` missing, wrong type and wrong value (Medium, observation; remote)

*Evidence.* Set only on the reverse edge of each route; for `NoEventIntervalGen` it was a *bound
method* (a plain method overrode the base-class property), which made remote evaluation fail to
serialise observations of any scenario with disruption-free routes (`TypeError: can not serialize
'method' object`). The value `(max - min) / 2` was not the mean of the drawn durations, which are
uniform on `min + 1 .. max` (the docstring said `min .. max`).

*Fix.* Set on both directions; a property returning 0 for no disruptions; value
`(min + 1 + max) / 2`; docstring corrected. Durations themselves are unchanged. Test: 20,000 draws
match the reported mean.

### F15. Heterogeneous airport processing times were unobservable (Low, additive)

`scenario_info[0].processing_time` reports one generator-level number. Hard-coded and
capacity-updated scenarios can have different processing times per airport, which policies could
not see. Each route-map node now carries `processing_time`. (`StaticCargoGenerator` still computes
deadlines from the first airport's processing time; see Remaining defects.)

### F16. The current step was not observable (Low, additive)

Deadlines and earliest pickup times are absolute step numbers, but the observation had no clock;
`DeadlineAware` counts steps itself. `globalstate["time_step"]` (with `Discrete(max_cycles + 1)` in
the state space) now carries the number of steps taken.

### F17. Environments were never garbage collected (Low, resources)

*Evidence.* `state_space`, `observation_spaces`, `action_spaces` and the per-agent accessors were
cached with `functools.lru_cache`, whose cache is global and holds `self`: every environment ever
created stayed alive (a weak reference survives `del` and `gc.collect()`). The benchmark creates one
environment per episode.

*Fix.* A per-instance cache, excluded from pickles (a loaded environment rebuilds its spaces, as
before).

### F18. Smaller fixes

* `HardcodedCargoGenerator` rejects duplicate cargo IDs and reports `cargo_id_bound = max(id) + 1`,
  which the spaces use for sparse cargo IDs (previously `Discrete(number of items)`).
* `HardcodedAirportGenerator` rejects duplicate or non-positive airport IDs: 0 is `NOAIRPORT_ID`,
  the "no destination" value, so an airport with ID 0 could never be flown to.
* The local evaluator's missed-delivery percentage no longer divides by zero without cargo (F11).
* `test_golden_trajectories.py` now records a reward-free "dynamics" hash next to the full hash, so
  a reward-only change can be shown to leave the simulation untouched.

### F19. Evaluator normalisation undefined for equal or non-finite reference scores (Medium)

*Evidence.* `LocalEvaluationService.env_step` computes each episode's normalised score as
`(random_score - score) / (random_score - baseline_score)`. With equal reference scores in
`metadata.csv` the first finished episode raised `ZeroDivisionError` after episodes had run and
`scores.txt` had been written. Non-finite reference scores gave meaningless results without an
error: NaN in either score, or an infinite random score, made the normalised score NaN and so the
overall score NaN; an infinite baseline score with a finite random score made every episode score 0
regardless of the policy. `generate_scenario` removes equal-score scenarios only when
`discard_if_random_not_worse` is on, and hand-written or edited metadata is not checked at all.

*Fix.* The metadata is validated at construction, before any episode runs or any file is written.
Equal or non-finite reference scores raise `ValueError` naming the scenario (test ID, level ID,
file). The normalised score is undefined for such a scenario, so the evaluator neither invents a
value (0, 1) nor skips the episode, which would silently change what the overall score sums.
Valid metadata is scored exactly as before. Tests: `test_evaluator_reference_scores.py` (equal,
NaN, infinite, and an ordinary pair whose normalised score is checked against the formula).

### F20. Random action sampling ignored plane capacity (Medium)

*Evidence.* `ActionHelper.sample_valid_actions` kept each cargo item with probability 1/2 without
looking at weight, so on full planes or with heavy cargo it returned actions that `is_action_valid`
rejects with `AGENT_MAX_WEIGHT_EXCEEDED` (F7's test allowed exactly that warning). Its name promised
valid actions.

*Fix.* `sample_valid_actions(observation, *, respect_capacity=True)`. By default sampled loads are
kept, in ascending cargo-ID order, only while they fit in
`max_weight - current_weight + weight of the sampled unloads`, which is how the environment applies
an order (unload first, then load). Weights come from `globalstate["active_cargo"]`. Onboard cargo
whose weight is not listed there frees no capacity, as in `is_action_valid`. Cargo to load whose
weight is not listed is not loaded, which is stricter than `is_action_valid` (it counts such cargo
as weightless): in practice this is cargo past its hard deadline that still waits at an airport and
so appears in `cargo_at_current_airport` but not in `active_cargo`. Every returned action passes
`is_action_valid`. Neither the observation nor its
lists are modified. `AirliftEnv.sample_valid_actions()` uses the default. `respect_capacity=False`
is the documented legacy sampler; `RandomAgent` uses it explicitly, so its seeded trajectories,
`random_score` values and the golden hashes are unchanged (the golden test was not edited). Both
modes consume the same random numbers in the same order, so they return the same unloads and
destination, the capacity-aware loads are a subset of the legacy loads, and the actions are identical
whenever capacity does not bind and all sampled loads have observable weights.

*Behaviour change.* `AirliftEnv.sample_valid_actions()` and direct callers of
`ActionHelper.sample_valid_actions` without the keyword get different actions when capacity binds
(fewer loads), and from then on different trajectories. Tests in `test_environment_audit.py`:
full plane, mixed weights, simultaneous unload and load, unknown weights, mode equivalence when
capacity does not bind, seeded determinism, no mutation, `RandomAgent` still sampling the legacy
way, and a 150-step two-plane static-cargo episode in which the legacy sampler would have exceeded
the weight limit but every `env.sample_valid_actions()` action is valid and the environment issues
no weight-limit warning. (In the disrupted 120-step scenario of the existing reproducibility test
the weight limit never binds; the only differences there are skipped loads of missed cargo.)

## Action contract (as implemented)

Per agent, a dictionary (or `None`):

| Field | Type / range | Meaning |
|---|---|---|
| `priority` | int `0..9`, or `None` | Queue priority at airports: the **lower number is served first**, ties by arrival order; changing it while queued re-queues the plane behind others of its new priority. `None` keeps the current value (initially 1). **0 means "hold" only for a plane in `WAITING`** (it does not join the queue); a `READY_FOR_TAKEOFF` plane with cargo orders and priority 0 does queue, with top precedence (inspected). |
| `cargo_to_load` | list of cargo IDs | Load from the current airport when processing starts; unavailable items (not here, not yet released, over the weight limit) are skipped with a warning. |
| `cargo_to_unload` | list of cargo IDs | Unload when processing starts. Cargo past its hard deadline is unloaded automatically. |
| `destination` | airport ID, 0 = none | Take off when `READY_FOR_TAKEOFF` and the route is available. |

Persistence and timing (from `EnvAgent.step` and a traced episode):

* The environment stores the normalised action as the plane's **pending orders**
  (`obs["next_action"]`). `None` re-uses them. Cargo lists are cleared once processing starts;
  the destination is cleared at take-off or if unreachable/nonexistent. While the processing queue
  or capacity blocks a plane, its cargo orders stay pending and are retried every step. A route
  that is disrupted keeps the destination pending (the plane waits).
* An explicit action **replaces** the pending orders in every state, including `MOVING` and
  `PROCESSING`, where it has no immediate effect. Sending a no-op during a flight therefore cancels
  orders queued for after landing; send `None` to keep them.
* Conditional structure: cargo fields and destination in one action mean "process, then fly"
  (processing first; the destination stays pending). A plane must be at an airport to process;
  arrivals are `WAITING`, and processing always passes through the queue, even with
  `processing_time = 0`.
* Timing: a flight over an edge with `time = T` occupies `T + 1` steps (`MOVING` from the take-off
  step); processing occupies `processing_time + 1` steps. Delivery is recorded at the step the
  unloading finishes.
* Simultaneous actions are applied in agent order (`a_0`, `a_1`, ...). Two planes loading the same
  item: the first to start processing gets it, the other gets a "not at airport" warning.
* `no-op` vs `None`: `noop_action()` replaces the pending orders with "nothing"; `None` keeps them.
  `ObservationHelper.needs_orders` tests whether the pending orders are a no-op.

Suitability:

* **Heuristics / optimisation**: workable. Orders persist, so a planner acts only on decision
  events (`needs_orders`), and the global state exposes everything a centralised planner needs except
  the hidden state listed below. Legality is mostly checkable in advance with `is_action_valid`;
  queue position and capacity are not.
* **RL**: hard as shipped. Per agent the space is `destination (n+1) × 2^k load subsets × 2^m unload
  subsets × 10 priorities`, with variable-size `List` fields that gym's samplers and most RL
  libraries cannot handle (`List.sample` also draws duplicates). Masks must be built from
  `available_routes`, `cargo_at_current_airport` and `cargo_onboard`. Most steps are irrelevant
  (planes in flight or processing), and actions given then overwrite pending orders. Agents act
  simultaneously. Rewards are not one identical team reward: each step's reward is the shared cargo
  penalty (every late or missed penalty is charged to every live agent) plus that plane's own
  movement cost while it is flying, so agents' rewards differ by their movement costs.

## Observation contract (as implemented)

`obs[agent]` (one entry per agent; agents that are done keep their last entry):

| Key | Content |
|---|---|
| `state` | `PlaneState`: 0 waiting, 1 processing, 2 moving, 3 ready for takeoff |
| `current_airport` | airport ID; while moving, the airport it took off from |
| `destination` | airport ID while moving, else 0 |
| `cargo_onboard` | cargo IDs on board (not those being loaded/unloaded during processing) |
| `cargo_at_current_airport` | released cargo at the airport; `[]` while moving |
| `current_weight`, `max_weight` | weight on board, plane-type limit |
| `plane_type` | plane type ID |
| `available_routes` | destinations reachable now (undisrupted) from `current_airport` |
| `next_action` | copy of the pending orders |
| `globalstate` | the global state below (the same object for every agent of a step) |

`globalstate` (also `env.state()`):

| Key | Content |
|---|---|
| `route_map[plane_type_id]` | `nx.DiGraph`. Nodes: `airport` (ID), `pos`, `working_capacity`, `processing_time` (new). Edges: `cost`, `time`, `plane_type`, `route_available`, `mal` (remaining disruption steps), `expected_mal_steps`. Live view (see F10). |
| `active_cargo` | `CargoObservation` for every item not yet delivered or missed: `id, location` (airport ID, **0 if on any plane**), `destination, weight, earliest_pickup_time, is_available, soft_deadline, hard_deadline` |
| `event_new_cargo` | items created at this step |
| `agents` | every agent's observation fields (without `globalstate`) |
| `plane_types` | `(id, max_weight)` |
| `scenario_info` | `[ScenarioObservation(processing_time)]`, the generator setting |
| `time_step` | steps taken (new) |

Information structure:

* **Not partially observable between agents.** Every agent receives the full global state, including
  all other planes' positions, cargo and pending orders. It is a centralised, fully shared
  observation; the "multi-agent" aspect is in action decomposition and in the partly shared reward
  (shared cargo penalties, per-plane movement costs).
* **Missing current state** (this is what makes observations non-Markov): progress of a flight
  (`elapsed_flight_time`; inferable from history and edge `time`), processing time left, airport
  queue order and the number of planes processing (capacity use). These are part of the present
  configuration and change what happens next, so `state()` is not a Markov state. Queue length
  alone would not be enough: the next plane served depends on queue order and priority.
* **Unpredictable future draws** (not by themselves a Markov violation): future dynamic cargo and
  new disruptions are drawn from the generators' RNGs. A Markov observation must determine the
  *distribution* of the next state, not its realisation, so it need not expose RNG states or future
  draws, provided the generators' parameters are fixed per scenario and the draws do not depend on
  unobserved history. (Exposing the RNG state would make the environment deterministic given the
  observation, which is a different and stronger property.) Which plane holds a cargo item is
  inferable from `agents`.
* **Leakage of future information**: `mal` reveals the exact remaining duration of each disruption,
  while `expected_mal_steps` gives its mean. This is upstream design; whether planners should see
  exact durations is a benchmark-design decision.
* **Bounds** (see Remaining defects): the declared spaces are only valid when deadlines and times
  stay below 100,000, weights below 10,000 and processing times below 1,000.

## Remaining defects and limitations (not fixed)

1. **Graph-space flattening** (`test_flatten_unflatten.py`, strict xfail). Raising is deliberate: a
   fixed-size encoding requires decisions this audit should not make silently (see the design note
   below).
2. *(Fixed in 1.1.0.dev3, see [RL-INTERFACE.md](RL-INTERFACE.md#native-environment-changes): these
   fields are now `Number` spaces.)* **Declared bounds that real data can exceed.** `CargoInfo` defaults soft/hard deadlines to `2**32`
   (outside `Discrete(100000)`); generated deadlines exceed 100,000 when `max_cycles` and the
   multipliers are large; `max_weight`/`weight` are floats in some scenarios while declared
   `Discrete`; the `mal` attribute is not bounded. `observation_space.contains` reports `False` in
   those cases. Repro: `test_hardcoded_airport_generator_defaults_and_sparse_ids` passes only with
   explicit deadlines. Fixing needs a decision on space types (e.g. `Box`), which would change
   flattening and RL wrappers: a major-version change.
3. **`StaticCargoGenerator` deadlines assume uniform processing times** (`routemap.airports[0]`).
   Changing it changes generated deadlines and therefore every seeded scenario.
4. *(Fixed by F19.)* Evaluator normalisation by zero: `LocalEvaluationService` now rejects such
   metadata at construction.
5. **Termination signal.** `dones` merges termination and truncation (PettingZoo 1.18 API);
   1.1.0.dev3 adds `AirliftEnv.episode_end_reason()` and the Gymnasium adapter reports them separately. The
   runner distinguishes them (`completed`/`truncated`); a migration to `terminations`/`truncations`
   belongs to the planned Gymnasium/PettingZoo migration. At `max_cycles`, undelivered cargo whose
   hard deadline has not passed is "pending", not missed.
6. **Shared cargo penalties, no per-agent credit for cargo** (only movement cost is per plane), and
   the missed-item lateness asymmetry (F1) are upstream design, kept for comparability.
7. `FlatArea.get_grid_mask` uses `functools.lru_cache` on methods (bounded at 128 entries per method;
   minor retention).
8. Saved environments and scenario files are pickles; only load trusted files (unchanged).

## Improvement options

Classified as **now** (delivered here), **additive** (safe without breaking callers) or **major**
(needs a version bump and comparison evidence).

### Correctness and contracts

* now: F1–F18.
* additive: an opt-in `strict_actions` flag that turns semantic warnings into errors for debugging.
* major: replace `Discrete` bounds on times/weights with `Box` (Remaining 2).

### Learning interfaces

* additive: expose the hidden state per plane, e.g. `flight_steps_remaining`,
  `processing_steps_remaining`, and per airport `planes_processing`/`queue_length`, as new keys
  (observation-space change, but no existing key changes).
* additive: an **action-mask helper** returning fixed-size boolean masks indexed by airport and cargo
  ID (`destination_mask[max_airports+1]`, `load_mask[cargo_id_bound]`, `unload_mask[...]`).
* additive: a **factored macro-action wrapper**: one decision per idle plane among
  `{wait, fly to j, load i, unload i}` (a single `Discrete(1 + A + 2C)` with a mask), translated to the
  native action and using `None` while a plane is busy. This removes the subset explosion and the
  overwrite pitfall. It changes the decision granularity (one item per order), so it must be compared
  against the native interface before being used for benchmark claims.
* not delivered by F20: F20 only makes the existing random sampler capacity-aware. The broader
  action redesign (wrappers, masks, a native action space that encodes capacity, and the
  Gymnasium/PettingZoo API) remains future work as listed here.
* additive: an **event-driven wrapper** that advances the simulation until some plane needs orders
  (removing thousands of no-op steps), returning the elapsed steps and accumulated reward.
* major: Gymnasium/PettingZoo migration with `terminations`/`truncations`, `Sequence`/`Graph` spaces
  and per-agent observation option; keep a compatibility adapter and comparison tests.

### Graph representation (design, not implemented)

A fixed-size encoding needs: a stable node order (airport ID `0..max_airports`, row 0 unused), a
mask for absent airports/edges, per-plane-type adjacency tensors `[P, N, N, F_e]` for
`cost, time, route_available, mal, expected_mal_steps` plus a presence channel, and node features
`[N, F_n]` for `working_capacity, processing_time, pos`. Open decisions: scaling of unbounded values
(`mal`, cost), whether `mal` should be visible, and handling `N` in the hundreds (dense `N²` tensors
are 90,000 entries per channel at 300 airports, so an edge-list representation with padding
`[E_max, F_e]` and indices is likely better for GNNs). Until those are decided, `flatten` raises with
an explanation rather than produce a misleading vector.

### Benchmark difficulty

* Add scenarios where congestion and disruption interact (single-capacity hubs, longer
  disruptions), chosen before looking at policy rankings, as the roadmap already notes.
* Report reward-based metrics only alongside scores, and mark which version produced them (F1).

### Performance

* Per-step observation building is O(cargo + agents + edges); the route-graph live view keeps it
  cheap. Measure before optimising further (benchmark timing is recorded per episode).

### Usability, replay and documentation

* additive: a `snapshot()` helper that deep-copies an observation including the route graphs, for
  replay and debugging.
* Publish this action/observation contract on the documentation site, replacing older prose.
