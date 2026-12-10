# Independent environment review

Reviewed by Codex, 2026-12-10, against Opus implementations `687c64b` and `00812d9`.
The audit fixes and follow-up are accepted with the limitations below. This is a source-level review and
local validation, not a claim of exhaustive simulator correctness.

## Evidence and disposition

The reviewer independently ran `.venv\Scripts\python.exe -m pytest airlift/tests -q`:
181 passed, 4 skipped, 2 expected failures in 46 seconds on Windows/Python 3.12.
The reviewer also ran the remote tests with fakeredis: 3 passed. A final test-only
correction makes the evaluator case actually exercise random outperforming baseline
(a negative denominator); its focused suite passes all 6 cases.
The expected failures are graph flattening. The audit's additional platform,
wheel, benchmark and baseline-comparison evidence is implementation-agent evidence;
see `ENVIRONMENT-AUDIT-VALIDATION.md` for its scope.

The reward correction, reset isolation, pre-step structural validation, copied
pending actions, and instance-owned space caches address concrete defects. The
reward-free golden hashes are useful evidence that the reward correction preserves
the covered trajectories; three episodes cannot prove equivalence for every scenario.

Follow-up requested from Opus and verified in `00812d9`:

1. Reject equal or nonfinite evaluator reference scores before evaluation begins.
   Normalization is undefined when the reference denominator is zero. Do not assign
   an arbitrary score or silently discard the scenario.
2. Make public valid-action sampling respect capacity, including simultaneous
   unloading. Preserve historical RandomAgent trajectories through an explicit
   legacy mode, with tests for both contracts.
3. Correct the information/reward description: cargo penalties are shared, movement
   costs are per plane. Unobserved future random draws do not themselves make an
   observation non-Markov; missing current transition-relevant state does.

No outstanding blocker was found in this bounded follow-up. Installed-wheel and
oldest-dependency checks were not rerun after `00812d9`; prior wheel evidence must
not be treated as verification of that exact commit. Cross-platform CI, display
tests and real Redis remain unverified for this audit. The known space-contract
and observation limitations below remain open, so acceptance is not release certification.

## Action-space assessment

The native action is an order containing priority, load IDs, unload IDs and a
destination. Persistent orders are useful for scheduling and routing algorithms.
They also make the interface history-dependent in ways users must understand:
`None` preserves orders, whereas a no-op replaces them, even while a plane is busy.
Lists, conditional legality, loading conflicts and capacity constraints make an
unstructured policy output unnecessarily difficult to train.

Recommended next interface milestone:

- Retain the native planner API and its benchmark baselines.
- Add a decision wrapper that requests orders only when a plane needs them.
- Add masks for reachable destinations and individually eligible cargo. Masks are
  insufficient for a whole cargo subset: total weight and competing claims must
  also be checked as selections are made.
- Offer a simple single-item action wrapper first, clearly documenting that it
  changes action granularity. Measure its efficiency against native batch orders.
- Add an event-driven wrapper only with elapsed-step reporting and an explicit
  reward/discount contract. For discounted learning, a transition spanning multiple
  simulator steps cannot be treated as an ordinary one-step transition unchanged.

## Observation-space assessment

The graph, cargo records and global fleet view are useful inputs for centralized
planning. Giving every plane global information does not make the observation a
complete state. Flight progress, processing counters and queue ordering affect
future transitions and are not fully exposed. Queue length alone would not reveal
which plane will be served next.

Declared spaces are currently an imperfect contract: legitimate deadline/weight
values can exceed their types or bounds, and graph flattening is unsupported.
Do not describe this version as ready for arbitrary RL libraries.

Recommended next interface milestone:

- Specify separate centralized and decentralized observation contracts, including
  whether exact remaining disruption duration is intended public information.
- Expose relevant current counters, queue ordering and capacity use in an opt-in
  observation version; stochastic future arrivals remain stochastic.
- Provide a versioned encoder with stable IDs, explicit presence masks and numeric
  types/bounds that accommodate valid scenarios. Prefer an edge-list option for
  large sparse graphs; keep raw observations available to planners.
- Provide a snapshot operation for replay. Current dictionaries are rebuilt each
  step, but route graphs remain live mutable views by convention. Retaining an
  observation alone does not preserve its historical graph values.

## Other improvement directions

Prioritize reliable contracts over more policies. Then define harder benchmark
families before inspecting rankings: bottleneck hubs, heterogeneous fleets,
transfer-dependent deliveries and interacting disruptions/deadlines. Report
per-scenario results and uncertainty, retain failures, and keep held-out seeds
untouched during design. More seeds cannot compensate for scenarios that do not
distinguish the behaviors being studied.

For research usability, add an episode inspector showing pending orders, queue
position, delivery outcomes and explanations for rejected orders. For performance,
profile graph updates, observation construction and cargo lookup on larger workloads
before choosing vectorization or caching. For release quality, run the CI matrix
and installed-wheel checks, publish the action/observation contract and document
behavior changes with a migration guide.
