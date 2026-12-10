# Full environment audit and repair

Review baseline: `95c7fa6`. User requests a full environment review, fixes by
Opus 5.5 with independent Codex review, and an assessment of improvement options,
especially the action and observation spaces.

## Scope

Audit the simulator, custom spaces, agent state machine, cargo and airports,
generators, determinism and reset, rewards versus score, termination, serialization,
local/remote evaluation, baselines, benchmark reporting, rendering/lifecycle,
packaging, and documentation. Fix demonstrated defects with regression evidence.
Record severity, reproducer, root cause, fix, compatibility effect, and validation
for each finding. Distinguish inspected areas from executable validation.

## Priority evidence to investigate

- Late cargo keeps generating per-step penalties after delivery. Define exact
  soft/hard deadline boundaries and terminal behavior, fix erroneous rewards,
  and version/document resulting trajectory changes instead of silently updating
  golden hashes. Validate the previous missed-cargo fix as well.
- `HardcodedAirportGenerator` returns mutable airports across resets. Repair
  repeatability without tests masking the production bug.
- `NamedTuple.sample` passes a generator as one argument instead of unpacking
  fields; list conversion and equality also appear incorrect.
- `DiGraph.contains` only checks type and node count, and rejects equality at
  the upper bound; clarify whether bounds mean count or ID range. Flatten,
  unflatten, and flatten_space are missing or inconsistent across custom spaces.
- ActionHelper defaults include shared RNG and lists; sampling sorts observation
  lists in place; AirliftEnv.sample_valid_actions calls an instance method as if
  static. Test public helpers through real environment episodes.
- `is_action_valid` assumes well-formed dictionaries and misses duplicates/type
  problems. Helpers produce priority=None although the declared space excludes
  it. Define normalization versus validation and ensure malformed input cannot
  partially mutate an episode or crash with incidental KeyError/TypeError.
- Actions may be mutated by step; observations/state return mutable references.
  Assess and fix unintended caller-to-simulator mutation while documenting any
  retained borrowed-view contract and performance tradeoffs.
- Empty cargo, zero-weight cargo, mixed plane types, sparse airport IDs,
  differing airport processing times, max-cycle boundaries, action after done,
  repeated reset, and save/load continuation need edge-case coverage.
- Zero-cargo metrics/env_info currently use extrema/divisions; inspect explicitly.
- Modern PettingZoo termination/truncation, observation flattening, queue and
  travel progress visibility, current simulation time, and graph attributes
  require an honest compatibility assessment.

## Interface review deliverable

Document the actual action fields, ranges, persistence, None/no-op distinction,
simultaneous action conflicts, priority meaning, legality, and conditional action
dependencies. Explain suitability for heuristics, combinatorial optimization,
and RL (factorization, masks, variable sets, and batching).

Document observation fields, global information sharing, graph/node/edge fields,
time/deadline information, hidden state, information leakage, shape/bounds,
mutability, and Markov/partial-observability implications. Do not call state()
the complete Markov state without checking generators and in-flight/queue state.

Propose improvements along correctness, learning interfaces, benchmark difficulty,
performance, usability/replay, and documentation axes. Distinguish fixes delivered
now, safe additive features, and major version changes. Avoid a broad Gymnasium
migration or an arbitrary giant one-hot flattening design in this pass. If graph
flattening needs a new representation contract, specify the design and clearly
retain the limitation rather than introducing a misleading encoding.

## Acceptance

Run focused reproducers before and after fixes, full source suite, remote tests,
installed wheel outside checkout without optional extras, two identical development
benchmarks, and boundary/invariant tests. No held-out runs. Preserve semantics
except for proven bugs; record any changed observations, rewards, score, random
draws, and expected golden trajectory changes separately. Bump development version
when behavior changes. Update docs and CI coverage as needed. Keep changes local;
no push, PR, or release. Do not close the user's running graphics window.

Opus performs the implementation. Codex independently reviews the resulting diff
and verifies the findings and critical interface contracts before acceptance.
