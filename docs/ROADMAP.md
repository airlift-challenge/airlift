# Airlift research toolkit roadmap

## Product goal

Make Airlift a dependable open-source toolkit for studying multi-agent cargo
planning under deadlines, limited airport capacity, and route disruptions.
A researcher should be able to install it, reproduce a baseline, implement a
policy, and compare results without first repairing the infrastructure.

Preserve the simulation's existing rules and public agent interface during the
foundation work. API migrations and scoring changes need explicit versioning
and evidence, because they can invalidate previous experiments.

## Initial audit

Baseline: upstream commit `1b1b66ed90decdafdac50a1df09a770ad2fa6b95`.

- The README targets Python 3.9, but package metadata only asserts Python 3.6.
- Runtime installation reads requirements_dev.txt, pulling in test tools,
  Redis infrastructure, and build tooling alongside simulator dependencies.
- Old exact dependency pins complicate installation on newer Python versions.
- Images are installed as top-level data files rather than explicit package data.
- The documented test command targets tests/, but tests live in airlift/tests/.
- The demo always renders, has fixed seeds, and offers no structured result file.
- There is no checked-in CI workflow establishing a supported installation path.

These observations are from source inspection; baseline execution and package
installation still need validation before making broader reliability claims.

## Milestone 1: reproducible foundation

1. Establish and test a practical supported Python version range. Separate core,
   development, and remote-evaluation dependencies; build distributable packages
   with their image assets. Avoid an unscoped Gym/PettingZoo API migration.
2. Provide a bounded, seeded headless demo with machine-readable results, clear
   completion/truncation semantics, and resource cleanup. Retain visual usage.
3. Run the existing simulation tests, fix demonstrated compatibility defects,
   and add focused regression coverage for new behavior.
4. Add CI for installation, core tests, and an installed-package smoke run.
   Make external-service integration requirements explicit.
5. Rewrite onboarding around verified commands, a minimal policy example,
   reproducibility, test setup, and honest limitations.

Acceptance: a clean environment can install a built wheel, run a seeded episode
without a display or Redis, emit a useful result, and run core tests. Repeating
the same seeds produces the same simulation results. Report actual tested
platforms and any remaining failures rather than implying universal support.

### Status (2026-12-09): implemented, awaiting review and a first CI run

Evidence for each item is in [VALIDATION.md](VALIDATION.md).

1. Supported range: Python 3.10–3.13, declared in `pyproject.toml`. Python 3.14
   was tested and fails on pickling `itertools.count`.
   * Core dependencies are separate from the `remote`, `video` and `dev` extras.
   * Minimum versions equal the original pins and are tested through
     `ci/constraints-oldest.txt`.
   * gym 0.23.1 and PettingZoo 1.18.1 stay pinned. A shim makes gym's RNG
     picklable on NumPy ≥ 1.25.
   * Images are package data. A wheel installed outside the tree was verified on
     Windows 3.10–3.13 and Linux 3.12–3.13.
2. `airlift-demo --headless` and `airlift.runner.run_episode`:
   * seeded and bounded (`--max-steps`), with JSON output;
   * statuses `completed`, `truncated`, `step_limit`, `window_closed` and
     `interrupted`;
   * `--require-complete` for scripts; timing is kept separate from reproducible
     fields;
   * the environment is closed on exit; the visual demo is retained.
3. Baseline tests were run and the evidenced defects fixed: pickling, Pillow
   rectangles, shared default instances, the vacuous lockstep test, and stale or
   mutating remote observation packing. Regression tests were added, among them
   golden trajectories that reproduce upstream's results exactly.
4. CI workflow: a test matrix, oldest dependencies, an installed-wheel smoke test,
   and a Redis service job. It is written but **has not run yet**; macOS is
   unexercised. Display and Redis tests are opt-in (`--run-display`,
   `--run-redis`).
5. README rewritten around verified commands, with a runnable policy example
   (`examples/greedy_courier.py`), reproducibility notes, test setup and
   limitations.

Still open from this milestone: a first green CI run (including macOS), and a
display test on Linux.

## Milestone 2: trustworthy experiments

- Define a stable experiment configuration and result schema, recording versions,
  scenario and policy seeds, configuration, deadline outcomes, and flight cost.
- Add a multi-seed benchmark command comparing existing baseline policies.
- Document scoring and simulation invariants with small executable scenarios.
- Separate trusted local serialization from untrusted scenario interchange.
- Measure representative workloads before choosing performance changes.
- Make saved environments picklable on Python 3.14: `Airport.counter` holds an
  `itertools.count`. This changes the scenario file format, so version it, then
  extend `requires-python`.
- Decide, with comparison evidence, on behaviour observed during Milestone 1 and
  left unchanged:
  * `ShortestPath.plane_types` is never reset between episodes;
  * `RouteInfo` shares a default malfunction generator;
  * `generate_scenario` swallows a `NameError` when only the baseline runs;
  * the remote service calls `exit(0)`;
  * evaluators write results to the current directory.
- Record that remote evaluation now sends live route availability each step;
  earlier code froze it at each episode's first observation. Assess whether
  historical remote results are affected.

Acceptance: another researcher can reproduce a baseline comparison from a
checked-in configuration and inspect individual failures.

### Status (2026-12-09): benchmark milestone implemented, awaiting review

Specification: [BENCHMARK-MILESTONE.md](BENCHMARK-MILESTONE.md). Evidence:
[BENCHMARK-VALIDATION.md](BENCHMARK-VALIDATION.md). User documentation:
[BENCHMARKS.md](BENCHMARKS.md).

Delivered:

* Experiment configuration and result schema: strict, versioned JSON
  (`airlift-benchmark-config` v1, `airlift-benchmark-results` v1) recording the
  configuration and its hash, seeds, dependency versions, statuses, deadline
  outcomes, flight cost, lateness, score, failures with tracebacks, and timing kept
  apart from reproducible fields.
* `airlift-benchmark` with bundled `smoke`, `development` and guarded `heldout`
  presets; fresh environment and policy per episode; no result-based filtering;
  per-scenario statistics and seed-paired comparisons; exit code 4 on crashed episodes.
* Five named scenarios whose differences from `ordinary` are documented and enforced
  by a test.
* `DeadlineAware` reference policy with focused behaviour tests.
* Invariant tests (cargo custody and conservation, plane and airport capacity, soft
  and hard deadline boundaries) and the decisions on Milestone 1 observations:
  * `ShortestPath.plane_types` is reset per episode (fixed; regression test).
  * `RouteInfo` no longer shares a default malfunction generator (fixed).
  * `generate_scenario` works with the baseline only, and its result-based filter
    can be disabled and is documented (fixed).
  * `test_max_cycles` runs again: the test helper ignored `max_cycles`; PettingZoo's
    check was correct.
* Scoring fix, found by the new boundary tests: missed cargo no longer becomes
  "delivered" when it later reaches its destination. One golden RandomAgent result
  changed accordingly (documented in the test).

Still open from Milestone 2:

* Run the held-out seeds once a policy is frozen; they have not been run.
* The scenario suite discriminates weakly: only `tight-deadlines` separates
  ShortestPath and DeadlineAware on deadline outcomes. Harder or larger scenarios
  should be added, chosen before looking at policy rankings.
* ~~Per-step rewards still charge the late penalty for cargo that has already been
  delivered.~~ Fixed in `1.1.0.dev2` ([ENVIRONMENT-AUDIT.md](ENVIRONMENT-AUDIT.md), F1).
* ~~`HardcodedAirportGenerator` returns the same `Airport` objects on every reset.~~
  Fixed in `1.1.0.dev2` (F3).
* Separate trusted local serialization from untrusted scenario interchange.
* Measure representative workloads before choosing performance changes.
* Python 3.14 pickling (`Airport.counter`), versioned scenario format.
* The remote service's `exit(0)` and evaluators writing to the current directory.
* Assess whether historical remote results were affected by stale route data.

### Environment audit (2026-12-10): implemented, awaiting review

[ENVIRONMENT-AUDIT.md](ENVIRONMENT-AUDIT.md) lists 16 fixed findings, the action and
observation contract, remaining defects and improvement options; evidence is in
[ENVIRONMENT-AUDIT-VALIDATION.md](ENVIRONMENT-AUDIT-VALIDATION.md). Candidates for the
next milestone, from that document: action-mask and macro-action wrappers, exposing
hidden per-plane and per-airport state, an event-driven stepping wrapper, a graph
encoding design, and `Box` bounds for times and weights (major version).

### RL readiness (2026-12-10): implemented, awaiting review

[RL-INTERFACE.md](RL-INTERFACE.md) defines the opt-in centralised Gymnasium adapter
(`airlift.rl`, extra `rl`) and lists the native fixes found on the way (reseeding a reused
environment, space bounds, sparse plane-type IDs, spaces of loaded finished environments);
evidence in [RL-VALIDATION.md](RL-VALIDATION.md). Open: event-driven stepping with an
elapsed-time discount contract, a sparse graph encoding for large maps, per-plane
(decentralised) interfaces, and the PettingZoo/Gymnasium migration that would make plain
`pip` work on Python 3.11+.

## Milestone 3: accessible research platform

- Add tutorials for custom policies, scenario generation, and experiment analysis.
- Provide replay artifacts for inspecting missed deadlines and congestion.
- Publish API documentation checked against runnable examples.
- Establish release notes, compatibility policy, and contribution guidance.
- Evaluate a modern PettingZoo/Gymnasium migration separately, with adapters and
  comparison tests preserving existing experiment semantics.

Acceptance: a new contributor can implement and evaluate a policy using only
repository documentation, and releases have reproducible validation evidence.

## Review standard

Opus 5.5 implements the foundation. The coordinating Codex agent reviews the
complete diff, independently checks critical behavior and installation, and
reports outstanding risks. Test success is necessary but does not substitute
for checking simulation semantics, packaging, and experiment reproducibility.
