# Validation record: benchmark milestone

What was run to support the benchmark milestone ([BENCHMARK-MILESTONE.md](BENCHMARK-MILESTONE.md)),
what it showed, and what was not verified. Date: 2026-12-09.

* Baseline: `31de85b` on `improve/research-toolkit`.
* Host: Windows 11 Home 10.0.26300, x86-64. Development environment `.venv`:
  CPython 3.12.13, numpy 2.5.5, networkx 3.7, gym 0.23.1, PettingZoo 1.18.1,
  click 8.5.1, pytest 9.2.0. Oldest-dependency environment: CPython 3.10.20 with
  `ci/constraints-oldest.txt` (numpy 1.23.2, networkx 2.8.5, pandas 1.4.3,
  Pillow 9.2.0, click 8.1.3, pytest 7.1.2, redis 4.2.2).
* Linux, macOS and GitHub CI were **not** run for this milestone. Nothing was pushed.

## 1. What changed

| Area | Change |
|---|---|
| `airlift-benchmark` (`airlift/benchmark/`) | Strict versioned JSON configuration (`config.py`), environment and policy construction (`scenarios.py`), episode execution, aggregates and paired comparisons (`core.py`), Markdown report (`report.py`), command line (`cli.py`). Presets `smoke`, `development`, `heldout` are package data. |
| `DeadlineAware` (`airlift/solutions/deadline_aware.py`) | New reference policy; rules, assumptions and limitations in its module docstring and in [BENCHMARKS.md](BENCHMARKS.md). |
| `run_episode` | Adds `timing.policy_seconds` (time inside `policies()`); no other result change. |
| ShortestPath | `plane_types` is reset in `reset()`. |
| `RouteInfo` | Default `malfunction_generator` is `None`; each route then gets its own `NoEventIntervalGen`. |
| `generate_scenario(s)` | Baseline-only generation works; the random-vs-baseline filter applies only when both ran and can be disabled (`discard_if_random_not_worse=False`). Default competition behaviour is unchanged. |
| `test_max_cycles` | Un-skipped. The helper ignored `max_cycles`; with it passed through, PettingZoo's check passes. |
| Environment scoring | Cargo that has missed its hard deadline can no longer be marked delivered later (`mark_cargo_delivered`). |
| Environment TEST_MODE | The "cargo is somewhere" assertion checks every item (it only checked the last one). Test mode only. |
| Tests | `test_benchmark.py` (40), `test_deadline_aware.py` (14), `test_invariants.py` (6), `test_scenario_generation.py` (3); `util.handmade_environment` for exact small worlds. |
| CI | Bounded `airlift-benchmark --config smoke` in the test matrix and the oldest-dependency job (written, not run). `scripts/check_installed.py` runs the smoke preset twice from the installed wheel and compares deterministic results. |

## 2. Defects found and decisions

| Issue | Evidence | Decision |
|---|---|---|
| ShortestPath kept the plane types of its first episode. | `test_shortest_path_reset_forgets_plane_types` fails without the fix with `KeyError: 1` (second environment adds plane type 1). | Fixed. Golden trajectories unchanged (they use fresh instances). |
| `RouteInfo` shared one `NoEventIntervalGen` instance across all routes ever created. | Source; `test_routes_without_a_malfunction_generator_do_not_share_one` fails without the fix. | Fixed. |
| `generate_scenario(run_random=False)` raised `NameError`, swallowed by a bare `except`, so the scenario silently disappeared. | `test_baseline_only_generation_returns_metadata` fails without the fix ("Exception processing test 0 level 0"). | Fixed. The result-based filter stays the default for competition generation and is documented as unsuitable for policy comparison. |
| `test_max_cycles` skipped as "max_cycles_test seems broken". | With the old helper (ignoring `max_cycles`) the check fails on `assert max_cycles == pstep` (episode never reaches 4 cycles). With the argument passed, the test passes. | The helper was wrong, not PettingZoo. Test enabled. |
| **Missed cargo could become "delivered".** When a plane unloaded an item at its destination after the item's hard deadline (missed items are dropped at the next processing stop), `mark_cargo_delivered` set its delivery time. The item then counted as a late delivery (scaled lateness above 1) although its −10 miss penalty had already been charged, and a delivery completing at step hard_deadline + 1 also counted as delivered. | Hand-built episode (`test_missed_cargo_stays_missed_after_reaching_its_destination`): item missed at step 11 (reward −10), flipped to delivered at step 13. `test_hard_deadline_boundary` and that test fail on the old code. | Fixed: missed items stay missed. This changes metrics, so one golden case changed (below). |
| Golden case `small/random` | With the fix, the step-by-step hash of plane states (state, location, destination, cargo on board) is identical to the old code (`ea33c99eb6ce11f3` both); one item changes from late delivery to missed: missed 5 → 6, score 53.099863162 → 61.518613162, full hash `a7786695ee148aaf` → `585b347b331fe19d`. | Expected values updated with an explanatory comment. `small/shortest` and `demo/shortest` are unchanged. |
| Per-step rewards keep charging the −1 late penalty for cargo already delivered after its soft deadline. | Same hand-built episode: rewards of −1 per step after delivery. | **Not fixed**: rewards only (the score and benchmark metrics do not use them), and fixing changes every golden reward hash. Recorded in the roadmap. |
| `HardcodedAirportGenerator` returns the same `Airport` objects on every reset, so cargo and queues would carry over. | Source inspection. | **Not fixed**; the test helper builds new airports per reset. Recorded in the roadmap. |

## 3. Commands and results (final tree)

From the repository root with the development environment:

```text
python -m pytest airlift/tests -q                          121 passed, 4 skipped, 2 xfailed
python -m pytest airlift/tests --run-redis -k remote -q    3 passed  (fakeredis TCP server)
```

The 4 skips are three display tests and the Redis round trip (gated). The 2 xfails
are the known DiGraph flattening gap.

Oldest dependencies (Python 3.10.20, `uv pip install -c ci/constraints-oldest.txt ".[remote]" pytest`):
`python -m pytest airlift/tests -q` from the checkout: 121 passed, 4 skipped, 2 xfailed.

### Installed wheel, no extras, outside the checkout

```text
python -m build --outdir <dir>
uv venv --python 3.12 <venv>; uv pip install --python <venv> <dir>/airlift_challenge-1.1.0.dev0-py3-none-any.whl pytest
cd <somewhere else>
<venv>/python -c "import redis"                                         ModuleNotFoundError (no remote extra)
<venv>/python -I <checkout>/scripts/check_installed.py                  passes
<venv>/python -I -m pytest --pyargs airlift.tests -q -rs                115 passed, 9 skipped, 2 xfailed
```

`check_installed.py` output included `"remote_extra_installed": false`, the demo
completing in 3606 steps with 50/50 on time (score 0.6917028940924324, unchanged from
Milestone 1), and `"benchmark_smoke": {"episodes_planned": 15, "completed": 12,
"step_limit": 3, "error": 0, ...}` with two identical deterministic runs. The wheel
contains `airlift/benchmark/configs/{smoke,development,heldout}.json` and both console
scripts; the sdist contains the configs and `scripts/make_benchmark_configs.py`.
The 9 wheel skips: 3 display, Redis round trip, `test_remote_packing` (no remote
extra), 3 example tests and the README test (source checkout only).

### Command-line behaviour (installed executable)

| Command | Result |
|---|---|
| `airlift-benchmark --config bad.json --dry-run` (missing fields) | exit 1, `Error: invalid configuration: bad.json: config: missing field(s): ...` |
| `airlift-benchmark --config heldout` | exit 1, explains `--allow-heldout` |
| `airlift-benchmark --config heldout --allow-heldout --dry-run` | exit 0, `bundled:heldout: valid (150 episodes)`; nothing run |
| `airlift-benchmark --output exists.json` (file exists) | exit 2, file untouched |

Crashed and interrupted episodes are exercised by tests with injected policies:
exit 4 and `"status": "failed"` with traceback, step count and a `reproduce` command;
exit 130, `"status": "interrupted"` and the remaining episodes listed as `not_run`.
Invalid-configuration tests cover unknown and missing fields, unsupported versions,
wrong format, booleans and floats given for integers, duplicate keys, NaN, invalid
JSON, unknown or duplicate policies, duplicate seeds and scenario names, inverted
disruption durations and cargo heavier than any plane.

### Determinism

* `airlift-benchmark --config development` was run three times with the final policy
  code (two runs back to back, and the run that produced the report). The
  deterministic views (everything except `run_info` and `timing`) were identical.
* The same configuration under the oldest dependencies (Python 3.10.20, numpy 1.23.2,
  networkx 2.8.5) gave identical statuses, steps, cargo outcomes and integer metrics in
  all 150 episodes. 33 episodes differed in the last bits of `total_cost` and
  `score` (largest relative difference 4.1e-16), from floating-point summation in
  different library versions. Compare floats across dependency versions with a
  tolerance.
* `test_repeated_runs_have_identical_deterministic_results` and
  `test_an_episode_alone_matches_the_same_episode_inside_a_full_run` check repeat
  runs and absence of cross-episode leakage; `test_reused_policy_matches_a_fresh_one`
  checks policy reset for DeadlineAware and ShortestPath.

## 4. Development comparison

`airlift-benchmark --config development` (config sha256 `20be4287…aab00d8`,
canonical JSON): 150 episodes, all `completed`, no errors, about 15–17 s wall time.
Full report: [BENCHMARK-DEVELOPMENT-REPORT.md](BENCHMARK-DEVELOPMENT-REPORT.md).
Mean ± sd over 10 seed pairs; win/loss counts are paired by seed.

| Scenario | ShortestPath on time | DeadlineAware on time | Missed (SP / DA) | Score (SP / DA) | Paired score: DA better / SP better |
|---|---|---|---|---|---|
| ordinary | 100% | 100% | 0 / 0 | 0.132 ± 0.023 / 0.134 ± 0.013 | 3 / 7 |
| tight-deadlines | 8.8 ± 8.9% | 60.0 ± 15.6% | 2.8 ± 2.5 / 0.1 ± 0.3 | 33.9 ± 25.0 / 3.5 ± 4.1 | 10 / 0 |
| congestion | 100% | 100% | 0 / 0 | 0.327 ± 0.054 / 0.270 ± 0.033 | 10 / 0 |
| disruptions | 99.4 ± 2.0% | 100% | 0 / 0 | 0.146 ± 0.031 / 0.136 ± 0.014 | 4 / 6 |
| dynamic-cargo | 100% | 100% | 0 / 0 | 0.222 ± 0.034 / 0.229 ± 0.035 | 4 / 6 |

RandomAgent missed 14–17 items per episode on average in every scenario.

Interpretation:

* DeadlineAware is clearly better with tight deadlines: more items on time on every
  seed, and one miss in 10 episodes against 28 for ShortestPath.
* In `congestion` both deliver everything on time; DeadlineAware has a lower score on
  all ten seeds because it flies less (flight cost 34.4 vs 41.6).
* In `ordinary`, `disruptions` and `dynamic-cargo` both deliver (nearly) everything on
  time; score differences come from flight cost, are within the spread, and go
  either way. DeadlineAware is not better there.
* The suite is therefore weak at discriminating policies: four of five scenarios are
  saturated for both non-random policies. The scenario parameters were chosen before
  the comparison and were not tuned afterwards. Harder scenarios belong in a later
  change, chosen without looking at policy rankings, and the held-out seeds have not
  been run.
* Policy time per step on this machine: ShortestPath about 0.10–0.13 ms, DeadlineAware
  0.015–0.045 ms (wall clock, indicative only).

## 5. Limitations and not verified

* Linux, macOS and CI were not run for this milestone; the CI changes are unexecuted.
* Display and real-Redis tests were not rerun (no display or remote code changed
  apart from tests; the fakeredis round trip passed).
* With ten seeds, standard deviations are wide; no confidence intervals are claimed.
* DeadlineAware assumes one `policies()` call per step, ignores airport queues and
  future disruptions, does not transfer cargo between planes and does not detour for
  pick-ups.
* The benchmark supports only `RandomAirportGenerator` + `RouteByDistanceGenerator`
  worlds; multi-type route generators such as `LimitedDropoffEntryRouteGenerator` are
  not expressible in configuration version 1.
* Policies are a fixed registry (`random`, `shortest-path`, `deadline-aware`);
  benchmarking a user policy requires the Python API (`airlift.benchmark.core.run_one`
  or extending `POLICY_FACTORIES`), not configuration.
* The reward issue and `HardcodedAirportGenerator` reuse in section 2 are open.

## 6. Repeating this validation

```console
# Core and remote tests
python -m pytest airlift/tests -q
python -m pytest airlift/tests --run-redis -k remote -q

# Determinism of the development comparison
airlift-benchmark --config development --quiet --output a.json
airlift-benchmark --config development --quiet --output b.json
python -c "import json; from airlift.benchmark import deterministic_view as d; print(d(json.load(open('a.json'))) == d(json.load(open('b.json'))))"

# Failure and configuration handling
python -m pytest airlift/tests/test_benchmark.py -q
airlift-benchmark --config heldout            # refused, exit 1

# Policy and invariant behaviour
python -m pytest airlift/tests/test_deadline_aware.py airlift/tests/test_invariants.py airlift/tests/test_scenario_generation.py -q

# Installed wheel without extras, from outside the checkout
python -m build --outdir /tmp/dist
python -m venv /tmp/venv && /tmp/venv/bin/python -m pip install /tmp/dist/*.whl pytest
cd /tmp && /tmp/venv/bin/python -I /path/to/airlift/scripts/check_installed.py
/tmp/venv/bin/python -I -m pytest --pyargs airlift.tests -q -rs
```

To see a regression test fail on the old behaviour, restore a single source file from
the baseline and run the matching test, then restore it again, for example:

```console
git show 31de85b:airlift/envs/airlift_env.py > airlift/envs/airlift_env.py
python -m pytest airlift/tests/test_invariants.py -q      # 2 failed (hard-deadline boundary, missed stays missed)
git checkout -- airlift/envs/airlift_env.py               # after committing; otherwise keep a copy first
```

The same works for `airlift/solutions/baselines.py` (`-k plane_types`, KeyError: 1)
and `airlift/evaluators/utils.py` (`test_scenario_generation.py`, 2 failed).
