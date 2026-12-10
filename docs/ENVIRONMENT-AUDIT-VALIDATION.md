# Validation record: environment audit (1.1.0.dev2)

Evidence behind [ENVIRONMENT-AUDIT.md](ENVIRONMENT-AUDIT.md). Date 2026-12-10. Windows 11 Home
10.0.26300, x86-64. Baseline: commit `95c7fa6` (`1.1.0.dev1`), checked out as a detached git
worktree for side-by-side runs. `<venv>` is the repository's development environment
(Python 3.12.13, numpy 2.5.5, networkx 3.7, gym 0.23.1, PettingZoo 1.18.1). Held-out benchmark
seeds were **not** run. Display tests were **not** run in this pass (a user window was open, and
no rendering code changed).

## 1. Baseline

`python -m pytest airlift/tests -q` at `95c7fa6`: 123 passed, 4 skipped, 2 xfailed.

## 2. Reproducers before the fixes

A scratch script exercised each suspected defect through the public interface on the baseline.
Results (abridged; "raised" means an exception escaped):

| Check | Baseline result |
|---|---|
| Cargo delivered on time at step 8 (soft deadline 10), another item pending | reward -1 per step from step 11 onward (traced step by step) |
| Reset after a 60-step episode, new cargo hard deadline 20 | `missed_hardeadline=True` at reset |
| `HardcodedAirportGenerator`, two resets | airport 1 holds 2 cargo objects |
| `HardcodedAirportGenerator` with default areas | raised `AttributeError: 'NoneType' object has no attribute 'is_in_area'` |
| `NamedTuple.sample()`, `NamedTuple.contains([0]*8)` | raised `TypeError: CargoObservation.__new__() missing 7 required positional arguments` |
| `NamedTuple == identical NamedTuple`; `List == identical List` | False; False |
| `unflatten(NamedTuple)`; `unflatten(List)` | plain `tuple`; raised `NotImplementedError: Unknown space` |
| `DiGraph(3).contains(graph with node 100)`; graph with nodes 0, 1, 2 | True; False |
| `process_action()` after appending to an earlier result | `[7]` (shared default list) |
| `ActionHelper.sample_valid_actions` input `[3, 1, 2]` | observation list became `[1, 2, 3]` |
| `AirliftEnv.sample_valid_actions()` | raised `TypeError: 'RandomNumberGenerator' object is not iterable` |
| `ActionHelper()._np_random is ActionHelper()._np_random` | True |
| `env.step({"a_0": noop})` | caller's dict changed (`priority: None` → 1) |
| action `{"destination": 0}`; action `"takeoff"` | raised `KeyError: 'priority'`; `TypeError: string indices must be integers` |
| `takeoff_action(999)` | raised `KeyError: 999` with `_elapsed_steps` 0 → 1 |
| action dict omitting a live agent | raised `KeyError: 'a_1'` |
| `is_action_valid({"priority": 1}, obs)` | raised `KeyError: 'destination'` |
| appending to `obs["a_0"]["next_action"]["cargo_to_load"]` | changed `env.next_actions["a_0"]` |
| observation after `reset()` vs after `step()` | the same object |
| route edges with `expected_mal_steps` | 10 of 20 missing |
| `metrics` / `env_info` without cargo | raised `ZeroDivisionError` / `ValueError: max() iterable argument is empty` |
| `msgpack.packb(pack_observations(obs))` for a disruption-free scenario | `TypeError: can not serialize 'method' object` |
| weak reference to a deleted, reset environment after `gc.collect()` | still alive |
| dynamic cargo, 2 initial + up to 50 dynamic, `max_cycles=1000`, ShortestPath, env seed 3 | all cargo resolved by step 901; episode ran to 1000; runner status `truncated` |

The script flags 28 problems on the baseline and 3 on the final tree. The remaining 3 are
intended: two malformed actions now raise `InvalidActionError` with the episode unchanged
(`elapsed 0->0`), and `noop_action()` is still not a member of `action_space` (the documented
normalisation of `priority=None`).

## 3. New regression tests fail on the baseline

`airlift/tests/test_environment_audit.py` (45 tests) was copied into the baseline worktree with
`InvalidActionError` aliased to `Exception` (the class does not exist there) and run:

```text
python -I -m pytest airlift/tests/test_environment_audit.py -q -rA      (in the 95c7fa6 worktree)
42 failed, 3 passed
```

The three that pass on the baseline cover behaviour that was already correct and must stay so: the
missed-cargo reward sequence, the RandomAgent reward identity on that seed (no delivered item was
past its soft deadline), and space membership of observations in a generated scenario. Its
ShortestPath twin fails on the baseline. Some baseline failures come from APIs that did not work at
all (e.g. `sample_valid_actions` in the save/load test) rather than from the specific assertion.

`test_valid_actions.py::valid_priority` was rewritten: on the baseline it passed only because it
validated against an observation another helper had emptied in place (shown by instrumenting
`are_actions_valid`: `available_routes == []` at that call).

## 4. Golden trajectories: what changed and what did not

A tracing script recorded, for each golden case, separate per-step hashes of rewards, dones, active
cargo, planes, routes and the policy's actions, plus all final metrics, under the baseline and the
final tree:

| Case | Steps | Changed per-step components | Changed metrics | Reward total |
|---|---|---|---|---|
| `demo/shortest` | 3606 = 3606 | none | none | -2.017765 (same) |
| `small/random` | 1500 = 1500 | rewards | the two reward totals | -18046.864 → -9142.864 |
| `small/shortest` | 514 = 514 | rewards | the two reward totals | -3960.221 → -0.221 |

Scores, missed counts and cargo totals are unchanged. `test_golden_trajectories.py` now records a
reward-free "dynamics" hash; running the *new* test file's `trajectory_summary` against the baseline
gives the same dynamics hashes as the final tree:

| Case | Old full hash | New full hash | Dynamics hash (baseline = final) |
|---|---|---|---|
| `small/shortest` | `7d6a1ee5332e4aee` | `3bc5c59802c7709a` | `6824b0d9ac995e11` |
| `small/random` | `585b347b331fe19d` | `83086f36693df1f5` | `8ce61ac06706680e` |
| `demo/shortest` | `63a7f9311b631fc5` | `63a7f9311b631fc5` | `32dd062b193a4e2b` |

`demo/shortest` is unchanged because the episode ends at step 3606 and the earliest soft deadline
is 6780 (no cargo was ever late).

## 5. Development benchmark (repeated; no held-out seeds)

```text
airlift-benchmark --config development --output dev1.json --overwrite     exit 0
airlift-benchmark --config development --output dev2.json --overwrite     exit 0
# baseline worktree, same command through airlift.benchmark.cli.benchmark  -> base.json
```

Each: 150 episodes, 150 completed, 0 truncated, 0 errors. Removing `timing` (per episode and
aggregate), `run_info` and `versions`, `dev1 == dev2` and `dev1 == base` are both true; the episode
lists hash to `e5b08752f71a4eb8` in all three. The benchmark does not record rewards, and no
benchmark episode is affected by the termination change (F13). These runs used the final code
except the last `HardcodedAirportGenerator` ID check, which the benchmark scenarios do not use.

## 6. Test suites on the final tree

| Environment | Command | Result |
|---|---|---|
| `<venv>` source | `python -m pytest airlift/tests -q` | 168 passed, 4 skipped, 2 xfailed |
| `<venv>` source | `python -m pytest airlift/tests --run-redis -k remote -q` (fakeredis) | 3 passed |
| Wheel, Python 3.12.13, numpy 2.5.5, networkx 3.7, **no extras** | `python -I scripts/check_installed.py`; `python -I -m pytest --pyargs airlift.tests -q` (run outside the checkout) | exit 0; 162 passed, 9 skipped, 2 xfailed |
| Wheel, Python 3.10.20, oldest pins (`-c ci/constraints-oldest.txt`: numpy 1.23.2, networkx 2.8.5, Pillow 9.2.0, pandas 1.4.3, pytest 7.1.2), no extras | same | exit 0; 162 passed, 9 skipped, 2 xfailed |

`import redis` fails in both wheel environments, confirming no `remote` extra. `check_installed.py`
reported version `1.1.0.dev2`, the 200-step bounded run `step_limit`, and the full demo
`completed` in 3606 steps with 50/50 on time and score 0.6917028940924324. The 9 skips are the
known ones (3 display, Redis round trip, remote packing without the extra, 3 examples and the
README test that need a source checkout). The 2 xfails are the strict graph-flattening tests.

Built from the final tree with `python -m build` (sha256; rebuilding changes the bytes):

* `airlift_challenge-1.1.0.dev2-py3-none-any.whl`:
  `bcac7ef78a702cbf8de98d0bc7d37cd1ce48371a292ec05c3f7f2fa68ef7a64a`
* `airlift_challenge-1.1.0.dev2.tar.gz`:
  `6a48e0a6371970ccffa9dff8907fefc5b80b2f619d10d0caf51f4a53f940baf4`

## 7. Performance

ShortestPath on the demo scenario (seeds 325/4594454), time inside `env.step` only, three runs each:
baseline 0.58, 0.59, 0.58 s; final 0.67, 0.66, 0.66 s for 3606 steps (+~20 µs per step, from
building new observation objects every step).

## 8. Not verified

* Display tests and the visual demo (no rendering code changed).
* Linux and macOS, Python 3.11 and 3.13 for this change set; CI has still not run.
* A real Redis server (fakeredis only).
* Remote evaluation of a disruption-free scenario end to end: the serialisation failure and its fix
  were shown with `pack_observations` + `msgpack.packb`, not a full client/service round trip.
* Held-out benchmark seeds (deliberately not run).

## 9. Review follow-up (F19, F20 and prose corrections)

Run on Windows, Python 3.12, `<venv>` source tree, after the follow-up changes on top of `687c64b`.

| Check | Result |
|---|---|
| New/changed tests against the `687c64b` sources (evaluator, env and baselines reverted, tests kept) | 12 failed: the 5 reference-score rejection cases, the 6 capacity-sampler tests and the updated no-mutation test (old sampler takes no `respect_capacity`) |
| `python -m pytest airlift/tests -q` | 181 passed, 4 skipped, 2 xfailed |
| `python -m pytest airlift/tests --run-redis -k remote -q` (fakeredis) | 3 passed |
| `airlift-benchmark` (smoke) on `687c64b` and on the follow-up tree | exit 0 both; `episodes`, `aggregates` and `comparisons` identical apart from timing fields |
| `test_golden_trajectories.py` | unchanged file, passes (RandomAgent uses the legacy sampler) |

Not run for the follow-up: the wheel and oldest-pin environments of section 6, Linux/macOS, the
display tests and a real Redis server.
