# Validation record: Milestone 1 (reproducible foundation)

This file records what was run to support the claims in the README and roadmap,
what it showed, and what was **not** verified. Dates are 2026-12-09.

* Baseline: upstream commit `1b1b66ed90decdafdac50a1df09a770ad2fa6b95`.
* Work: branch `improve/research-toolkit` (uncommitted working tree at the time of
  writing).
* Built artifacts verified (sha256):
  * `airlift_challenge-1.1.0.dev0-py3-none-any.whl`:
    `6eb2b15a13fe6f7a3103079af1011ca477927fbb448dbc7162a79ae94e07b422`
  * `airlift_challenge-1.1.0.dev0.tar.gz`:
    `e3887f8383423c07e5fb41dfe39fa131581dc121034145659cf13c7f05b2597b`

  These hashes are for the build verified below. Rebuilding produces different
  bytes (timestamps), and later edits to the documents bundled in the sdist change
  them too.

## Environments

| Platform | Details |
|---|---|
| Windows 11 Home 10.0.26300 (x86-64) | Host Python is 3.14 only. CPython 3.10.20, 3.11.15, 3.12.13 and 3.13.13 were provisioned with uv 0.11.7. Windows has a desktop session, so display tests can run. |
| Ubuntu 26.04 LTS under WSL2 (kernel 6.6.114.1) | CPython 3.12.16 and 3.13.18 provisioned with uv 0.13.13. `DISPLAY` and `WAYLAND_DISPLAY` were unset to simulate a machine with no display. |
| Redis | Redis 7.2.7, built from the official tarball (`redis-7.2.7.tar.gz`, sha256 `72c081e3…cead5`) inside WSL. Used for the real-server remote-evaluation run. |
| CI | `.github/workflows/ci.yml` is written but has **not run**: nothing was pushed. macOS has not been exercised at all. |

## 1. Baseline, before any change

Upstream source on Python 3.10.20 with the exact `requirements_dev.txt` pins
(numpy 1.23.2, networkx 2.8.5, Pillow 9.2.0, pandas 1.4.3, pytest 7.1.2; pyglet
resolved to 2.1.19 because it was unpinned):

| Command | Result |
|---|---|
| `pip install -e .` | **Fails.** `setup_requires` pins setuptools 61.2, which lacks PEP 660 editable builds: `'_BuildMetaLegacyBackend' object has no attribute 'build_editable'`. |
| `pytest tests` (the README command) | **Fails.** `file or directory not found: tests`; the tests live in `airlift/tests`. |
| `pytest airlift/tests` | 26 passed, **2 failed**, 1 skipped. Both failures are in `test_flatten_unflatten.py`: `NotImplementedError` from the route-map `DiGraph` space, which upstream never implemented. |

Upstream source with current dependency releases (gym 0.23.1 and PettingZoo
1.18.1 pinned, everything else latest), on Python 3.10, 3.12 and 3.13:

* Python 3.12+: without setuptools installed, `import gym` fails because
  distutils was removed from the standard library.
* `airlift.evaluators` cannot be imported without `msgpack` and `redis`, even
  for local evaluation.
* With those installed: **4 failed, 1 error, 21 passed**, the same on 3.10, 3.12
  and 3.13. So these failures come from dependency versions, not Python versions:
  * `test_saved_env`, both `test_deterministic_parallel_*` tests and
    `test_local_service`: gym's `RandomNumberGenerator` cannot be pickled with
    NumPy ≥ 1.25 (`_generator_ctor() takes from 0 to 1 positional arguments but 2
    were given`).
  * `test_render`: Pillow rejects the renderer's rectangles
    (`x1 must be greater than or equal to x0`).

## 2. Defects found and fixed

| Defect | Evidence | Fix | Regression coverage |
|---|---|---|---|
| Seeded environments cannot be pickled with NumPy ≥ 1.25 (save/load, scenario files, joblib). | Baseline failures above. | `airlift/_compat.py` replaces gym's `_generator_ctor` with one that accepts every NumPy pickle format. It keeps gym's qualified name, so pickles still reference `gym.utils.seeding.RandomNumberGenerator._generator_ctor`. | `test_compat_packaging.py`: RNG stream preserved, gym reference kept, legacy one-argument form, save/load continuation. |
| Renderer draws rectangles with inverted corners. | `ValueError` from Pillow ≥ 9.x. | Corners passed in the order Pillow requires. | `test_render` (display), plus `test_render_to_rgb_array_without_window` (headless). |
| Image assets resolved via `ROOT_DIR + "/airlift/envs/png/..."` and installed as top-level `data_files`. | The original `setup.py` installs the images under `<prefix>/pngs/`. | Assets are package data (`airlift.envs.png`), loaded through `asset_path()` relative to the module. | `test_assets_ship_with_the_package`; `scripts/check_installed.py` asserts every asset loads from site-packages. |
| Default constructor arguments were single shared instances: `AirliftEnv(renderer=FlatRenderer())`, `AirliftWorldGenerator(...=RandomAirportGenerator(3), ...)`, map and malfunction generators. Environments built with defaults shared RNG and episode state. | New tests failed on the old code: an unseeded `reset()` produced different airports after another default environment was reset; rendering environment A showed environment B's map. | `None` defaults, with a fresh instance built per object. Explicitly passed components are used as before. | `test_default_isolation.py` (4 tests). |
| The lockstep determinism tests checked `all(dones1)`, which tests the dict's keys and is always true, so they compared only one step. `test_deterministic_parallel_random` used ShortestPath. | Source inspection (flagged in `REVIEW-NOTES.md`). | Check values and assert that the episode ran more than one step; use RandomAgent in the random case. | `test_deterministic.py`. |
| **Remote evaluation sent stale route data.** `pack_observations` replaced the route-map graphs inside the environment's own state with JSON. Later steps never re-serialized them, so clients kept the first observation's route availability and malfunction counters. In TEST_MODE the next `step()` crashed. | Over 60 steps of a disrupted scenario, the original code sent 248 route-availability values that differed from the live environment. The new round-trip test hit the TEST_MODE crash. | `pack_observations` returns a packed copy and never mutates the environment. | `test_remote_packing.py`; the round trip in `test_remote_evaluation.py`. |
| Wire format depended on the networkx version: since networkx 3.6, `node_link_data` writes `edges` instead of `links`. | Observed with networkx 3.7. | `messages.route_map_to_json/_from_json` pin the `links` key on every networkx version. | Remote tests on networkx 2.8.5 and 3.7. |
| The client/service handshake compared the client's hard-coded `"1.0"` with the package version. Bumping the version broke the handshake. | Round-trip test failure: `Client-Server Version Mismatch`. | Separate `messages.PROTOCOL_VERSION = "1.0"`, accepted by old and new peers. | `test_remote_evaluation.py`. |
| Importing `airlift.evaluators.utils` (local evaluation) required redis and msgpack. | Baseline import error. | Imported lazily in `doremoteeval`. Client and service raise an install hint when the `remote` extra is missing. | Installed-wheel runs without the `remote` extra. |
| Visual demo: `--showroutes` could never be turned off (`is_flag=True, default=True`). Closing the window reopened it. Without a display, the user got a raw pyglet traceback. | Source inspection; WSL run without a display. | `--showroutes/--hideroutes`. Closing the window stops the run (status `window_closed`). No display gives a clear error, exit code 1. | `test_closing_window_stops_run` (display); Linux run below. |
| Tests wrote `scores.txt`, CSV files and `level_0.pkl` into the checkout. | Files appeared after a test run. | An autouse fixture runs each test in its own temp directory. | Checked with `git status --ignored`. |
| gym's deprecated `randint` was called during scenario generation (warning noise). | DeprecationWarning on every reset. | `integers(..., dtype=int)`, which is gym's own implementation of `randint`. | Golden trajectories are unchanged. |

## 3. Simulation semantics preserved

`airlift/tests/test_golden_trajectories.py` hashes, at every step, the rewards,
dones, active cargo, every plane's state, location, destination and cargo, and
every route's availability and malfunction counter. It covers three seeded
episodes: a small disrupted scenario with ShortestPath, the same scenario with
RandomAgent until truncation, and the full demo scenario with ShortestPath.

| Code | Python | NumPy | networkx | Result |
|---|---|---|---|---|
| Upstream `1b1b66e` (untouched clone, original pins) | 3.10.20 | 1.23.2 | 2.8.5 | 3 passed |
| This branch, oldest pins | 3.10.20 | 1.23.2 | 2.8.5 | passed |
| This branch, installed wheel | 3.10 / 3.11 / 3.12 / 3.13 (Windows) | 2.2.6 / 2.4.6 / 2.5.5 / 2.5.5 | 3.4.2 / 3.6.1 / 3.7 / 3.7 | passed |
| This branch, installed wheel | 3.12 / 3.13 (Linux) | 2.5.5 | 3.7 | passed |

Command for the upstream row (with the original requirements installed):

```console
cp airlift/tests/test_golden_trajectories.py /tmp/golden/
cd /tmp/golden
PYTHONPATH=/path/to/upstream-checkout python -m pytest test_golden_trajectories.py
```

Before the hashes were checked in, a broader comparison was run that also
included the demo scenario with RandomAgent (5000 steps, truncated). It was
identical across upstream with the old dependencies and this branch with the new
ones.

## 4. Final verification (the finished working tree)

Windows, editable dev install (`.venv`, Python 3.12.13, numpy 2.5.5, networkx 3.7,
pyglet 1.5.31):

```text
python -m pytest airlift/tests                             57 passed, 5 skipped, 2 xfailed
python -m pytest airlift/tests --run-display -m display     3 passed
python -m pytest airlift/tests --run-redis -k remote        3 passed   (fakeredis TCP server)
```

Windows, oldest dependencies, replicating CI's `oldest-dependencies` job:
`pip install -c ci/constraints-oldest.txt -e ".[remote]" pytest` on Python 3.10.20
installed numpy 1.23.2, networkx 2.8.5, Pillow 9.2.0, pandas 1.4.3, click 8.1.3,
pyglet 1.5.26, pytest 7.1.2 and redis 4.2.2. Results: core tests 57 passed,
5 skipped, 2 xfailed; display tests 3 passed.

Installed wheel outside the source tree, with no extras (`pip install <wheel>
pytest` into a fresh venv; run from a different directory with `python -I`):

```text
python -I scripts/check_installed.py
python -I -m pytest --pyargs airlift.tests
AIRLIFT_RUN_DISPLAY=1 python -I -m pytest --pyargs airlift.tests -m display   (Windows only)
```

| Platform | Python | Dependencies resolved | `check_installed.py` | Package tests | Display tests |
|---|---|---|---|---|---|
| Windows | 3.10.20 | numpy 2.2.6, pyglet 2.1.19 | pass | 51 passed, 10 skipped, 2 xfailed | 3 passed |
| Windows | 3.11.15 | numpy 2.4.6, pyglet 2.1.19 | pass | 51 passed, 10 skipped, 2 xfailed | 3 passed |
| Windows | 3.12.13 | numpy 2.5.5, pyglet 2.1.19 | pass | 51 passed, 10 skipped, 2 xfailed | 3 passed |
| Windows | 3.13.13 | numpy 2.5.5, pyglet 2.1.19 | pass | 51 passed, 10 skipped, 2 xfailed | 3 passed |
| Linux, no display | 3.12.16 | numpy 2.5.5, pyglet 2.1.19 | pass | 51 passed, 10 skipped, 2 xfailed | not run (no display) |
| Linux, no display | 3.13.18 | numpy 2.5.5, pyglet 2.1.19 | pass | 51 passed, 10 skipped, 2 xfailed | not run (no display) |

`check_installed.py` confirms that:
* the package and all five PNG assets load from site-packages;
* a frame renders to an array without opening a window;
* `airlift-demo --headless --max-steps 200` reports `step_limit` at 200 steps and
  gives the same result when repeated;
* `airlift-demo --headless --require-complete` reports `completed`: 3606 steps,
  50/50 cargo delivered on time, score 0.691703.

The 10 package-test skips are:
* 3 display tests;
* the Redis round trip (gated);
* `test_remote_packing` (no `remote` extra);
* 3 example tests and the README test (not shipped in the wheel);
* the upstream `test_max_cycles` skip.

On Linux without a display, the visual demo (`airlift-demo --max-steps 5`) exits
with code 1 and prints: `Error: Cannot open a window for the visual demo
(NoSuchDisplayException: Cannot connect to "None"). Use --headless to run without
a display.`

Remote evaluation against real Redis 7.2.7 on Linux, with the wheel installed
with the `remote` extra:
`AIRLIFT_RUN_REDIS=1 AIRLIFT_TEST_REDIS_URL=redis://127.0.0.1:6390/0 python -I -m pytest --pyargs airlift.tests -k remote`
gave 3 passed. Redis `INFO commandstats` afterwards showed `lpush`, `brpop`,
`rpush` and `blpop` at 2840 calls each: the real server carried every
client/service exchange.

Policy example: `python examples/greedy_courier.py --env-seed N --solution-seed 2`
completes with every cargo item delivered for N = 1, 2 and 3 (14/14 each).
`test_examples.py` checks this with TEST_MODE action validation enabled. Scores on
those seeds: greedy courier 0.208, 0.247 and 0.217; ShortestPath 0.133, 0.197 and
0.172; RandomAgent truncated at 2000 steps.

## 5. Python 3.14 (unsupported)

On Windows with CPython 3.14.4, the wheel was installed with
`pip install --ignore-requires-python`. `check_installed.py` passes, but
`test_saved_env` fails with `TypeError: cannot pickle 'itertools.count' object`.
`Airport.counter` holds an `itertools.count`, and Python 3.14 removed pickling
support for it (deprecated in 3.12). Fixing this changes the pickled scenario
format, so it is left to a later, versioned change, and `requires-python` stays
`<3.14`.

## 6. Not verified, and known remaining issues

* **CI has not run.** The workflow, including the macOS job and the Redis service
  container, is unexecuted. Its steps were replicated locally on Windows and
  Linux, as described above.
* Display tests ran only on Windows, with pyglet 1.5.26, 1.5.31 and 2.1.19. Window
  closing was simulated by dispatching pyglet's `on_close` event, not by a person
  clicking the button.
* `test_max_cycles` is still skipped, as upstream had it. The skip reason (a
  suspected off-by-one in PettingZoo's `max_cycles_test`) was not re-investigated.
  The test's `createenv(maxcycles)` also ignores its argument.
* Graph-space flattening (`DiGraph` `flatdim`/`flatten`) remains unimplemented.
  The two tests are strict expected failures.
* Observed but not changed, because fixing them changes behaviour beyond this
  milestone:
  * `RouteInfo` (used by `HardcodedRouteGenerator`) still has a shared default
    `NoEventIntervalGen()`.
  * `ShortestPath.plane_types` is filled once and never reset between episodes.
  * `generate_scenario(run_random=False, run_baseline=True)` hits a `NameError`,
    which a bare `except` swallows.
  * `RemoteEvaluationService` calls `exit(0)` after a submission.
  * Evaluators write results to the current directory by default.
* Remote observations change for remote clients: route availability is now live
  each step, where previously it was frozen at the first observation of each
  episode. Whether past competition evaluations ran this code path has not been
  assessed.
* Reproducibility holds for the dependency versions listed above. A future NumPy
  release could change random streams; the golden-trajectory test is there to
  detect that.
