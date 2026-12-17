# ✈️ Airlift Simulator

Airlift is a multi-agent simulation of an airlift operation. A fleet of planes must
pick up cargo and deliver it before its deadlines, while airports have limited
processing capacity, routes are disrupted at random, and new delivery requests
arrive during the episode. The primary objective is to meet deadlines; the
secondary objective is to keep flight cost low. Policies can use machine learning,
optimization, path-planning heuristics or anything else.

The simulator was built for the Airlift Challenge competition and is maintained
here as a research toolkit. Its agent interface is a PettingZoo `ParallelEnv`
(gym 0.23 spaces).

* Concepts, observation and action reference: [documentation](https://airlift-challenge.github.io/)
* Template for writing a solution: [starter kit](https://github.com/airlift-challenge/airlift-starter-kit)

## Supported platforms

| | Supported and tested |
|---|---|
| Python | 3.10, 3.11, 3.12, 3.13 |
| Operating systems | Linux and Windows (tested); macOS (in the CI matrix, not yet run) |
| Agent API | gym 0.23.1 and PettingZoo 1.18.1, pinned exactly |

Python 3.14 is not supported yet: saving an environment fails there. The simulator keeps its original gym and
PettingZoo APIs so that existing policies and published results stay comparable; a
full native API migration is separate from the opt-in Gymnasium adapter below.

## Installation

Python 3.10 installs with plain pip. On Python 3.11–3.13, first run
`python -m pip install --ignore-requires-python "pettingzoo==1.18.1"`, then
run the installation below. That legacy dependency declares Python `<3.11`;
we retain its API and test it on the newer interpreters using this explicit workaround.

```console
$ git clone https://github.com/airlift-challenge/airlift
$ cd airlift
$ python -m pip install .
```

The `noise` dependency (Perlin-noise maps) is compiled from source during
installation, so a C compiler is required: build-essential on Linux, the Xcode
command-line tools on macOS, or Microsoft C++ Build Tools on Windows.

Optional extras:

| Extra | Installs | Needed for |
|---|---|---|
| `remote` | redis, msgpack, msgpack-numpy | The Redis-based remote evaluation client and service |
| `video` | opencv-python | `FlatRenderer.render_to_video` |
| `rl` | gymnasium | The opt-in Gymnasium adapter `airlift.rl` (see Reinforcement learning) |
| `dev` | pytest, build, fakeredis, and the `remote` and `rl` extras | Running the test suite and building packages |

For development, use an editable install with the dev extra:
`python -m pip install -e ".[dev]"`.

## Run the demo

Run a seeded episode without a window and print a JSON result:

```console
$ airlift-demo --headless
```

The demo scenario has 30 airports, two plane types, ten planes, route disruptions
and 50 cargo deliveries. With the default seeds, the ShortestPath baseline completes
it in 3606 steps, delivering all 50 items on time, in about five seconds on a
laptop. A summary line goes to stderr and the JSON document to stdout (or to a
file, with `--output result.json`). The JSON contains:

* `status`: why the run stopped:
  * `completed`: every cargo item was delivered or missed its hard deadline, and
    no more cargo will be generated.
  * `truncated`: the scenario's step limit (`max_cycles`, 5000 for the demo) was
    reached with cargo still unresolved.
  * `step_limit`: your `--max-steps` budget ran out first. The episode is
    unfinished and the metrics are partial.
  * `window_closed`, `interrupted`: the visual run was closed, or Ctrl+C was pressed.
* `cargo`: delivered on time, delivered late, missed, and pending counts.
* `metrics`: the environment's metrics, including `score` (lower is better),
  `total_cost`, `missed_deliveries` and `total_lateness`.
* `scenario`, `seeds`, `policy`, `versions` (airlift, Python, platform and key
  dependencies) and `timing`.

Useful options: `--env-seed`, `--solution-seed`, `--policy random`,
`--max-steps N`, and `--require-complete`, which exits with code 3 unless the
status is `completed`. Run `airlift-demo --help` for the full list.

Without `--headless`, the demo draws the episode in a window. Close the window to
stop. On a machine without a display, the visual demo stops with an error that
suggests `--headless`.

## Compare policies

`airlift-benchmark` runs RandomAgent, ShortestPath and the deadline-aware reference
policy on a suite of five small scenarios (ordinary, tight deadlines, congestion,
route disruptions, dynamic cargo), with fresh environments and explicit seeds for
every episode:

```console
$ airlift-benchmark                          # smoke preset: 15 short episodes, a few seconds
$ airlift-benchmark --config development     # 5 scenarios x 10 seed pairs x 3 policies, ~20 s
```

It writes every episode, per-scenario summaries (mean, sample standard deviation,
min/median/max) and seed-paired comparisons to a JSON file and a Markdown report.
A crashed episode is recorded with its traceback and a command to rerun it, and the
command exits with code 4. Configurations are strict, versioned JSON; the presets
ship with the package. A `heldout` seed set is reserved for final evaluation and
needs `--allow-heldout`.

* [docs/BENCHMARKS.md](docs/BENCHMARKS.md): configuration format, scenarios,
  metrics, statistics and the DeadlineAware heuristic.

## Write a policy

A policy subclasses `airlift.solutions.Solution` and returns one action per plane.
[`examples/greedy_courier.py`](examples/greedy_courier.py) is a complete, runnable
example (about 100 lines). Each plane claims the cheapest cargo it can reach, flies
to it, loads it, flies it to its destination over the routes that are currently
open, and unloads it:

```console
$ python examples/greedy_courier.py --env-seed 1 --solution-seed 2
$ python examples/greedy_courier.py --policy shortest-path   # compare with a baseline
```

The core of such a policy:

```python
from airlift.envs import PlaneState
from airlift.envs.airlift_env import ActionHelper, ObservationHelper
from airlift.solutions import Solution


class MyPolicy(Solution):
    def policies(self, obs, dones, infos=None):
        state = self.get_state(obs)       # global state: route maps, active cargo, ...
        actions = {}
        for agent, agent_obs in obs.items():
            if dones[agent] or agent_obs["state"] == PlaneState.MOVING \
                    or not ObservationHelper.needs_orders(agent_obs):
                actions[agent] = None     # keep the current orders
                continue
            # Choose with ActionHelper.load_action / unload_action / takeoff_action
            actions[agent] = ActionHelper.noop_action()
        return actions
```

To evaluate any policy on any environment, use `airlift.runner.run_episode`. It
returns the same JSON-compatible result as the demo:

```python
from airlift.runner import run_episode

result = run_episode(env, MyPolicy(), env_seed=1, solution_seed=2, max_steps=None)
print(result["status"], result["cargo"], result["metrics"]["score"])
env.close()
```

The [documentation site](https://airlift-challenge.github.io/) describes the
observation fields, action semantics and scoring in detail.

## Reproducibility

* An episode is fully determined by the scenario definition, the environment seed
  (`env.reset(seed=...)`), the policy seed (`solution.reset(..., seed=...)`) and
  the dependency versions. Calling `reset()` without a seed continues the
  environment's random stream, giving a new scenario each time.
* The result JSON records the seeds and dependency versions. Everything except
  the `timing` section is reproducible.
* `airlift/tests/test_golden_trajectories.py` checks a step-by-step hash of three
  seeded episodes, recorded with the original 2023 code and dependencies and
  reproduced on Python 3.10–3.13, NumPy 1.23–2.5, Windows and Linux. If a future
  dependency release changes random-number generation, this test fails, which tells
  you that new results are not comparable with old ones.
* Starting with `1.1.0.dev1`, one scoring fix changes results deliberately: cargo that has missed its hard
  deadline now stays missed when it is later unloaded at its destination. Previously
  it turned into a late delivery after its miss penalty had been charged, and a
  delivery completing one step after the hard deadline counted as delivered. Plane
  movements are unaffected; missed counts and scores can be higher than before. In
  the golden episodes this changed one RandomAgent result (see the test).
* `1.1.0.dev2` (environment audit) changes two kinds of results deliberately:
  * **Per-step rewards**: the late penalty is no longer charged after a cargo item has
    been delivered. It used to continue every step until the episode ended, even for
    items delivered on time. Scores, cargo outcomes and plane movements are unchanged;
    reward totals from earlier versions are not comparable.
  * **Episode length**: a dynamic-cargo episode now ends (`completed`) once all cargo is
    resolved after the generator's 90% cut-off, instead of idling until `max_cycles`
    and being reported as `truncated`.

  Observations are now new objects every step (the route-map graphs remain a live,
  read-only view), malformed actions raise `InvalidActionError` before anything changes,
  and `globalstate["time_step"]` gives the current step. The opt-in RL adapter has its own
  [interface contract](docs/RL-INTERFACE.md).

  After review: `ActionHelper.sample_valid_actions` and `AirliftEnv.sample_valid_actions`
  now respect plane weight limits (counting cargo unloaded in the same order), so their
  actions are always valid; pass `respect_capacity=False` for the old sampler.
  `RandomAgent` keeps the old sampler, so its seeded results and `random_score` values
  are unchanged. The local evaluator now refuses `metadata.csv` rows whose
  `random_score` equals `baseline_score` or is not finite, because the normalised score
  is undefined for them.
* `1.1.0.dev4` fixes the terminal cargo lifecycle, a simulator bug found by a fixed
  200-case RandomAgent/ShortestPath sweep (`scripts/validate_policy_episodes.py`):
  * Delivered cargo can no longer be loaded again. Before, a plane could pick a delivered
    item up at its destination and fly it away while it still counted as delivered.
    Cargo that has missed its hard deadline can no longer be loaded either; the check is
    made when the order is carried out, so an order given at the deadline step is refused
    at the next step with a warning. Cargo at its own destination is never loaded (this
    also covers an item unloaded there earlier in the same step).
  * `cargo_at_current_airport` lists only cargo that can be picked up (released, neither
    delivered nor missed). Delivered and missed items still physically remain at their
    airport (`Airport.cargo`) and in custody checks.
  * Missed cargo on board is still unloaded automatically at the plane's next processing;
    this now also applies to cargo whose hard deadline passes in the step processing starts.
  * New helpers `Cargo.is_delivered`, `is_missed(t)`, `is_terminal(t)` and `is_loadable(t)`.
    The RL adapter masks loads whose hard deadline passes before the order is carried out.

  On the 100 development cases of the sweep, DeadlineAware results are identical and
  ShortestPath results are identical in 95; in five tight-deadline cases a ShortestPath
  load order carried out after the hard deadline is now refused, or missed cargo is
  unloaded one processing earlier. Four of them differ only in the step-by-step state; in
  the fifth the refused load left room for another item, so 5 items were missed instead
  of 6. The ShortestPath golden hashes are unchanged. `RandomAgent` samples from
  `cargo_at_current_airport`, so its seeded trajectories change from the first step a
  terminal item would have been listed or cleaned up; old RandomAgent results (and
  `random_score` values in scenario metadata generated with earlier versions) are not
  reproduced, and some of them came from invalid episodes. Code that read delivered cargo from `cargo_at_current_airport` should use
  `env.cargo_by_id`/`Airport.cargo` or `env.cargo_delivered`.
* `AirliftEnv.save`/`load` and the evaluator's scenario files use pickle. Only
  load files you trust, and expect them to load only with compatible versions of
  airlift and its dependencies.

## Tests

From a source checkout with the `dev` extra:

```console
$ python -m pytest airlift/tests                              # core tests: no display, no Redis
$ python -m pytest airlift/tests --run-display -m display     # opens windows
$ python -m pytest airlift/tests --run-redis -k remote        # remote evaluation round trip
```

The remote test starts an in-process fakeredis server unless
`AIRLIFT_TEST_REDIS_URL` points at a real Redis server, for example
`redis://127.0.0.1:6379/0`. That database is flushed. To test an installed
package, run `python -m pytest --pyargs airlift.tests`. In that form, set
`AIRLIFT_RUN_DISPLAY=1` or `AIRLIFT_RUN_REDIS=1` instead of passing the flags.

Two tests are marked as expected failures: the route-map graph space cannot be
flattened into a vector (`gym.spaces.flatten`). This is deliberate until a graph
encoding is designed for the native graph space. The opt-in RL adapter provides
a separate numeric encoder.

## Reinforcement learning (opt-in)

`airlift.rl.AirliftGymnasiumEnv` (extra `rl`) wraps an `AirliftEnv` as a single-agent Gymnasium
environment for *centralised* control: one policy orders every plane through a factored
`MultiDiscrete` action, observes fixed-size `float32` arrays with presence masks (including the
flight, processing and queue state the native observation omits), and receives the fleet's reward
with the shared cargo penalty counted once. It passes Gymnasium's `check_env`, provides action masks
for `MaskablePPO`, and separates `terminated` from `truncated`. It does not change the native
interface. The contract, its limitations and what it rejects are in
[docs/RL-INTERFACE.md](docs/RL-INTERFACE.md); plain `pip` installs it on Python 3.10 only (the
PettingZoo pin, see that document). The starter kit has a short Stable-Baselines3 training and
evaluation example.

## Remote evaluation

`airlift.evaluators` contains the evaluation used by the competition: a local
evaluator (`LocalEvaluationService`, `doeval`), and a Redis-based service and
client (`RemoteEvaluationService`, `RemoteClient`, `doremoteeval`, which need the
`remote` extra). The client and service exchange wire-protocol version
`1.0`, independently of the package version. Evaluators write result files
(`scores.txt`, CSV breakdowns) to their output directory, which defaults to the
current directory.

This development version fixes stale route observations in the remote service:
clients now receive current route availability after each step. The previous
service could keep sending the initial route state. The wire format remains
compatible, but remote policy decisions and scores can change. Record both
client and service versions when comparing runs; historical remote competition
results have not been audited for this defect.

## Known limitations

* gym 0.23.1 is unmaintained and prints a deprecation notice on import (to stderr).
  The simulator stays on it deliberately; see the roadmap.
* The visual demo needs a desktop session with OpenGL. Use `--headless` elsewhere.
* Results are only comparable across identical dependency versions; see
  Reproducibility.

# Credits
The development team consists of:
* ccafeccafe
* Adis Delanovic
* Jill Platts
* Alexa Loy
* Andre Beckus

This competition and code-base was heavily influenced by the [Flatland challenge](https://gitlab.aicrowd.com/flatland/flatland/), and incorporates some structure and code fragments from this competition.
We are grateful to the [companies and people](https://gitlab.aicrowd.com/flatland/flatland/#-credits) that created this great open source environment.

Distribution Statement A: Approved for Public Release; Distribution Unlimited: Case Number: AFRL-2023-5590, CLEARED on 03 Nov 2023
