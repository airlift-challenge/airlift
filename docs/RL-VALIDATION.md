# Validation record: RL readiness (1.1.0.dev3)

Evidence behind [RL-INTERFACE.md](RL-INTERFACE.md). Date 2026-12-10. Windows 11 Home 10.0.26300,
x86-64, CPU only. Code under test: commit `3df1d70` (this record was added afterwards). Baseline:
`a22f778` (`1.1.0.dev2`), as a detached git worktree for side-by-side runs. Held-out benchmark seeds
were **not** run. No hosted CI ran on these commits; the CI workflow was not changed except that the
`dev` extra now includes the `rl` extra.

## Environments

| Name | Python | How installed | Key packages |
|---|---|---|---|
| dev venv | 3.12.13 (uv-managed) | existing editable install; `uv pip install "gymnasium>=1.0,<2"` | numpy 2.5.5, networkx 3.7, gym 0.23.1, PettingZoo 1.18.1, gymnasium 1.4.0, fakeredis 2.41.0, pytest 9.2.0 |
| clean 3.10 | 3.10.20 | fresh `python -m venv`; **plain pip**: `pip install --upgrade pip`, `pip install "<checkout>[rl,remote]" fakeredis pytest`, then the starter kit's `requirements-rl.txt` and `requirements-dev.txt` | numpy 2.2.6, networkx 3.4.2, gymnasium 1.4.0, torch 2.14.1 (CPU), stable-baselines3 2.9.2, sb3-contrib 2.9.2, redis 8.1.0; `pip check`: no broken requirements |
| clean 3.11 | 3.11.15 | fresh venv, plain pip, `pip install --dry-run "<checkout>[rl]"` | — |
| no-RL 3.12 | 3.12 (uv) | `uv venv`, `uv pip install <checkout> -r <kit>/requirements-dev.txt` (no extras) | no gymnasium, no torch |

## Results

| Check | Environment | Result |
|---|---|---|
| Baseline suite at `a22f778` | dev venv | 183 passed, 5 skipped, 2 xfailed |
| `pytest airlift/tests` with `AIRLIFT_RUN_REDIS=1` (fakeredis) | dev venv | 239 passed, 4 skipped (display), 2 xfailed (graph flattening, unchanged) |
| New regression tests reverted against the old code (old event generators, old space cache and plane-type bound) | dev venv | 6 of the 11 tests then in `test_rl_readiness.py` fail, as intended (the NaN/infinity test added later passes on both: it documents existing behaviour) |
| Golden trajectories (rewards and dynamics hashes) | dev venv | unchanged |
| `airlift-benchmark --config development` at `a22f778` and at the new code | dev venv | all 150 episodes identical except `timing`; `deterministic_view` identical except the `versions` entry (airlift version string) |
| `python -I scripts/check_installed.py` from outside the checkout | clean 3.10 | passed; includes the new optional section: Gymnasium `check_env` passed, a 200-step seeded adapter episode repeated identically |
| `pytest --pyargs airlift.tests` (installed package, `AIRLIFT_RUN_REDIS=1`) | clean 3.10 | 235 passed, 8 skipped (4 display tests; 4 that need the source checkout's `examples/` and `README.md`), 2 xfailed |
| Plain pip | clean 3.11 | refused: `No matching distribution found for pettingzoo==1.18.1` (PettingZoo 1.18.1 declares `Requires-Python <3.11`). Unchanged and not fixed in this milestone. |
| Simulator without the `rl` extra | no-RL 3.12 | starter-kit suite 37 passed, 1 skipped (RL example); `import airlift.rl` raises the ImportError naming the extra |

The adapter tests (`test_gymnasium_adapter.py`, 39 tests) cover Gymnasium's `check_env` and full
masked and unmasked random episodes with space containment and reward identities on five scenario
types: static cargo, dynamic cargo with disruptions, two plane types, sparse airport/cargo/plane-type
IDs with float weights and `2**32` deadlines, and zero cargo. They also cover reproducible
`reset(seed)` in reused and fresh adapters, observation/info snapshots, nine malformed action shapes
(state unchanged), the busy/keep/hold semantics, capacity and cross-plane claims (with the simulator
issuing no warning), masked pending claims, overflow errors, rejected configurations, termination and
truncation, and the shared cargo penalty counted once.

The renderer was tested without opening a window (`test_render_window.py`: 3 passed, 1 display test
skipped). No window was opened during this validation.

## Training smoke (starter kit, clean 3.10)

`train_rl.py --timesteps 2048 --seed 0` on the kit's `tiny` scenario, then `evaluate_rl.py
--reference` on seeds 900001-900005:

| Algorithm | Gradient steps | Parameter change (L2) | Training episodes | Train time | Delivered on evaluation seeds |
|---|---|---|---|---|---|
| PPO | 160 | 2.65 | 6 | 3.7 s | 0/15 (all 5 truncated) |
| MaskablePPO | 160 | 2.62 | 6 | 5.2 s | 0/15 (all 5 truncated) |
| DeadlineAware (reference) | — | — | — | — | 15/15 (all 5 completed) |

Two longer runs with identical simulator code (50,000 steps, `--seed 1`, 3,920 gradient steps each,
95 s and 121 s): neither policy delivered any cargo on the five evaluation seeds. Mean training
episode return, first versus last quarter of training: PPO -206 / -217, MaskablePPO -265 / -245.
These runs show that training performs real updates and that saving, loading and evaluation work. They
do not show that the interface is learnable at these budgets, and no policy quality is claimed. The
trained PPO policy issued an order every step, most of whose parts were state-invalid (dropped); a
learning failure, not an adapter fault: the hand-written courier test delivers through the same
action path.

## Cost

On the 3-plane, 10-airport golden scenario, one adapter step (observation, masks and action
translation) took about 250 µs against 65 µs for a native `step(None)` (1,500 steps each, dev venv).

## Not verified

* Linux and macOS; Python 3.11 and 3.13 for the RL path (3.11+ needs the PettingZoo workaround or uv);
  GPU training; the CI workflow with the new `dev` extra.
* Display tests and visual episodes (none opened; the renderer change is limited to `close_window`).
* Real Redis (fakeredis only).
* RLlib, CleanRL or other libraries; vectorised training (`SubprocVecEnv`); large maps.
* Whether any RL method learns a competitive policy through this interface.
