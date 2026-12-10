# Foundation review notes

Source inspection before implementation identified these review targets:

- `test_deterministic.py` uses `all(dones1)` and `all(dones2)` in its
  lockstep helper. Those expressions inspect dictionary keys, allowing the test
  to stop after a single step. Check values and assert meaningful episode length.
- The parallel-random determinism test constructs ShortestPath agents, so it
  duplicates the shortest-path case instead of covering RandomAgent.
- AirliftEnv's default `renderer=FlatRenderer()` is shared between instances.
  Check whether creating and resetting a second environment overwrites the
  first renderer's state. Preserve callers' explicit renderer injection.
- The renderer is reset even for non-visual episodes. Headless execution must
  avoid opening a window and work without a graphical display.
- Verify result JSON distinguishes an early CLI step limit from simulator
  termination. Wall-clock timings must not be compared as deterministic metrics.
- Verify image assets from an installed wheel outside the repository, where
  accidental source-tree imports cannot conceal packaging errors.

## Independent review outcome (2026-12-09, local date)

The coordinating Codex agent reviewed the tracked diff and new implementation,
tests, example, packaging, CI, and documentation against the milestone. The
targets above are addressed, with regression coverage. No blocking defect was
found in the foundation implementation after the corrections below. This is
acceptance of Milestone 1, not completion of the full roadmap or release approval.

Corrections made during review:

- The installed-wheel smoke script selected a command from PATH before checking
  the active interpreter. It now selects the console script from that
  interpreter's scripts directory, so another installation cannot mask a defect.
- The README now states that fixing stale remote observations can change remote
  policy outcomes, despite preserving the wire format. Historical competition
  results have not been audited. Keeping the fix is appropriate: a research
  toolkit must deliver the current state, rather than silently freeze it.
- Source archives now include the verification script and dependency constraints.
- Package metadata now distinguishes local validation from configured CI.

Independent Windows/Python 3.12 verification:

- `python -m pytest airlift/tests -q`: 57 passed, 5 skipped, 2 expected failures.
- `python -m pytest airlift/tests --run-redis -k remote -q`: 3 passed, using
  fakeredis over TCP. The implementer's real Redis and Linux results were not
  independently repeated by the reviewer.
- Built source archive and wheel through `python -m build`.
- Installed the wheel plus pytest into a fresh external virtual environment,
  without development or remote extras. With isolated Python outside the repo,
  `scripts/check_installed.py` verified all five installed images, rendering to
  an array, repeatable bounded runs, and completion with 50/50 deliveries on time
  at 3,606 steps. The console-script selection correction was exercised here.
- The same isolated wheel's test suite: 51 passed, 10 skipped, 2 expected
  failures. Extra skips cover source-only examples/docs and optional dependencies.

Known limits remain explicit in VALIDATION.md and ROADMAP.md: GitHub CI and
macOS have not run; Python 3.14 is unsupported; graph flattening is incomplete;
baseline-policy reuse and other older evaluator defects need further work.
The seeded trajectory checks provide strong evidence for those scenarios, not
proof that every possible simulation remains identical.
