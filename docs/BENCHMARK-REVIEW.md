# Independent benchmark milestone review

Reviewed implementation commit `9b920f6` against foundation `31de85b` and
BENCHMARK-MILESTONE.md. The coordinating Codex agent inspected the benchmark,
policy, simulator changes, tests, configuration, reporting, and packaging, then
independently exercised the following paths on Windows with Python 3.12.13.

## Corrections and acceptance

- Accepted the missed-cargo correction. Deadline boundary tests demonstrate the
  original bug, and a missed delivery must remain missed after later unloading.
  The changed golden case is documented; this is not universal preservation of
  historical scoring. Advanced the package from 1.1.0.dev0 to 1.1.0.dev1 so result
  provenance distinguishes this behavior from the previous foundation build.
- Fixed an output race: preflight existence checks alone allowed another run's
  output to be overwritten. Publishing now uses an atomic hard link unless
  `--overwrite` is explicit. A competing-writer regression test verifies existing
  contents survive and the command fails rather than claiming success.
- Fixed held-out rerun commands to include `--allow-heldout`. The regression
  test validates a generated command with `--dry-run`; no held-out episode runs.

No remaining blocking finding for this milestone. The deadline heuristic is a
reference policy, not a general optimizer. Paired comparisons and aggregates
retain statuses and failures, and avoid an overall ranking across scenarios.

## Independent verification

- Final source suite: **123 passed, 4 skipped, 2 expected failures**.
- Remote checks using fakeredis over TCP: **3 passed**.
- Built sdist and wheel for **1.1.0.dev1** in `dist/benchmark-review/`.
- Installed the wheel plus pytest into a fresh external environment, without
  remote or development extras. Executed with isolated Python outside the repo.
- Installed-package suite: **117 passed, 9 skipped, 2 expected failures**.
- Installed smoke script passed: five images, image rendering without a window,
  repeatable demo and benchmark runs, and full demo completion at 3,606 steps.
- Development benchmark: **150 completed episodes, no errors or truncations**.
  Repeated all 150; `deterministic_view` matched exactly, including configuration,
  versions, per-episode results, warnings, aggregates, and paired comparisons.
- Held-out seed configurations were validated only, never executed.

Commands from the source checkout (activate `.venv` first):

```console
python -m pytest airlift/tests -q
python -m pytest airlift/tests --run-redis -k remote -q
airlift-benchmark --config development --output first.json --quiet
airlift-benchmark --config development --output second.json --quiet
python -m build --outdir dist/benchmark-review
```

Reviewer result artifacts are retained locally under `dist/benchmark-review/`
as `development-results.json` and `development-report.md` (ignored by Git).
The checked-in development report's substantive outcomes were reproduced.

## Interpretation and remaining limits

On tight deadlines, mean on-time delivery was 60.0% for DeadlineAware versus
8.75% for ShortestPath over ten development seeds. This supports the new
heuristic's usefulness on this scenario, not general superiority. Four scenarios
are easy for both planners; future harder cases should be designed before
examining their rankings. These development results are not held-out evidence.

CI, macOS, Linux, real Redis, and display checks were not independently run for
this milestone. Two graph-flattening tests remain expected failures. Existing
late-delivery per-step reward accounting is still incorrect after delivery;
benchmark scores do not use those rewards, but reinforcement-learning studies
need that separate fix. Hardcoded airport generator reuse and multi-type route
configuration remain documented limitations. See BENCHMARK-VALIDATION.md and
ROADMAP.md for the implementer's broader evidence and outstanding work.
