# Benchmark milestone specification

## Goal

Make it possible to compare planning policies fairly across a small, interpretable
scenario suite. This milestone adds measurement infrastructure and a useful
deadline-aware reference policy; it does not promise that the new policy wins.

Baseline for review: `31de85b` on `improve/research-toolkit`.

## Required outcomes

1. An installed `airlift-benchmark` command runs RandomAgent, ShortestPath, and
   a new deadline-aware policy on identical scenario/environment-seed pairs.
   Each episode receives fresh environment and policy instances and explicit
   policy seeds. Provide bounded smoke and substantive development presets.
2. A versioned JSON configuration fully describes scenarios and experiment
   seeds. Ship configurations with the package so commands work outside a
   checkout. Validate input and reject unknown fields and unsupported versions.
   Do not use pickle or executable imports as the configuration format.
3. Include small named scenarios for ordinary delivery, tight deadlines,
   airport congestion, route disruptions, and dynamic cargo. Document exactly
   which parameters differ and avoid claiming that names prove difficulty.
   Define separate development and held-out seed sets. Do not tune against or
   run held-out seeds for this milestone's policy-development report.
4. The new policy should consider delivery deadlines, travel time, processing,
   aircraft capacity, current route availability, and exclusive assignments.
   Handle unavailable cargo, unreachable destinations, disruptions, completed
   agents, and resets. Use observations only, with deterministic tie-breaking.
   Document assumptions, limitations, and heuristic choices. Add focused
   scenarios proving deadline prioritization and reset/assignment correctness.
5. Save individual episode records plus aggregates for on-time delivery,
   missed/pending cargo, flight cost, lateness, existing score, and policy
   decision time. Preserve configuration, package/dependency versions, seeds,
   stopping reason, and failures. Wall-clock measures are nondeterministic.
   Report sample counts and dispersion across seeds, clearly labeling any
   uncertainty estimator. Never drop failures or truncated runs silently.
   Do not rank policies using an unexplained average across different scenarios.
6. Provide useful progress/errors, safe output handling, and an explicit
   nonzero exit status for failed experiments. A results file must not report
   success after a crashed episode. Save enough detail to reproduce failures.
7. Fix evidenced correctness issues supporting experiments: ShortestPath
   reset leakage, RouteInfo shared default, baseline-only scenario generation,
   and the max-cycles test. Preserve existing seeded golden trajectories unless
   a demonstrated bug requires a clearly documented behavior change.
8. Add invariant tests for cargo custody/conservation, capacity, and deadline
   boundaries where existing coverage is insufficient. Test meaningful behavior,
   not just configuration values or private helper implementations.
9. Document exact quick-start commands, metric meanings, known limitations,
   and a development benchmark report generated from actual runs. Add bounded
   CI smoke coverage and verify the installed wheel outside the checkout.

## Acceptance and review

Run all core tests and relevant remote regression checks. Repeat a benchmark
configuration and compare every deterministic result field. Exercise failure
reporting and invalid configuration. Verify policy reuse/reset behavior and
an installation with no remote extras. Run a development suite with multiple
seeds and report the actual outcome without selecting only favorable seeds.

Opus 5.5 implements this specification. The coordinating Codex agent reviews
the diff, checks algorithm and aggregation semantics, independently validates
critical paths, and records remaining limitations. No push or release is part
of this milestone. Replay UI, rolling-horizon optimization, Python 3.14 support,
and Gymnasium migration remain separate future work.
