> Generated on 2026-12-09 by `airlift-benchmark --config development --report docs/BENCHMARK-DEVELOPMENT-REPORT.md`
> (Windows 11, Python 3.12.13). Everything below this note is the tool's unedited
> output. All ten development seed pairs are included; the held-out seeds were not
> run. Interpretation and caveats: [BENCHMARK-VALIDATION.md](BENCHMARK-VALIDATION.md).

# Airlift benchmark: development

* Status: **succeeded**  (150 planned, 150 completed)
* Configuration: `bundled:development`, seed set `development`, sha256 `20be428751ccb47d…`
* Seed pairs (env/policy): 1001/5001, 1002/5002, 1003/5003, 1004/5004, 1005/5005, 1006/5006, 1007/5007, 1008/5008, 1009/5009, 1010/5010
* Step budget: none (run to the end)
* airlift 1.1.0.dev0, Python 3.12.13 (Windows-11-10.0.26300-SP0), numpy 2.5.5, networkx 3.7, gym 0.23.1, pettingzoo 1.18.1

Values are mean ± sample standard deviation (n−1) across seed pairs, with n the
number of episodes that produced metrics. No confidence intervals are claimed:
with few seeds, treat differences smaller than the spread as unresolved.
Scenarios are reported separately and never averaged together. Lower score, cost,
lateness and missed counts are better. Policy time is wall-clock milliseconds per
step, measured on this machine, and is not reproducible.

## ordinary

Reference scenario: 12 airports, 4 planes, 16 cargo items released over the first 100 steps, generous deadlines, no route disruptions.

| Policy | Episodes | On time (%) | Late | Missed | Pending | Flight cost | Lateness | Score | Policy ms/step |
|---|---|---|---|---|---|---|---|---|---|
| random | 10 completed | 3.1 ± 6.1 | 1.1 ± 0.9 | 14.4 ± 1.3 | 0.0 ± 0.0 | 89.9 ± 33.5 | 252.0 ± 277.4 | 145.051 ± 12.207 | 0.004 ± 0.000 |
| shortest-path | 10 completed | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 33.4 ± 5.5 | 0.0 ± 0.0 | 0.132 ± 0.023 | 0.098 ± 0.004 |
| deadline-aware | 10 completed | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 34.2 ± 5.2 | 0.0 ± 0.0 | 0.134 ± 0.013 | 0.026 ± 0.008 |

Paired by seed (A better / B better / ties; mean difference A − B ± sd):

| A vs B | Pairs | Score (lower better) | Missed (lower better) | On time (higher better) |
|---|---|---|---|---|
| random vs shortest-path | 10 | 0/10/0; 144.919 ± 12.203 | 0/10/0; 14.40 ± 1.26 | 0/10/0; -15.50 ± 0.97 |
| random vs deadline-aware | 10 | 0/10/0; 144.917 ± 12.208 | 0/10/0; 14.40 ± 1.26 | 0/10/0; -15.50 ± 0.97 |
| shortest-path vs deadline-aware | 10 | 7/3/0; -0.002 ± 0.016 | 0/0/10; 0.00 ± 0.00 | 0/0/10; 0.00 ± 0.00 |

## tight-deadlines

As ordinary, but soft/hard deadline multipliers 1.5/3 instead of 8/16.

| Policy | Episodes | On time (%) | Late | Missed | Pending | Flight cost | Lateness | Score | Policy ms/step |
|---|---|---|---|---|---|---|---|---|---|
| random | 10 completed | 0.6 ± 2.0 | 0.1 ± 0.3 | 15.8 ± 0.4 | 0.0 ± 0.0 | 32.3 ± 10.5 | 6.6 ± 20.9 | 158.211 ± 4.047 | 0.004 ± 0.000 |
| shortest-path | 10 completed | 8.8 ± 8.9 | 11.8 ± 2.0 | 2.8 ± 2.5 | 0.0 ± 0.0 | 32.6 ± 5.7 | 410.9 ± 94.5 | 33.898 ± 25.046 | 0.097 ± 0.004 |
| deadline-aware | 10 completed | 60.0 ± 15.6 | 6.3 ± 2.4 | 0.1 ± 0.3 | 0.0 ± 0.0 | 33.8 ± 5.1 | 186.7 ± 125.0 | 3.506 ± 4.096 | 0.027 ± 0.009 |

Paired by seed (A better / B better / ties; mean difference A − B ± sd):

| A vs B | Pairs | Score (lower better) | Missed (lower better) | On time (higher better) |
|---|---|---|---|---|
| random vs shortest-path | 10 | 0/10/0; 124.314 ± 25.100 | 0/10/0; 13.00 ± 2.54 | 0/6/4; -1.30 ± 1.49 |
| random vs deadline-aware | 10 | 0/10/0; 154.705 ± 7.062 | 0/10/0; 15.70 ± 0.67 | 0/10/0; -9.50 ± 2.51 |
| shortest-path vs deadline-aware | 10 | 0/10/0; 30.392 ± 24.341 | 0/8/2; 2.70 ± 2.50 | 0/10/0; -8.20 ± 2.86 |

## congestion

As ordinary, but processing time 6 instead of 3, one plane processed at a time per airport instead of two, and 8 planes instead of 4.

| Policy | Episodes | On time (%) | Late | Missed | Pending | Flight cost | Lateness | Score | Policy ms/step |
|---|---|---|---|---|---|---|---|---|---|
| random | 10 completed | 3.8 ± 5.3 | 0.9 ± 1.0 | 14.5 ± 1.2 | 0.0 ± 0.0 | 173.2 ± 60.6 | 202.6 ± 228.5 | 146.836 ± 11.460 | 0.007 ± 0.001 |
| shortest-path | 10 completed | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 41.6 ± 7.8 | 0.0 ± 0.0 | 0.327 ± 0.054 | 0.117 ± 0.006 |
| deadline-aware | 10 completed | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 34.4 ± 6.4 | 0.0 ± 0.0 | 0.270 ± 0.033 | 0.044 ± 0.014 |

Paired by seed (A better / B better / ties; mean difference A − B ± sd):

| A vs B | Pairs | Score (lower better) | Missed (lower better) | On time (higher better) |
|---|---|---|---|---|
| random vs shortest-path | 10 | 0/10/0; 146.509 ± 11.485 | 0/10/0; 14.50 ± 1.18 | 0/10/0; -15.40 ± 0.84 |
| random vs deadline-aware | 10 | 0/10/0; 146.566 ± 11.462 | 0/10/0; 14.50 ± 1.18 | 0/10/0; -15.40 ± 0.84 |
| shortest-path vs deadline-aware | 10 | 0/10/0; 0.057 ± 0.040 | 0/0/10; 0.00 ± 0.00 | 0/0/10; 0.00 ± 0.00 |

## disruptions

As ordinary, but routes break down: on average 0.3 new disruptions per step, each lasting 11 to 30 steps.

| Policy | Episodes | On time (%) | Late | Missed | Pending | Flight cost | Lateness | Score | Policy ms/step |
|---|---|---|---|---|---|---|---|---|---|
| random | 10 completed | 3.1 ± 3.3 | 0.8 ± 0.9 | 14.7 ± 1.3 | 0.0 ± 0.0 | 94.3 ± 29.4 | 129.0 ± 191.5 | 147.752 ± 12.165 | 0.004 ± 0.000 |
| shortest-path | 10 completed | 99.4 ± 2.0 | 0.1 ± 0.3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 35.5 ± 6.8 | 1.3 ± 4.1 | 0.146 ± 0.031 | 0.097 ± 0.004 |
| deadline-aware | 10 completed | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 34.6 ± 5.3 | 0.0 ± 0.0 | 0.136 ± 0.014 | 0.028 ± 0.007 |

Paired by seed (A better / B better / ties; mean difference A − B ± sd):

| A vs B | Pairs | Score (lower better) | Missed (lower better) | On time (higher better) |
|---|---|---|---|---|
| random vs shortest-path | 10 | 0/10/0; 147.607 ± 12.157 | 0/10/0; 14.70 ± 1.25 | 0/10/0; -15.40 ± 0.52 |
| random vs deadline-aware | 10 | 0/10/0; 147.616 ± 12.160 | 0/10/0; 14.70 ± 1.25 | 0/10/0; -15.50 ± 0.53 |
| shortest-path vs deadline-aware | 10 | 6/4/0; 0.010 ± 0.032 | 0/0/10; 0.00 ± 0.00 | 0/1/9; -0.10 ± 0.32 |

## dynamic-cargo

As ordinary, but only 6 cargo items exist at the start; up to 14 more appear during the episode (on average one every 50 steps).

| Policy | Episodes | On time (%) | Late | Missed | Pending | Flight cost | Lateness | Score | Policy ms/step |
|---|---|---|---|---|---|---|---|---|---|
| random | 10 completed | 4.0 ± 5.2 | 2.7 ± 1.9 | 16.5 ± 1.7 | 0.0 ± 0.0 | 158.2 ± 34.0 | 438.5 ± 298.6 | 166.686 ± 16.640 | 0.004 ± 0.000 |
| shortest-path | 10 completed | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 69.9 ± 10.0 | 0.0 ± 0.0 | 0.222 ± 0.034 | 0.092 ± 0.003 |
| deadline-aware | 10 completed | 100.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 72.2 ± 10.9 | 0.0 ± 0.0 | 0.229 ± 0.035 | 0.014 ± 0.001 |

Paired by seed (A better / B better / ties; mean difference A − B ± sd):

| A vs B | Pairs | Score (lower better) | Missed (lower better) | On time (higher better) |
|---|---|---|---|---|
| random vs shortest-path | 10 | 0/10/0; 166.464 ± 16.629 | 0/10/0; 16.50 ± 1.72 | 0/10/0; -19.20 ± 1.03 |
| random vs deadline-aware | 10 | 0/10/0; 166.457 ± 16.639 | 0/10/0; 16.50 ± 1.72 | 0/10/0; -19.20 ± 1.03 |
| shortest-path vs deadline-aware | 10 | 6/4/0; -0.007 ± 0.013 | 0/0/10; 0.00 ± 0.00 | 0/0/10; 0.00 ± 0.00 |

