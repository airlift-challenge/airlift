# Gate before RL method development

The fixed validation plan is 200 cases: RandomAgent and ShortestPath each run on
five development scenario definitions (ordinary, tight deadlines, congestion,
disruptions and dynamic cargo), using 20 environment/policy seed pairs.
Environment seeds are 210001–210020; policy seeds are 310001–310020. No benchmark
held-out seeds or starter-kit RL evaluation seeds are used. Scenario parameters
are copied into every result row.

Each passing case must also reproduce exactly after resetting the same environment
with the same seeds and a fresh policy: 400 episode executions for a passing sweep.
The per-step checks cover unique cargo custody, conserved cargo counts, plane and
airport capacity, delivery location and deadlines, irreversible delivery/miss state,
and observation agreement with the simulator. Declared state and observation spaces
are checked at reset, every 25 steps and episode end. Rewards must be finite and
match their recorded shared-cargo/per-plane-movement decomposition. Episodes must
terminate or truncate within their configured horizon; a poor policy's missed
deliveries are not a test failure. Replays compare trajectory hashes, rewards,
metrics and end reasons.

Run from the source checkout with test dependencies installed:

```console
python scripts/validate_policy_episodes.py --output dist/policy-validation-200.jsonl
python -m pytest airlift/tests -q --run-redis
```

The runner refuses to overwrite results and records tracebacks for failed cases.
Every case is attempted; failed cases stop at their first violated assertion and
are not counted as completed episodes. Preserve the initial results and use a new
filename for a corrected sweep. Do not weaken an invariant merely to pass the gate:
confirm whether the invariant or simulator is wrong using a focused reproducer.

The separate RL-method development task may start only after the full fixed sweep
and regression suite pass. That is bounded evidence of correctness, not an
exhaustive proof or evidence that either baseline is a good policy. Subsequent RL
work must research primary literature on related routing/scheduling problems,
specify training and validation partitions before comparing approaches, report
native cargo/score outcomes alongside return, and avoid tuning on reserved final
evaluation seeds.
