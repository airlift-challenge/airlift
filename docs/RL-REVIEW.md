# RL interface review

Reviewed implementation `3df1d70` and validation record `82edab1` against native
baseline `a22f778`. This is acceptance of an experimental RL integration, not a
claim that a useful cargo policy has been learned or that every observation is Markov.

## Independent checks

Windows/Python 3.12: `python -m pytest airlift/tests -q --run-redis` passed 239 tests,
with 4 display skips and 2 expected native graph-flattening failures. Remote tests
used fakeredis. After the review changes, all 46 Gymnasium adapter tests passed,
including the Gymnasium checker and the new cases below.

## Review changes

- Explicit zero or boolean slot counts now fail validation rather than silently
  selecting a default.
- A failed reset or failure encoding a state after a simulator step requires a
  successful reset before further steps. Stale action masks are invalidated.
- Cargo overflow is checked against the physical generator bound before float32
  encoding, avoiding comparisons against a rounded normalized bound.
- Documentation no longer equates shared global information with full observability
  or claims a proved Markov representation. Horizon-clipped deadlines and the
  combined loading/unloading indicator retain information limitations.

## Assessment and remaining work

The adapter provides a real Gymnasium training interface with fixed numeric spaces,
explicit busy-plane behavior, masks, scalar reward decomposition, snapshots, and
separate termination/truncation. Native batch orders are retained; independent
action components still cannot express joint capacity or competing cargo claims.
These are resolved deterministically and reported, not silently advertised as fully
masked joint legality.

The implementation agent's short PPO and MaskablePPO trials did not learn useful
deliveries. Gradient updates and successful save/load are integration evidence only.
Do not describe this as a validated learning benchmark. Before recommending training
defaults, establish a simple delivery curriculum and learning curves across multiple
training seeds, diagnose delayed credit assignment and cancellation of pending
orders, and keep separate evaluation seeds out of hyperparameter tuning. Reward
shaping, decision-time stepping or a smaller action interface would each change the
learning task and must be explicit experimental options with native-score reporting.

Plain pip installation above Python 3.10 still needs the documented PettingZoo
metadata workaround. The old native graph flattening remains unsupported; RL uses
the new encoder instead. No cross-platform, real Redis or display validation was
performed by this review. The previously recorded installed-package validation
predates these small review changes.
