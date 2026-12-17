"""Source-checkout validation: 200 paired-policy cases, each repeated on a reused environment.

Run with python scripts/validate_policy_episodes.py --output <new.jsonl>.
Uses development scenario definitions, independent validation seeds, and test invariant helpers.
Failures are recorded rather than filtered; a nonzero exit blocks downstream experiments.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import airlift
from airlift.benchmark.config import load_config
from airlift.benchmark.scenarios import make_env, make_policy
from airlift.tests.test_environment_audit import fingerprint
from airlift.tests.test_invariants import check_invariants


def episode(env, policy_name, env_seed, policy_seed):
    obs = env.reset(seed=env_seed)
    policy = make_policy(policy_name)
    policy.reset(obs, seed=policy_seed)
    history = {"ids": [], "delivered": {}, "missed": set()}
    digest = hashlib.sha256()
    total_reward = 0.0
    step = 0
    while True:
        check_invariants(env, history)
        if step % 25 == 0 or all(env.dones.values()):
            assert env.state_space().contains(env.state()), ("state space", step)
            for agent in env.possible_agents:
                assert env.observation_space(agent).contains(env.observe(agent)), ("observation space", agent, step)
        digest.update(fingerprint(env).encode())
        if all(env.dones.values()):
            break
        assert step < env.max_cycles, "episode exceeded max_cycles"
        obs, rewards, dones, _ = env.step(policy.policies(obs, env.dones, infos=env.info))
        components = env.reward_components
        for agent, reward in rewards.items():
            assert math.isfinite(reward)
            expected = -(components["cargo_penalty"] + components["movement_penalty"].get(agent, 0))
            assert math.isclose(reward, expected, rel_tol=1e-12, abs_tol=1e-12)
        total_reward += sum(rewards.values())
        digest.update(json.dumps(rewards, sort_keys=True).encode())
        step += 1
    reason = env.episode_end_reason()
    assert reason in ("completed", "truncated"), reason
    if reason == "completed":
        assert all(env.cargo_done(c) for c in env.cargo)
        assert not env.world_generator.cargo_generator.will_generate_more_cargo()
    else:
        assert step == env.max_cycles
    metrics = dict(env.metrics._asdict())
    assert all(math.isfinite(float(v)) for v in metrics.values() if isinstance(v, (int, float)))
    return {"steps": step, "end_reason": reason, "metrics": metrics,
            "reward_sum": total_reward, "trajectory_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config, _, _ = load_config("development")
    failed = 0
    case = 0
    with args.output.open("x", encoding="utf-8") as stream:
        for scenario in config["scenarios"]:
            for index in range(20):
                for name in ("random", "shortest-path"):
                    case += 1
                    record = {"case": case, "scenario": scenario["name"], "world": scenario["world"],
                              "policy": name, "env_seed": 210001 + index, "policy_seed": 310001 + index,
                              "airlift_version": airlift.__version__}
                    env = make_env(scenario["world"])
                    try:
                        first = episode(env, name, record["env_seed"], record["policy_seed"])
                        second = episode(env, name, record["env_seed"], record["policy_seed"])
                        assert first == second, "reused-environment seeded replay differs"
                        record.update(status="passed", result=first, repeated_identically=True)
                    except Exception:
                        failed += 1
                        record.update(status="failed", error=traceback.format_exc())
                    finally:
                        env.close()
                    stream.write(json.dumps(record, default=str) + "\n")
                    stream.flush()
                    if case % 10 == 0 or record["status"] == "failed":
                        print(f"{case}/200 cases; failures={failed}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
