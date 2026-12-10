"""Run a benchmark configuration and summarise the results.

Every episode gets a new environment and a new policy instance, reset with the
configured environment seed and policy seed.  All policies see the same
(scenario, environment seed) pairs, and every planned episode is reported: nothing
is filtered by its outcome.

Result document (``RESULTS_FORMAT``, version ``RESULTS_VERSION``)
-------------------------------------------------------------------
``status``
    ``succeeded`` (every episode ran without an exception), ``failed`` (at least one
    episode raised; see ``episodes[].error``) or ``interrupted`` (stopped with Ctrl+C;
    the remaining episodes are listed as ``not_run``).
``episodes``
    One record per planned episode, in plan order (scenario, seed pair, policy).
``aggregates``
    Per scenario and policy: status counts and, over the episodes that produced
    metrics, the sample count, mean, sample standard deviation (n-1), standard error
    of the mean (sd/sqrt(n)), minimum, median and maximum.  No confidence interval is
    claimed.  Scenarios are never averaged together.
``comparisons``
    Per scenario and policy pair, paired by seed: how often one policy had a lower
    score, fewer missed deliveries, or more on-time deliveries than the other, and
    the mean paired difference.
``run_info`` and every ``timing`` field
    Wall-clock data. Not reproducible: ``deterministic_view`` removes them.
"""
import contextlib
import io
import math
import platform
import re
import statistics
import time
import traceback
import warnings
from datetime import datetime, timezone
from importlib import metadata

from gym import logger

import airlift
from airlift.benchmark.config import config_digest
from airlift.benchmark.scenarios import make_env, make_policy
from airlift.runner import COMPLETED, INTERRUPTED, STEP_LIMIT, TRUNCATED, run_episode

RESULTS_FORMAT = "airlift-benchmark-results"
RESULTS_VERSION = 1

ERROR = "error"
NOT_RUN = "not_run"
EPISODE_STATUSES = (COMPLETED, TRUNCATED, STEP_LIMIT, ERROR, INTERRUPTED, NOT_RUN)
# Statuses whose episodes produced metrics (possibly partial: see the status).
MEASURED_STATUSES = (COMPLETED, TRUNCATED, STEP_LIMIT)

DEPENDENCIES = ("gym", "pettingzoo", "numpy", "networkx", "noise", "ordered-set", "pillow", "pyglet",
                "matplotlib", "pandas", "joblib", "click", "setuptools")

# Metrics aggregated per scenario and policy.  (key, description)
AGGREGATED_METRICS = (
    ("on_time_fraction", "delivered by the soft deadline / cargo generated"),
    ("delivered_on_time", "cargo delivered by its soft deadline"),
    ("delivered_late", "cargo delivered after the soft deadline, before the hard deadline"),
    ("missed", "cargo not delivered by its hard deadline"),
    ("pending", "cargo unresolved when the run stopped (truncated or step-limited runs)"),
    ("total_cost", "total flight cost of all planes"),
    ("total_lateness", "steps past soft deadlines, summed over cargo"),
    ("score", "the environment's score (lower is better)"),
    ("steps", "environment steps run"),
)

_ANSI = re.compile(r"\x1b\[[0-9;]*m")


def versions():
    """Python, platform, airlift and dependency versions."""
    found = {"airlift": airlift.__version__, "python": platform.python_version(),
             "implementation": platform.python_implementation(), "platform": platform.platform()}
    for name in DEPENDENCIES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


def plan_episodes(config, scenarios=None, policies=None, env_seeds=None):
    """The ordered list of (scenario, seed pair, policy) episodes, optionally filtered.

    Filters only select from the configuration; unknown names or seeds raise ValueError.
    """
    def check(kind, wanted, available):
        if wanted:
            unknown = sorted(set(wanted) - set(available), key=str)
            if unknown:
                raise ValueError(f"unknown {kind}: {', '.join(map(str, unknown))} "
                                 f"(configured: {', '.join(map(str, available))})")

    scenario_names = [s["name"] for s in config["scenarios"]]
    configured_seeds = [pair["env"] for pair in config["seeds"]]
    check("scenario", scenarios, scenario_names)
    check("policy", policies, config["policies"])
    check("env seed", env_seeds, configured_seeds)

    plan = []
    for scenario in config["scenarios"]:
        if scenarios and scenario["name"] not in scenarios:
            continue
        for pair in config["seeds"]:
            if env_seeds and pair["env"] not in env_seeds:
                continue
            for policy in config["policies"]:
                if policies and policy not in policies:
                    continue
                plan.append({"scenario": scenario, "policy": policy,
                             "env_seed": pair["env"], "policy_seed": pair["policy"]})
    return plan


def reproduce_command(config_source, item, heldout=False):
    source = config_source[len("bundled:"):] if config_source.startswith("bundled:") else config_source
    return ("airlift-benchmark --config {} --scenario {} --policy {} --env-seed {} --output rerun.json"
            .format(_quote(source), item["scenario"]["name"], item["policy"], item["env_seed"])) + (
                " --allow-heldout" if heldout else "")


def _quote(text):
    return f'"{text}"' if any(ch.isspace() for ch in text) else text


def run_one(world, policy_name, env_seed, policy_seed, max_steps):
    """Run one episode with a fresh environment and policy; never raises for episode errors.

    Returns an episode record (without scenario/config identification).
    """
    record = {"policy": policy_name, "env_seed": env_seed, "policy_seed": policy_seed}
    env = None
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        try:
            env = make_env(world)
            result = run_episode(env, make_policy(policy_name), env_seed=env_seed,
                                 solution_seed=policy_seed, max_steps=max_steps)
        except Exception as exc:  # recorded, reported and reflected in the exit status
            record.update({
                "status": ERROR,
                "steps": getattr(env, "_elapsed_steps", 0) if env is not None else 0,
                "error": {"type": type(exc).__name__, "message": str(exc),
                          "traceback": traceback.format_exc()},
                "cargo": None, "on_time_fraction": None, "metrics": None, "max_cycles": world["max_cycles"],
                "timing": {"total_seconds": round(time.perf_counter() - started, 3)},
            })
        else:
            cargo = result["cargo"]
            metrics = result["metrics"]
            record.update({
                "status": result["status"],
                "steps": result["steps"],
                "max_cycles": result["max_cycles"],
                "error": None,
                "cargo": cargo,
                "on_time_fraction": cargo["delivered_on_time"] / cargo["total"] if cargo["total"] else None,
                "metrics": {key: metrics[key] for key in
                            ("score", "total_cost", "total_lateness", "total_scaled_lateness",
                             "missed_deliveries", "total_cargo_generated", "dynamic_cargo_generated",
                             "total_malfunctions", "total_waiting_steps")},
                "timing": {"total_seconds": result["timing"]["total_seconds"],
                           "policy_seconds": result["timing"]["policy_seconds"],
                           "policy_ms_per_step": (round(1000 * result["timing"]["policy_seconds"] / result["steps"], 4)
                                                  if result["steps"] else None)},
            })
        finally:
            if env is not None:
                with contextlib.suppress(Exception):
                    env.close()
    record["warnings"] = sorted({_ANSI.sub("", str(w.message)).strip() for w in caught
                                 if not issubclass(w.category, DeprecationWarning)})
    return record


def run_benchmark(config, config_source="<memory>", scenarios=None, policies=None, env_seeds=None,
                  progress=None, command=None):
    """Run (a selection of) a validated configuration and return the result document.

    :parameter progress: optional callable ``progress(index, total, record)`` called after
        every episode.
    """
    plan = plan_episodes(config, scenarios, policies, env_seeds)
    previous_level = logger.min_level
    logger.set_level(logger.WARN)  # gym INFO messages would otherwise flood stderr
    started_utc = datetime.now(timezone.utc)
    started = time.perf_counter()
    episodes = []
    interrupted = False
    try:
        for index, item in enumerate(plan):
            if interrupted:
                record = {"policy": item["policy"], "env_seed": item["env_seed"],
                          "policy_seed": item["policy_seed"], "status": NOT_RUN, "steps": 0, "error": None,
                          "cargo": None, "on_time_fraction": None, "metrics": None,
                          "max_cycles": item["scenario"]["world"]["max_cycles"], "warnings": [], "timing": {}}
            else:
                try:
                    record = run_one(item["scenario"]["world"], item["policy"], item["env_seed"],
                                     item["policy_seed"], config["max_steps"])
                except KeyboardInterrupt:  # pressed outside the step loop (e.g. during reset)
                    record = {"policy": item["policy"], "env_seed": item["env_seed"],
                              "policy_seed": item["policy_seed"], "status": INTERRUPTED, "steps": 0,
                              "error": None, "cargo": None, "on_time_fraction": None, "metrics": None,
                              "max_cycles": item["scenario"]["world"]["max_cycles"], "warnings": [],
                              "timing": {}}
                if record["status"] == INTERRUPTED:
                    interrupted = True
            record = {"scenario": item["scenario"]["name"], **record,
                      "reproduce": reproduce_command(config_source, item, config["seed_set"] == "heldout")}
            episodes.append(record)
            if progress is not None and record["status"] != NOT_RUN:
                progress(index + 1, len(plan), record)
    finally:
        logger.set_level(previous_level)

    errors = sum(1 for e in episodes if e["status"] == ERROR)
    status = "interrupted" if interrupted else ("failed" if errors else "succeeded")
    counts = {s: sum(1 for e in episodes if e["status"] == s) for s in EPISODE_STATUSES}
    return {
        "format": RESULTS_FORMAT,
        "version": RESULTS_VERSION,
        "status": status,
        "summary": {"episodes_planned": len(plan), **counts},
        "config_source": config_source,
        "config_sha256": config_digest(config),
        "config": config,
        "selection": {"scenarios": sorted(scenarios) if scenarios else None,
                      "policies": sorted(policies) if policies else None,
                      "env_seeds": sorted(env_seeds) if env_seeds else None},
        "versions": versions(),
        "metric_definitions": dict(AGGREGATED_METRICS),
        "episodes": episodes,
        "aggregates": aggregate(config, episodes),
        "comparisons": compare(config, episodes),
        "run_info": {"started_utc": started_utc.isoformat(timespec="seconds"),
                     "wall_seconds": round(time.perf_counter() - started, 3),
                     "command": command},
    }


# ---------------------------------------------------------------- statistics

def describe(values):
    """Sample statistics, labelled. ``sd`` uses n-1; ``sem`` is sd/sqrt(n). None when undefined."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "sd": None, "sem": None, "min": None, "median": None, "max": None}
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else None
    return {"n": n, "mean": mean, "sd": sd, "sem": sd / math.sqrt(n) if sd is not None else None,
            "min": min(values), "median": statistics.median(values), "max": max(values)}


def _metric(record, key):
    if key == "on_time_fraction":
        return record["on_time_fraction"]
    if key in ("delivered_on_time", "delivered_late", "missed", "pending"):
        return record["cargo"][key]
    if key == "steps":
        return record["steps"]
    return record["metrics"][key]


def aggregate(config, episodes):
    """Per (scenario, policy) summaries, in configuration order."""
    out = []
    for scenario in config["scenarios"]:
        for policy in config["policies"]:
            group = [e for e in episodes if e["scenario"] == scenario["name"] and e["policy"] == policy]
            if not group:
                continue
            measured = [e for e in group if e["status"] in MEASURED_STATUSES]
            timings = [e["timing"]["policy_ms_per_step"] for e in measured
                       if e["timing"].get("policy_ms_per_step") is not None]
            out.append({
                "scenario": scenario["name"],
                "policy": policy,
                "episodes": len(group),
                "statuses": {s: sum(1 for e in group if e["status"] == s) for s in EPISODE_STATUSES},
                # False when some episodes did not produce metrics (error, interrupted, not run):
                # the statistics below then describe only the measured subset.
                "all_measured": len(measured) == len(group),
                "partial_metrics": sum(1 for e in measured if e["status"] != COMPLETED),
                "metrics": {key: describe([_metric(e, key) for e in measured if _metric(e, key) is not None])
                            for key, _ in AGGREGATED_METRICS},
                "timing": {"policy_ms_per_step": describe(timings)},
            })
    return out


def compare(config, episodes):
    """Paired, per-scenario comparisons between every pair of configured policies."""
    out = []
    policies = config["policies"]
    for scenario in config["scenarios"]:
        by_key = {(e["policy"], e["env_seed"]): e for e in episodes
                  if e["scenario"] == scenario["name"] and e["status"] in MEASURED_STATUSES}
        for i, a in enumerate(policies):
            for b in policies[i + 1:]:
                seeds = [pair["env"] for pair in config["seeds"]
                         if (a, pair["env"]) in by_key and (b, pair["env"]) in by_key]
                planned = [pair["env"] for pair in config["seeds"]
                           if any(e["scenario"] == scenario["name"] and e["env_seed"] == pair["env"]
                                  and e["policy"] in (a, b) for e in episodes)]
                if not planned:
                    continue
                entry = {"scenario": scenario["name"], "a": a, "b": b, "paired_seeds": len(seeds),
                         "unpaired_seeds": len(planned) - len(seeds), "metrics": {}}
                for key, better in (("score", "lower"), ("missed", "lower"), ("delivered_on_time", "higher"),
                                    ("total_cost", "lower")):
                    diffs = [_metric(by_key[(a, s)], key) - _metric(by_key[(b, s)], key) for s in seeds]
                    sign = -1 if better == "lower" else 1
                    entry["metrics"][key] = {
                        "better": better,
                        "a_better": sum(1 for d in diffs if sign * d > 0),
                        "b_better": sum(1 for d in diffs if sign * d < 0),
                        "ties": sum(1 for d in diffs if d == 0),
                        "difference_a_minus_b": describe(diffs),
                    }
                out.append(entry)
    return out


def deterministic_view(results):
    """The results without wall-clock data (``run_info`` and every ``timing`` field).

    Two runs of the same configuration with the same dependency versions should give
    identical deterministic views.
    """
    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items() if k not in ("timing", "run_info")}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value
    return strip(results)
