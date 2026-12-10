"""Run a seeded episode and summarise it as a JSON-serialisable result.

``run_episode`` drives any :class:`~airlift.solutions.Solution` through one episode
of an :class:`~airlift.envs.AirliftEnv`, optionally bounded by a step budget, and
returns a plain dictionary (see ``RESULT_SCHEMA_VERSION``) describing why the run
stopped, how every cargo item ended up, and the environment's metrics.

Run statuses
------------
``completed``
    Every cargo item was delivered or missed its hard deadline and no further
    cargo will be generated: the environment ended the episode on its own terms.
    (If this happens on the environment's final allowed step, the episode counts
    as completed rather than truncated.)
``truncated``
    The environment reached its ``max_cycles`` limit with cargo still unresolved.
``step_limit``
    The caller's ``max_steps`` budget ran out first.  The episode is unfinished,
    so ``metrics`` describe a partial episode (pending cargo is not "missed").
``window_closed``
    A rendered run stopped because the viewer closed the window.
``interrupted``
    The run was stopped with Ctrl+C (KeyboardInterrupt).

Determinism: for a fixed scenario definition, seeds and dependency versions,
everything in the result except the ``timing`` section is reproducible.
"""
import contextlib
import math
import platform
import sys
import time
from importlib import metadata

import numpy as np

import airlift

RESULT_SCHEMA_VERSION = 1

COMPLETED = "completed"
TRUNCATED = "truncated"
STEP_LIMIT = "step_limit"
WINDOW_CLOSED = "window_closed"
INTERRUPTED = "interrupted"

_STATUS_DETAIL = {
    COMPLETED: "All cargo was delivered or missed and no more cargo will be generated.",
    TRUNCATED: "The environment reached its max_cycles limit before all cargo was resolved.",
    STEP_LIMIT: "The max_steps budget ran out before the episode finished; metrics are partial.",
    WINDOW_CLOSED: "The render window was closed before the episode finished; metrics are partial.",
    INTERRUPTED: "The run was interrupted before the episode finished; metrics are partial.",
}

_VERSIONED_PACKAGES = ("numpy", "gym", "pettingzoo", "networkx")


def run_episode(env, solution, env_seed=None, solution_seed=None, max_steps=None,
                render=False, frame_pause_time=0.0):
    """
    Run one episode and return a result dictionary.

    :parameter env: an ``AirliftEnv`` (it is reset here with ``env_seed``).
    :parameter solution: a ``Solution`` (it is reset here with ``solution_seed``).
    :parameter env_seed: environment seed; ``None`` draws a fresh scenario.
    :parameter solution_seed: solution seed.
    :parameter max_steps: optional budget of environment steps for this run.
    :parameter render: render every step to a window (``env.render()``).
    :parameter frame_pause_time: seconds to sleep after each rendered frame.
    :return: a JSON-serialisable dictionary; see the module docstring.

    The caller owns ``env`` and should call ``env.close()`` when done with it.
    """
    if max_steps is not None and max_steps < 0:
        raise ValueError("max_steps must be non-negative")

    started = time.perf_counter()
    obs = env.reset(seed=env_seed)
    solution.reset(obs, env.observation_spaces, env.action_spaces, solution_seed)
    reset_seconds = time.perf_counter() - started

    status = None
    steps = 0
    infos = None
    policy_seconds = 0.0
    try:
        while True:
            if max_steps is not None and steps >= max_steps:
                status = STEP_LIMIT
                break
            decision_started = time.perf_counter()
            actions = solution.policies(env.observe(), env.dones, infos=infos)
            policy_seconds += time.perf_counter() - decision_started
            _, _, dones, infos = env.step(actions)
            steps += 1

            if render:
                env.render()
                renderer = env.renderer
                if getattr(renderer, "close_requested", False) or not renderer.is_window_open():
                    status = WINDOW_CLOSED
                    break
                if frame_pause_time > 0:
                    time.sleep(frame_pause_time)

            if all(dones.values()):
                status = _classify_finished_episode(env)
                break
    except KeyboardInterrupt:
        status = INTERRUPTED

    return _build_result(env, solution, status, steps, max_steps, env_seed, solution_seed,
                         reset_seconds, time.perf_counter() - started, policy_seconds)


def _classify_finished_episode(env):
    cargo_generator = env.world_generator.cargo_generator
    if all(env.cargo_done(c) for c in env.cargo) and not cargo_generator.will_generate_more_cargo():
        return COMPLETED
    if env.pickuponly:
        return COMPLETED  # pick-up-only goal: every plane has picked up cargo
    if env._elapsed_steps >= env.max_cycles:
        return TRUNCATED
    raise RuntimeError("Environment reported done without a recognised reason")


def _cargo_summary(env):
    summary = {"total": 0, "delivered": 0, "delivered_on_time": 0, "delivered_late": 0,
               "missed": 0, "pending": 0}
    for cargo in env.cargo:
        summary["total"] += 1
        if env.cargo_delivered(cargo):
            summary["delivered"] += 1
            if cargo.delivery_time <= cargo.soft_deadline:
                summary["delivered_on_time"] += 1
            else:
                summary["delivered_late"] += 1
        elif env.cargo_missed(cargo):
            summary["missed"] += 1
        else:
            summary["pending"] += 1
    return summary


def _versions():
    versions = {"airlift": airlift.__version__,
                "python": platform.python_version(),
                "platform": platform.platform()}
    for package in _VERSIONED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:  # pragma: no cover
            versions[package] = None
    return versions


def to_jsonable(value):
    """Convert numpy scalars/arrays, tuples and named tuples into plain JSON types."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if hasattr(value, "_asdict"):
        return to_jsonable(value._asdict())
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None  # JSON has no NaN/Infinity
    return value


def _build_result(env, solution, status, steps, max_steps, env_seed, solution_seed,
                  reset_seconds, total_seconds, policy_seconds=0.0):
    with contextlib.redirect_stdout(sys.stderr):  # metrics code may log via print()
        metrics = env.metrics
        scenario = env.env_info
    return to_jsonable({
        "schema_version": RESULT_SCHEMA_VERSION,
        "status": status,
        "status_detail": _STATUS_DETAIL[status],
        "episode_done": all(env.dones.values()),
        "steps": steps,
        "elapsed_steps": env._elapsed_steps,
        "max_steps": max_steps,
        "max_cycles": env.max_cycles,
        "policy": solution.name,
        "seeds": {"env": env_seed, "solution": solution_seed},
        "cargo": _cargo_summary(env),
        "metrics": metrics,
        "scenario": scenario,
        "versions": _versions(),
        # Wall-clock measurements: not reproducible, never compare them as results.
        # policy_seconds covers the solution.policies() calls (not reset).
        "timing": {"reset_seconds": round(reset_seconds, 3), "total_seconds": round(total_seconds, 3),
                   "policy_seconds": round(policy_seconds, 6)},
    })
