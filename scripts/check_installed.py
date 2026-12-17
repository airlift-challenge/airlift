"""Smoke-test an *installed* airlift-challenge distribution.

Run it with an isolated interpreter from outside the source tree, so that the
checkout cannot be imported by accident:

    cd /some/other/dir
    python -I /path/to/airlift/scripts/check_installed.py

It checks that the package and its image assets load from the installation,
renders a frame without a window, runs the ``airlift-demo`` console script
headless (bounded, full, and repeated for determinism), and runs the
``airlift-benchmark`` smoke preset twice from its bundled configuration, comparing
the deterministic results. With the ``rl`` extra installed it also runs Gymnasium's
checker and a repeated seeded episode through ``airlift.rl``. Exits non-zero on failure.
"""
import json
import pathlib
import subprocess
import sys
import sysconfig
import tempfile
from importlib import metadata

ASSETS = ["box.png", "green_delivered.png", "plane.png", "red_missed.png", "yellow_late.png"]


def demo(*args):
    # Never select another environment's command from PATH: this check must
    # exercise the console entry point belonging to the interpreter under test.
    exe = pathlib.Path(sysconfig.get_path("scripts")) / (
        "airlift-demo.exe" if sys.platform == "win32" else "airlift-demo")
    proc = subprocess.run([exe, "--headless", *args], capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"airlift-demo {' '.join(args)} failed ({proc.returncode}):\n{proc.stderr}")
    return json.loads(proc.stdout)


def benchmark(*args):
    exe = pathlib.Path(sysconfig.get_path("scripts")) / (
        "airlift-benchmark.exe" if sys.platform == "win32" else "airlift-benchmark")
    proc = subprocess.run([exe, *args], capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"airlift-benchmark {' '.join(args)} failed ({proc.returncode}):\n{proc.stderr}")
    return proc


def without_timing(result):
    return {k: v for k, v in result.items() if k != "timing"}


def check_rl_adapter(package_dir):
    """With the ``rl`` extra installed, run Gymnasium's checker and a seeded episode through the adapter."""
    try:
        import gymnasium  # noqa: F401
    except ImportError:
        return "gymnasium not installed (rl extra); skipped"
    import warnings
    import numpy as np
    import airlift.rl
    from gymnasium.utils.env_checker import check_env
    from airlift.tests.util import generate_environment
    assert pathlib.Path(airlift.rl.__file__).resolve().is_relative_to(package_dir)

    def episode():
        env = airlift.rl.AirliftGymnasiumEnv(generate_environment(num_of_agents=2, num_of_airports=5,
                                                                  max_cycles=200))
        obs, _ = env.reset(seed=5)
        env.action_space.seed(5)
        rewards = []
        while True:
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            assert env.observation_space.contains(obs)
            rewards.append(reward)
            if terminated or truncated:
                return rewards, terminated

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(airlift.rl.AirliftGymnasiumEnv(generate_environment(num_of_agents=2)), skip_render_check=True)
    first, terminated = episode()
    assert episode() == (first, terminated), "repeated adapter episode differed"
    return {"check_env": "passed", "steps": len(first), "terminated": terminated,
            "return": float(np.sum(first)), "observation_version": airlift.rl.OBSERVATION_VERSION}


def main():
    import airlift
    from PIL import Image
    from airlift.envs.renderer import asset_path

    package_dir = pathlib.Path(airlift.__file__).resolve().parent
    source_tree = pathlib.Path(__file__).resolve().parents[1]
    if package_dir == source_tree / "airlift":
        sys.exit(f"airlift was imported from the source tree ({package_dir}); run with python -I elsewhere")
    assert metadata.version("airlift-challenge") == airlift.__version__

    for name in ASSETS:
        path = asset_path(name)
        assert path.resolve().is_relative_to(package_dir), path
        with Image.open(path) as image:
            image.load()

    from airlift.tests.util import generate_environment
    env = generate_environment(num_of_agents=2, num_of_airports=5)
    env.reset(seed=1)
    frame = env.render(mode="rgb_array")
    assert frame.ndim == 3 and frame.any()
    assert not env.renderer.is_window_open()
    env.close()

    bounded = demo("--max-steps", "200")
    assert bounded["status"] == "step_limit" and bounded["steps"] == 200, bounded["status"]
    assert without_timing(demo("--max-steps", "200")) == without_timing(bounded), "repeat run differed"

    full = demo("--require-complete")
    assert full["status"] == "completed", full["status"]

    from airlift.benchmark import deterministic_view
    presets = benchmark("--list").stdout
    assert all(name in presets for name in ("smoke", "development", "heldout")), presets
    with tempfile.TemporaryDirectory() as tmp:
        runs = []
        for name in ("a", "b"):
            output = pathlib.Path(tmp) / f"smoke-{name}.json"
            benchmark("--config", "smoke", "--quiet", "--output", str(output))
            runs.append(json.loads(output.read_text(encoding="utf-8")))
            assert (pathlib.Path(tmp) / f"smoke-{name}.md").exists()
    assert runs[0]["status"] == "succeeded", runs[0]["summary"]
    assert deterministic_view(runs[0]) == deterministic_view(runs[1]), "repeated benchmark differed"

    try:
        import redis  # noqa: F401
        remote_extra = True
    except ImportError:
        remote_extra = False

    rl_adapter = check_rl_adapter(package_dir)

    print(json.dumps({
        "package_dir": str(package_dir),
        "version": airlift.__version__,
        "python": sys.version.split()[0],
        "numpy": metadata.version("numpy"),
        "remote_extra_installed": remote_extra,
        "rl_adapter": rl_adapter,
        "assets_checked": len(ASSETS),
        "bounded_run": {"status": bounded["status"], "steps": bounded["steps"]},
        "full_run": {"status": full["status"], "steps": full["steps"], "cargo": full["cargo"],
                     "score": full["metrics"]["score"]},
        "benchmark_smoke": runs[0]["summary"],
    }, indent=2))


if __name__ == "__main__":
    main()
