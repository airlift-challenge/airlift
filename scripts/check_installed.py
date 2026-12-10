"""Smoke-test an *installed* airlift-challenge distribution.

Run it with an isolated interpreter from outside the source tree, so that the
checkout cannot be imported by accident:

    cd /some/other/dir
    python -I /path/to/airlift/scripts/check_installed.py

It checks that the package and its image assets load from the installation,
renders a frame without a window, and runs the ``airlift-demo`` console script
headless (bounded, full, and repeated for determinism). Exits non-zero on failure.
"""
import json
import pathlib
import subprocess
import sys
import sysconfig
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


def without_timing(result):
    return {k: v for k, v in result.items() if k != "timing"}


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

    try:
        import redis  # noqa: F401
        remote_extra = True
    except ImportError:
        remote_extra = False

    print(json.dumps({
        "package_dir": str(package_dir),
        "version": airlift.__version__,
        "python": sys.version.split()[0],
        "numpy": metadata.version("numpy"),
        "remote_extra_installed": remote_extra,
        "assets_checked": len(ASSETS),
        "bounded_run": {"status": bounded["status"], "steps": bounded["steps"]},
        "full_run": {"status": full["status"], "steps": full["steps"], "cargo": full["cargo"],
                     "score": full["metrics"]["score"]},
    }, indent=2))


if __name__ == "__main__":
    main()
