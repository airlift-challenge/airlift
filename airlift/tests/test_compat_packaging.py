"""Dependency compatibility and packaging checks."""
import pickle
from importlib import metadata

import numpy as np
from gym.utils import seeding
from PIL import Image

import airlift
from airlift.envs.renderer import ASSET_DIR, asset_path
from airlift.solutions.baselines import ShortestPath
from airlift.tests.util import generate_environment

ASSETS = ["box.png", "green_delivered.png", "plane.png", "red_missed.png", "yellow_late.png"]


def test_gym_rng_pickle_round_trip_preserves_stream():
    rng, _ = seeding.np_random(1234)
    rng.random(5)
    clone = pickle.loads(pickle.dumps(rng))
    assert type(clone) is seeding.RandomNumberGenerator
    np.testing.assert_array_equal(clone.random(10), rng.random(10))
    assert clone.integers(0, 1000, size=5).tolist() == rng.integers(0, 1000, size=5).tolist()


def test_gym_rng_pickles_reference_gym_constructor():
    # Pickles must keep referring to gym's constructor so older readers can load them.
    rng, _ = seeding.np_random(1)
    assert b"RandomNumberGenerator._generator_ctor" in pickle.dumps(rng)
    assert b"airlift" not in pickle.dumps(rng)


def test_legacy_single_argument_constructor_still_works():
    # Pickles written with NumPy < 1.25 call the constructor with a bit-generator name only.
    rng = seeding.RandomNumberGenerator._generator_ctor("PCG64")
    assert type(rng) is seeding.RandomNumberGenerator


def test_saved_environment_continues_identically(tmp_path):
    env = generate_environment(num_of_agents=2, num_of_airports=6)
    env.reset(seed=42)
    path = tmp_path / "env.pkl"
    env.save(path)
    loaded = type(env).load(path)

    obs_a = env.reset()  # unseeded resets continue each copy's RNG stream
    obs_b = loaded.reset()
    for a, b in ((env, obs_a), (loaded, obs_b)):
        solution = ShortestPath()
        solution.reset(b, seed=1)
        for _ in range(50):
            a.step(solution.policies(a.observe(), a.dones))
    assert env.metrics == loaded.metrics
    assert [(c.id, c.delivery_time) for c in env.cargo] == [(c.id, c.delivery_time) for c in loaded.cargo]


def test_assets_ship_with_the_package():
    assert ASSET_DIR.parent.name == "envs" and ASSET_DIR.is_dir()
    for name in ASSETS:
        with Image.open(asset_path(name)) as image:
            image.load()
            assert image.size[0] > 0


def test_render_to_rgb_array_without_window():
    env = generate_environment(num_of_agents=2, num_of_airports=5)
    env.reset(seed=3)
    frame = env.render(mode="rgb_array")
    assert frame.ndim == 3 and frame.shape[2] == 3 and frame.any()
    assert not env.renderer.is_window_open()


def test_version_matches_distribution_metadata():
    assert metadata.version("airlift-challenge") == airlift.__version__


def test_public_root_exports_kept():
    # Exported by airlift/__init__.py since 1.0; kept for existing code.
    assert airlift.ROOT_PATH.is_dir()
    assert str(airlift.ROOT_PATH) == airlift.ROOT_DIR
