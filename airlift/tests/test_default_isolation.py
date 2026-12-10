"""Environments built from default arguments must not share mutable components.

Generators and renderers hold RNG and episode state.  When default instances were
created once at function-definition time, every environment built with defaults
shared them, so using one environment changed another's results.
"""
from airlift.envs import AirliftEnv, AirliftWorldGenerator, FlatRenderer
from airlift.envs.generators.airport_generators import RandomAirportGenerator
from airlift.envs.generators.route_generators import RouteByDistanceGenerator, LimitedDropoffEntryRouteGenerator
from airlift.solutions.baselines import RandomAgent


def _airport_snapshot(env):
    return [(a.id, tuple(a.position)) for a in env.routemap.airports]


def test_default_components_are_not_shared():
    gen1, gen2 = AirliftWorldGenerator(), AirliftWorldGenerator()
    for name in ("plane_types", "airport_generator", "route_generator", "cargo_generator",
                 "airplane_generator"):
        assert getattr(gen1, name) is not getattr(gen2, name), name
    assert gen1.routemap_updater[0] is not gen2.routemap_updater[0]

    assert AirliftEnv(gen1).renderer is not AirliftEnv(gen2).renderer

    assert RandomAirportGenerator()._mapgen is not RandomAirportGenerator()._mapgen
    assert RouteByDistanceGenerator().malfunction_generator is not RouteByDistanceGenerator().malfunction_generator
    assert (LimitedDropoffEntryRouteGenerator().malfunction_generator
            is not LimitedDropoffEntryRouteGenerator().malfunction_generator)


def test_unseeded_reset_is_unaffected_by_another_default_env():
    # Reference: seed, then draw a second (unseeded) realization.
    ref = AirliftEnv(AirliftWorldGenerator())
    ref.reset(seed=11)
    ref.reset()
    expected = _airport_snapshot(ref)

    # Same sequence, but a second default-built environment is reset in between.
    env = AirliftEnv(AirliftWorldGenerator())
    other = AirliftEnv(AirliftWorldGenerator())
    env.reset(seed=11)
    other.reset(seed=12)
    env.reset()
    assert _airport_snapshot(env) == expected


def test_rendering_reflects_own_environment():
    env = AirliftEnv(AirliftWorldGenerator())
    env.reset(seed=21)
    expected = env.render(mode="rgb_array")

    other = AirliftEnv(AirliftWorldGenerator())
    other.reset(seed=22)
    assert (env.render(mode="rgb_array") == expected).all()


def test_default_env_runs_an_episode():
    env = AirliftEnv(AirliftWorldGenerator(max_cycles=50))
    obs = env.reset(seed=5)
    solution = RandomAgent()
    solution.reset(obs, seed=6)
    done = False
    while not done:
        _, _, dones, _ = env.step(solution.policies(env.observe(), env.dones))
        done = all(dones.values())
    assert env._elapsed_steps <= 50
