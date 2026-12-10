import contextlib
import json
import sys

import click
from gym import logger

from airlift.envs.plane_types import PlaneType
from airlift.envs.generators.cargo_generators import DynamicCargoGenerator
from airlift.envs.airlift_env import AirliftEnv
from airlift.envs.events.event_interval_generator import EventIntervalGenerator
from airlift.envs.generators.airplane_generators import AirplaneGenerator
from airlift.envs.generators.airport_generators import RandomAirportGenerator
from airlift.envs.generators.route_generators import RouteByDistanceGenerator, LimitedDropoffEntryRouteGenerator
from airlift.envs.generators.map_generators import PerlinMapGenerator
from airlift.envs.generators.world_generators import AirliftWorldGenerator

from airlift.envs.renderer import FlatRenderer
from airlift.runner import run_episode, COMPLETED, INTERRUPTED
from airlift.solutions.baselines import ShortestPath, RandomAgent

DEFAULT_ENV_SEED = 325
DEFAULT_SOLUTION_SEED = 4594454

POLICIES = {
    "shortest-path": ShortestPath,
    "random": RandomAgent,
}

# Exit codes beyond click's own (0 = success, 1 = error, 2 = usage error).
EXIT_INCOMPLETE = 3
EXIT_INTERRUPTED = 130


def create_env(showroutes=False):
    multiple_plane_types = [PlaneType(id=0, max_range=1, speed=0.05, max_weight=20),
                            PlaneType(id=1, max_range=1, speed=0.05, max_weight=10)]
    return AirliftEnv(
        AirliftWorldGenerator(
            plane_types=multiple_plane_types,
            airport_generator=RandomAirportGenerator(mapgen=PerlinMapGenerator(),
                                                     max_airports=30,
                                                     num_drop_off_airports=6,
                                                     num_pick_up_airports=6,
                                                     processing_time=10,
                                                     working_capacity=2,
                                                     airports_per_unit_area=2),
            route_generator=LimitedDropoffEntryRouteGenerator(
                malfunction_generator=EventIntervalGenerator(
                    min_duration=10,
                    max_duration=20),
                route_ratio=2,  # math.floor(math.log(num_airports)/2),
                drop_off_fraction_reachable=0,
                pick_up_fraction_reachable=0,
                poisson_lambda=0.2),
            cargo_generator=DynamicCargoGenerator(cargo_creation_rate=1 / 100,
                                                  soft_deadline_multiplier=40,
                                                  hard_deadline_multiplier=120,
                                                  num_initial_tasks=40,
                                                  max_cargo_to_create=10),
            airplane_generator=AirplaneGenerator(10), max_cycles=5000
        ),
        renderer=FlatRenderer(show_routes=showroutes)
    )


def _check_display():
    """Fail early, with a usable message, when no window can be opened."""
    try:
        import pyglet.window  # noqa: F401  (loads the platform's GL libraries)
        try:
            from pyglet.display import get_display  # pyglet 2
        except ImportError:
            from pyglet.canvas import get_display  # pyglet 1.5
        get_display()
    except Exception as exc:
        raise click.ClickException(
            "Cannot open a window for the visual demo ({}: {}). "
            "Use --headless to run without a display.".format(type(exc).__name__, exc))


@click.command()
@click.option('--headless', is_flag=True, default=False,
              help="Run without a window and print a JSON result to stdout.")
@click.option('--env-seed', type=int, default=DEFAULT_ENV_SEED, show_default=True,
              help="Seed for the scenario (airports, routes, cargo, disruptions).")
@click.option('--solution-seed', type=int, default=DEFAULT_SOLUTION_SEED, show_default=True,
              help="Seed for the policy.")
@click.option('--policy', type=click.Choice(sorted(POLICIES)), default="shortest-path", show_default=True,
              help="Baseline policy to run.")
@click.option('--max-steps', type=click.IntRange(min=0), default=None,
              help="Stop after this many steps (status 'step_limit'). Default: run until the episode ends "
                   "(at most the scenario's 5000 steps).")
@click.option('--output', type=click.Path(dir_okay=False, allow_dash=True), default=None,
              help="Write the JSON result to this file ('-' for stdout). Headless runs default to stdout.")
@click.option('--require-complete', is_flag=True, default=False,
              help=f"Exit with code {EXIT_INCOMPLETE} unless the episode status is 'completed'.")
@click.option('--verbose', is_flag=True, default=False,
              help="Log simulation events (to stderr when headless).")
@click.option('--frame_pause_time', default=0.01, show_default=True,
              help='Number of seconds to pause between frames (visual mode).')
@click.option('--showroutes/--hideroutes', default=True, show_default=True,
              help="Show routes on the environment rendering (visual mode).")
def demo(headless, env_seed, solution_seed, policy, max_steps, output, require_complete, verbose,
         frame_pause_time, showroutes):
    """Run the Airlift demo scenario with a baseline policy.

    Without --headless the episode is drawn in a window (close it to stop).
    With --headless nothing is drawn and a JSON summary is printed: its "status" is
    completed, truncated (scenario step limit hit), step_limit (--max-steps hit),
    window_closed or interrupted.
    """
    if output is None and headless:
        output = "-"

    # Keep stdout clean for the JSON result: send simulation logging to stderr.
    log_stream = sys.stderr if output == "-" else sys.stdout
    logger.set_level(logger.INFO if verbose or not headless else logger.WARN)

    if not headless:
        _check_display()

    env = create_env(showroutes)
    try:
        with contextlib.redirect_stdout(log_stream):
            result = run_episode(env, POLICIES[policy](),
                                 env_seed=env_seed,
                                 solution_seed=solution_seed,
                                 max_steps=max_steps,
                                 render=not headless,
                                 frame_pause_time=frame_pause_time)
    finally:
        env.close()

    text = json.dumps(result, indent=2, sort_keys=True)
    if output == "-":
        click.echo(text)
    elif output is not None:
        with open(output, "w", encoding="utf-8") as f:
            f.write(text + "\n")

    cargo = result["cargo"]
    click.echo("status={} steps={} delivered={}/{} missed={} pending={} score={:.4f}".format(
        result["status"], result["steps"], cargo["delivered"], cargo["total"], cargo["missed"],
        cargo["pending"], result["metrics"]["score"]), err=True)

    if result["status"] == INTERRUPTED:
        sys.exit(EXIT_INTERRUPTED)
    if require_complete and result["status"] != COMPLETED:
        sys.exit(EXIT_INCOMPLETE)


if __name__ == "__main__":
    demo()
