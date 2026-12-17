"""Build environments and policies from validated benchmark configuration."""
from airlift.envs import (AirliftEnv, AirliftWorldGenerator, AirplaneGenerator, DynamicCargoGenerator,
                          EventIntervalGenerator, NoEventIntervalGen, PerlinMapGenerator, PlainMapGenerator,
                          PlaneType, RandomAirportGenerator, RouteByDistanceGenerator, StaticCargoGenerator)
from airlift.envs.renderer import FlatRenderer
from airlift.solutions.baselines import RandomAgent, ShortestPath
from airlift.solutions.deadline_aware import DeadlineAware

POLICY_FACTORIES = {
    "random": RandomAgent,
    "shortest-path": ShortestPath,
    "deadline-aware": DeadlineAware,
}


def make_policy(name):
    """A new, un-reset policy instance for a configured policy name."""
    return POLICY_FACTORIES[name]()


def make_env(world):
    """A new environment for a validated ``world`` description.

    Every call builds new generator instances, so environments never share random
    streams or episode state.
    """
    airports = world["airports"]
    mapgen = PlainMapGenerator() if airports["map"] == "plain" else PerlinMapGenerator()

    disruption = world["routes"]["disruption"]
    if disruption is None:
        malfunctions, rate = NoEventIntervalGen(), 0.0
    else:
        malfunctions = EventIntervalGenerator(min_duration=disruption["min_duration"],
                                              max_duration=disruption["max_duration"])
        rate = disruption["rate"]

    cargo = world["cargo"]
    if cargo["dynamic"] is None:
        cargo_generator = StaticCargoGenerator(num_of_tasks=cargo["initial"],
                                               soft_deadline_multiplier=cargo["soft_deadline_multiplier"],
                                               hard_deadline_multiplier=cargo["hard_deadline_multiplier"],
                                               max_stagger_steps=cargo["max_stagger_steps"],
                                               max_weight=cargo["max_weight_exclusive"])
    else:
        cargo_generator = DynamicCargoGenerator(cargo_creation_rate=cargo["dynamic"]["creation_rate"],
                                                max_cargo_to_create=cargo["dynamic"]["count"],
                                                num_initial_tasks=cargo["initial"],
                                                soft_deadline_multiplier=cargo["soft_deadline_multiplier"],
                                                hard_deadline_multiplier=cargo["hard_deadline_multiplier"],
                                                max_stagger_steps=cargo["max_stagger_steps"],
                                                max_weight=cargo["max_weight_exclusive"])

    return AirliftEnv(
        AirliftWorldGenerator(
            plane_types=[PlaneType(id=p["id"], max_range=p["max_range"], speed=p["speed"],
                                   max_weight=p["max_weight"]) for p in world["plane_types"]],
            airport_generator=RandomAirportGenerator(max_airports=airports["count"],
                                                     airports_per_unit_area=airports["airports_per_unit_area"],
                                                     num_pick_up_airports=airports["pick_up"],
                                                     num_drop_off_airports=airports["drop_off"],
                                                     processing_time=airports["processing_time"],
                                                     working_capacity=airports["working_capacity"],
                                                     mapgen=mapgen),
            route_generator=RouteByDistanceGenerator(malfunction_generator=malfunctions,
                                                     route_ratio=world["routes"]["route_ratio"],
                                                     poisson_lambda=rate),
            cargo_generator=cargo_generator,
            airplane_generator=AirplaneGenerator(world["planes"]),
            max_cycles=world["max_cycles"]),
        renderer=FlatRenderer(show_routes=False))
