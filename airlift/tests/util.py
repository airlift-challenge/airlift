from airlift.envs import AirliftEnv, AirliftWorldGenerator, PlaneType, FlatRenderer
from airlift.envs import StaticCargoGenerator
from airlift.envs import NoEventIntervalGen
from airlift.envs import AirplaneGenerator
from airlift.envs import RandomAirportGenerator
from airlift.envs import RouteByDistanceGenerator


def generate_environment(num_of_airports: int = 5,
                         num_of_agents: int = 1,
                         processing_time: int = 10,
                         working_capacity: int = 1,
                         make_drop_off_area=False,
                         make_pick_up_area=False,
                         malfunction_generator=None,
                         poisson_lambda=0,
                         cargo_generator=None,
                         plane_types=None,
                         max_cycles=10 ** 4):
    # Build defaults per call so that environments never share generator state.
    if malfunction_generator is None:
        malfunction_generator = NoEventIntervalGen()
    if cargo_generator is None:
        cargo_generator = StaticCargoGenerator(1)
    if plane_types is None:
        plane_types = [PlaneType(id=0, model='A0', max_range=2.0, speed=0.1, max_weight=5)]
    return AirliftEnv(
        world_generator=AirliftWorldGenerator(
            plane_types=plane_types,
            airport_generator=RandomAirportGenerator(max_airports=num_of_airports,
                                                     processing_time=processing_time,
                                                     working_capacity=working_capacity,
                                                     make_drop_off_area=make_drop_off_area,
                                                     make_pick_up_area=make_pick_up_area,
                                                     num_drop_off_airports=1,
                                                     num_pick_up_airports=1),
            route_generator=RouteByDistanceGenerator(malfunction_generator=malfunction_generator, poisson_lambda=poisson_lambda),
            cargo_generator=cargo_generator,
            airplane_generator=AirplaneGenerator(num_of_agents),
            max_cycles=max_cycles
        ),
        renderer=FlatRenderer(show_routes=False)
    )


class FixedAirplaneGenerator(AirplaneGenerator):
    """Places one plane per ``(airport_id, plane_type_id)`` pair, in that order."""

    def __init__(self, starts):
        super().__init__(len(starts))
        self.starts = list(starts)

    def generate(self, routemap):
        from airlift.envs.agents import EnvAgent
        planes = []
        for airport_id, type_id in self.starts:
            plane_type = routemap.plane_types_by_id[type_id]
            planes.append(EnvAgent(start_airport=routemap.airports_by_id[airport_id], routemap=routemap,
                                   plane_type=plane_type, max_loaded_weight=plane_type.max_weight))
        return planes


def handmade_environment(num_airports, routes, cargo, planes, processing_time=1, working_capacity=1,
                         plane_types=None, max_cycles=1000):
    """A fully specified small world, for tests that need exact control.

    :parameter routes: ``(airport_a, airport_b, flight_time)`` or ``(a, b, time, plane_type_id)``;
        bidirectional, cost equal to time, no random disruptions.
    :parameter cargo: ``CargoInfo`` tuples or argument tuples for ``CargoInfo``.
    :parameter planes: ``(start_airport_id, plane_type_id)`` per plane.
    """
    from airlift.envs import CargoInfo, HardcodedCargoGenerator, HardcodedRouteGenerator, RouteInfo
    from airlift.envs.airport import Airport
    from airlift.envs.generators.airport_generators import HardcodedAirportGenerator
    from airlift.envs.generators.map_generators import PlainMapGenerator
    from airlift.envs.world_map import EmptyArea, FlatCoordinate

    def new_airports():
        return [Airport(FlatCoordinate((0.1 * i, 0.05 * (i % 3))), i, processing_time=processing_time,
                        working_capacity=working_capacity) for i in range(1, num_airports + 1)]

    class FreshAirports(HardcodedAirportGenerator):
        # HardcodedAirportGenerator hands out the same Airport objects on every reset, so
        # cargo and queues would carry over between episodes. Build new ones each time.
        def generate(self):
            self.airports = new_airports()
            return super().generate()

    airport_generator = FreshAirports(new_airports(), drop_off_area=EmptyArea(), pick_up_area=EmptyArea(),
                                      mapgen=PlainMapGenerator())
    airport_generator.processing_time = processing_time  # reported to policies in scenario_info
    route_info = [RouteInfo(r[0], r[1], plane_id=r[3] if len(r) > 3 else 0, time=r[2], cost=r[2])
                  for r in routes]
    cargo_info = [c if isinstance(c, CargoInfo) else CargoInfo(*c) for c in cargo]
    return AirliftEnv(
        world_generator=AirliftWorldGenerator(
            plane_types=plane_types or [PlaneType(id=0, max_weight=1)],
            airport_generator=airport_generator,
            route_generator=HardcodedRouteGenerator(route_info),
            cargo_generator=HardcodedCargoGenerator(cargo_info),
            airplane_generator=FixedAirplaneGenerator(planes),
            max_cycles=max_cycles),
        renderer=FlatRenderer(show_routes=False))
