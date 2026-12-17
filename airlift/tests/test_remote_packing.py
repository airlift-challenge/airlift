"""The remote service must serialize observations without mutating the environment."""
import networkx as nx
import pytest

from airlift.envs.events.event_interval_generator import EventIntervalGenerator
from airlift.solutions.baselines import RandomAgent
from airlift.tests.util import generate_environment

try:
    from airlift.evaluators import service
except ImportError:  # raised with an install hint when the 'remote' extra is missing
    pytest.skip("install the 'remote' extra", allow_module_level=True)


def _route_availability(route_map):
    return {(e["source"], e["target"]): e["route_available"] for e in route_map["links"]}


def test_pack_observations_leaves_environment_state_intact():
    env = generate_environment(num_of_agents=2, num_of_airports=8, poisson_lambda=0.5,
                               malfunction_generator=EventIntervalGenerator(min_duration=5, max_duration=10))
    obs = env.reset(seed=7)
    packed = service.pack_observations(obs)

    state = env.state()
    for graph in state["route_map"].values():
        assert isinstance(graph, nx.DiGraph)
    first, second = env.possible_agents
    assert env.observe(second)["globalstate"] is state
    assert packed[second]["globalstate"] is None
    for route_map in packed[first]["globalstate"]["route_map"].values():
        assert isinstance(route_map, dict)


def test_packed_route_availability_tracks_malfunctions():
    env = generate_environment(num_of_agents=2, num_of_airports=8, poisson_lambda=0.5,
                               malfunction_generator=EventIntervalGenerator(min_duration=5, max_duration=10))
    obs = env.reset(seed=7)
    solution = RandomAgent()
    solution.reset(obs, seed=8)
    first = env.possible_agents[0]

    saw_malfunction = False
    for _ in range(60):
        obs, _, dones, _ = env.step(solution.policies(env.observe(), env.dones))
        packed = service.pack_observations(obs)
        for plane_type, graph in env.state()["route_map"].items():
            expected = {(u, v): d["route_available"] for u, v, d in graph.edges(data=True)}
            sent = _route_availability(packed[first]["globalstate"]["route_map"][plane_type])
            assert sent == expected
            saw_malfunction |= not all(expected.values())
        if all(dones.values()):
            break
    assert saw_malfunction, "scenario should include at least one route malfunction"
