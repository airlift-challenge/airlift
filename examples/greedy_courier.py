"""A minimal custom Airlift policy, run headless with a JSON result.

Each plane serves one cargo item at a time: it claims the unclaimed cargo it can
reach most cheaply, flies there, loads it, flies it to its destination over
currently available routes, and unloads it.  This is a teaching example, not a
strong baseline.

Run it from the repository root (after installing the package):

    python examples/greedy_courier.py --env-seed 1 --solution-seed 2

Compare with the built-in baselines by passing ``--policy shortest-path`` or
``--policy random``.
"""
import argparse
import json

import networkx as nx

from airlift.envs import (AirliftEnv, AirliftWorldGenerator, AirplaneGenerator, DynamicCargoGenerator,
                          EventIntervalGenerator, PlaneState, PlaneType, RandomAirportGenerator,
                          RouteByDistanceGenerator, NOAIRPORT_ID)
from airlift.envs.airlift_env import ActionHelper, ObservationHelper
from airlift.runner import run_episode
from airlift.solutions import Solution
from airlift.solutions.baselines import RandomAgent, ShortestPath


class GreedyCourier(Solution):
    def reset(self, obs, observation_spaces=None, action_spaces=None, seed=None):
        super().reset(obs, observation_spaces, action_spaces, seed)
        self.assignment = {}  # agent -> cargo id it is responsible for

    def policies(self, obs, dones, infos=None):
        state = self.get_state(obs)
        active = {c.id: c for c in state["active_cargo"]}
        # Forget cargo that has been delivered or has missed its hard deadline.
        self.assignment = {a: c for a, c in self.assignment.items() if c in active}

        actions = {}
        for agent, agent_obs in obs.items():
            idle = agent_obs["state"] != PlaneState.MOVING and ObservationHelper.needs_orders(agent_obs)
            # None keeps the plane's current orders.
            actions[agent] = self._order(agent, agent_obs, state, active) if idle and not dones[agent] else None
        return actions

    def _order(self, agent, agent_obs, state, active):
        here = agent_obs["current_airport"]
        graph = state["route_map"][agent_obs["plane_type"]]
        cargo_id = self.assignment.get(agent)

        if cargo_id is None:
            cargo_id = self._claim(agent, agent_obs, graph, active)
            if cargo_id is None:
                return ActionHelper.noop_action()
        cargo = active[cargo_id]

        if cargo_id in agent_obs["cargo_onboard"]:
            if cargo.destination == here:
                return ActionHelper.unload_action(cargo_id)
            return self._fly_towards(graph, here, cargo.destination)
        if cargo_id in agent_obs["cargo_at_current_airport"]:
            return ActionHelper.load_action(cargo_id)
        if cargo.location in (here, NOAIRPORT_ID):
            return ActionHelper.noop_action()  # not available for pick-up yet, or on another plane
        return self._fly_towards(graph, here, cargo.location)

    def _claim(self, agent, agent_obs, graph, active):
        claimed = set(self.assignment.values())
        capacity = agent_obs["max_weight"] - agent_obs["current_weight"]
        here = agent_obs["current_airport"]
        best = None
        for cargo in active.values():
            if cargo.id in claimed or cargo.location == NOAIRPORT_ID or cargo.weight > capacity:
                continue
            try:
                cost = (nx.shortest_path_length(graph, here, cargo.location, weight="cost")
                        + nx.shortest_path_length(graph, cargo.location, cargo.destination, weight="cost"))
            except nx.NetworkXNoPath:
                continue  # this plane type cannot serve the cargo
            key = (cost, cargo.hard_deadline, cargo.id)
            if best is None or key < best[0]:
                best = (key, cargo.id)
        if best is None:
            return None
        self.assignment[agent] = best[1]
        return best[1]

    @staticmethod
    def _fly_towards(graph, here, target):
        open_routes = nx.subgraph_view(graph, filter_edge=lambda u, v: graph[u][v]["route_available"])
        try:
            path = nx.shortest_path(open_routes, here, target, weight="cost")
        except nx.NetworkXNoPath:
            return ActionHelper.noop_action()  # every route is disrupted for now; wait
        return ActionHelper.takeoff_action(path[1])


def make_env():
    """A small single-plane-type scenario with route disruptions and dynamic cargo."""
    return AirliftEnv(AirliftWorldGenerator(
        plane_types=[PlaneType(id=0, max_range=2.0, speed=0.1, max_weight=5)],
        airport_generator=RandomAirportGenerator(max_airports=12, processing_time=4, working_capacity=1,
                                                 num_drop_off_airports=2, num_pick_up_airports=2),
        route_generator=RouteByDistanceGenerator(
            malfunction_generator=EventIntervalGenerator(min_duration=5, max_duration=15),
            route_ratio=2, poisson_lambda=0.2),
        cargo_generator=DynamicCargoGenerator(cargo_creation_rate=1 / 50, max_cargo_to_create=6,
                                              num_initial_tasks=8, soft_deadline_multiplier=25,
                                              hard_deadline_multiplier=60),
        airplane_generator=AirplaneGenerator(3),
        max_cycles=2000))


POLICIES = {"greedy-courier": GreedyCourier, "shortest-path": ShortestPath, "random": RandomAgent}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--policy", choices=sorted(POLICIES), default="greedy-courier")
    parser.add_argument("--env-seed", type=int, default=1)
    parser.add_argument("--solution-seed", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=None)
    args = parser.parse_args(argv)

    env = make_env()
    try:
        result = run_episode(env, POLICIES[args.policy](), env_seed=args.env_seed,
                             solution_seed=args.solution_seed, max_steps=args.max_steps)
    finally:
        env.close()
    print(json.dumps(result, indent=2, sort_keys=True))
    return result


if __name__ == "__main__":
    main()
