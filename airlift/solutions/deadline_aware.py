"""A deadline-aware reference policy for Airlift.

``DeadlineAware`` is a transparent heuristic, meant as a reference point for
experiments rather than a strong planner.  It uses only the observations it is
given (no access to the environment object) and makes the same decisions for the
same observations: every choice has an explicit, deterministic tie-break.

How it decides
--------------
Time.  Observations do not contain the current step, so the policy counts its own
``policies()`` calls since ``reset()``.  This assumes it is called exactly once per
environment step, which is what ``airlift.runner.run_episode``, ``doepisode`` and the
evaluators do.

Travel-time model.  For each plane type it runs a time-dependent shortest-path search
(Dijkstra) over the plane type's route graph, in which:

* every flight takes the route's ``time`` plus one step to take off;
* a route that is currently unavailable can be used once its malfunction counter
  (``mal``) has run down, assuming no new disruption occurs: the plane waits;
* every landing is followed by a processing stop (``processing_time`` plus two steps
  to enter and leave processing).  Planes must process to refuel before they take
  off again, and to load or unload.

Queueing at busy airports and future disruptions are not modelled.

Assignment.  Each piece of unclaimed active cargo gets an estimated delivery time
for every idle plane that can carry it (spare weight capacity, a route from the
plane to the cargo and from the cargo to its destination for that plane type).
Cargo is considered in order of least slack against its hard deadline (then soft
deadline, then id); it goes to the plane with the earliest estimated delivery
(then lowest flight cost, then agent id).  Cargo that cannot be delivered before its
hard deadline by any idle plane is left unclaimed: it will be missed whatever this
policy does, and claiming it would take a plane away from cargo that can be saved.
After a plane is assigned, it also claims other cargo waiting at the same airport
for the same destination, while its capacity allows and their deadlines are still
reachable.  A claim is exclusive: no other plane is sent for that cargo.

Execution.  A plane unloads cargo that has reached its destination, loads the cargo
it claimed at its current airport, and otherwise flies one hop at a time towards the
most urgent cargo on board (or, if it carries none, towards its claimed pick-up).
If the best next route is unavailable the plane waits instead of taking a detour
that the travel-time model considers slower.  Claims are released when the cargo is
delivered, missed, picked up by someone else, or when the estimated delivery no
longer meets the hard deadline (before pick-up only).

Known limitations
-----------------
* No transfers between planes: cargo is only claimed by a plane type that can carry
  it the whole way.  In maps where no single plane type connects a pick-up to its
  destination (for example ``LimitedDropoffEntryRouteGenerator``) that cargo is never
  served.  ShortestPath handles such multi-leg deliveries.
* Planes busy with a delivery do not pick up extra cargo on the way.
* Only idle planes are considered for a new claim; a plane that becomes free a few
  steps later is not compared against them.
* Airport queue priorities are left unchanged (``priority`` is ``None``).
"""
import heapq

from airlift.envs.agents import PlaneState
from airlift.envs.airlift_env import ActionHelper, ObservationHelper
from airlift.envs.airport import NOAIRPORT_ID
from airlift.solutions.solutions import Solution

# Extra steps around a processing stop: one to enter processing from WAITING or
# READY_FOR_TAKEOFF, one to leave it.
_PROCESSING_OVERHEAD = 2
# A flight of ``time`` steps lands ``time + 1`` steps after the take-off step.
_TAKEOFF_STEPS = 1

_INFINITY = float("inf")


class DeadlineAware(Solution):
    """Least-slack-first assignment with a time-dependent travel-time model.

    See the module docstring for the decision rules, assumptions and limitations.
    """

    def __init__(self):
        super().__init__()
        self._now = 0
        self._claims = {}   # cargo id -> agent id
        self._plans = {}    # agent id -> list of claimed cargo ids (claim order)
        self._search_cache = {}

    def reset(self, obs, observation_spaces=None, action_spaces=None, seed=None):
        super().reset(obs, observation_spaces, action_spaces, seed)
        self._now = 0
        self._claims = {}
        self._plans = {agent: [] for agent in obs}
        self._search_cache = {}

    # ------------------------------------------------------------------ public API

    @property
    def claims(self):
        """A copy of the current exclusive assignments: ``{cargo_id: agent_id}``."""
        return dict(self._claims)

    def policies(self, obs, dones, infos=None):
        state = self.get_state(obs)
        active = {c.id: c for c in state["active_cargo"]}
        self._now = max(self._now, self._latest_release_time(active.values()))
        self._search_cache = {}
        processing_time = self._processing_time(state)

        for agent in obs:
            self._plans.setdefault(agent, [])

        self._release_stale_claims(obs, dones, active)

        deciding = [a for a in sorted(obs) if self._needs_decision(obs[a], dones.get(a, False))]
        self._release_infeasible_claims(deciding, obs, state, active, processing_time)
        self._assign_cargo(deciding, obs, state, active, processing_time)

        actions = {agent: None for agent in obs}
        for agent in deciding:
            actions[agent] = self._order(agent, obs[agent], state, active, processing_time)

        self._now += 1
        return actions

    # ------------------------------------------------------------------ bookkeeping

    @staticmethod
    def _latest_release_time(cargo):
        # Dynamic cargo is created with earliest_pickup_time equal to the creation step,
        # so available cargo gives a lower bound on the current time.
        return max((c.earliest_pickup_time for c in cargo if c.is_available), default=0)

    @staticmethod
    def _processing_time(state):
        info = state.get("scenario_info") or []
        return int(info[0].processing_time) if info else 0

    @staticmethod
    def _needs_decision(agent_obs, done):
        if done or agent_obs["state"] in (PlaneState.MOVING, PlaneState.PROCESSING):
            return False
        if ObservationHelper.needs_orders(agent_obs):
            return True
        # A take-off order for a route that has since become unavailable would leave the
        # plane waiting on that route; re-plan it.
        pending = agent_obs["next_action"]
        return (agent_obs["state"] == PlaneState.READY_FOR_TAKEOFF
                and not pending["cargo_to_load"] and not pending["cargo_to_unload"]
                and pending["destination"] != NOAIRPORT_ID
                and pending["destination"] not in agent_obs["available_routes"])

    def _unclaim(self, cargo_id):
        agent = self._claims.pop(cargo_id, None)
        if agent is not None and cargo_id in self._plans.get(agent, []):
            self._plans[agent].remove(cargo_id)

    def _claim(self, cargo_id, agent):
        self._claims[cargo_id] = agent
        self._plans[agent].append(cargo_id)

    def _release_stale_claims(self, obs, dones, active):
        for cargo_id, agent in sorted(self._claims.items()):
            cargo = active.get(cargo_id)
            agent_obs = obs.get(agent)
            if cargo is None or agent_obs is None or dones.get(agent, False):
                self._unclaim(cargo_id)  # delivered, missed, or the plane is finished
            elif cargo.location == NOAIRPORT_ID and cargo_id not in agent_obs["cargo_onboard"]:
                self._unclaim(cargo_id)  # carried by another plane

    def _release_infeasible_claims(self, deciding, obs, state, active, processing_time):
        for agent in deciding:
            agent_obs = obs[agent]
            for cargo_id in list(self._plans[agent]):
                if cargo_id in agent_obs["cargo_onboard"]:
                    continue
                estimate = self._delivery_estimate(agent_obs, active[cargo_id], state, processing_time)
                if estimate is None or estimate[0] > active[cargo_id].hard_deadline:
                    self._unclaim(cargo_id)

    # ------------------------------------------------------------------ assignment

    def _assign_cargo(self, deciding, obs, state, active, processing_time):
        free_agents = [a for a in deciding if not self._plans[a] and not self._deliverable_onboard(obs[a], active)]
        if not free_agents:
            return

        candidates = [c for c in active.values() if c.id not in self._claims and c.location != NOAIRPORT_ID]
        ranked = []
        for cargo in candidates:
            urgency = self._cargo_urgency(cargo, state, processing_time)
            if urgency is not None:
                ranked.append((urgency, cargo.id))
        ranked.sort()

        for _, cargo_id in ranked:
            if not free_agents:
                break
            if cargo_id in self._claims:
                continue  # claimed as part of a batch earlier in this loop
            cargo = active[cargo_id]
            best = None
            for agent in free_agents:
                agent_obs = obs[agent]
                if cargo.weight > agent_obs["max_weight"] - agent_obs["current_weight"]:
                    continue
                estimate = self._delivery_estimate(agent_obs, cargo, state, processing_time)
                if estimate is None or estimate[0] > cargo.hard_deadline:
                    continue
                key = (estimate[0], estimate[1], agent)
                if best is None or key < best:
                    best = key
            if best is None:
                continue
            delivery_time, _, agent = best
            self._claim(cargo_id, agent)
            free_agents.remove(agent)
            self._add_batch(agent, obs[agent], cargo, delivery_time, active)

    def _add_batch(self, agent, agent_obs, first, delivery_time, active):
        spare = agent_obs["max_weight"] - agent_obs["current_weight"] - first.weight
        companions = sorted(
            (c for c in active.values()
             if c.id not in self._claims and c.location == first.location
             and c.destination == first.destination and c.hard_deadline >= delivery_time),
            key=lambda c: (c.hard_deadline, c.soft_deadline, c.id))
        for cargo in companions:
            if cargo.weight <= spare:
                self._claim(cargo.id, agent)
                spare -= cargo.weight

    def _cargo_urgency(self, cargo, state, processing_time):
        """Slack against the hard and soft deadlines if the cargo left its airport now.

        ``None`` when no single plane type can carry the cargo to its destination.
        """
        best = None
        ready = max(self._now, cargo.earliest_pickup_time) + processing_time + _PROCESSING_OVERHEAD
        for plane_type in sorted(state["route_map"]):
            arrival = self._arrival(state, plane_type, cargo.location, ready, cargo.destination)
            if arrival is not None and (best is None or arrival[0] < best):
                best = arrival[0]
        if best is None:
            return None
        delivered = best + processing_time + _PROCESSING_OVERHEAD
        return cargo.hard_deadline - delivered, cargo.soft_deadline - delivered

    def _delivery_estimate(self, agent_obs, cargo, state, processing_time):
        """(estimated delivery step, flight cost) for this plane serving this cargo, or None."""
        if cargo.location == NOAIRPORT_ID:
            return None
        plane_type = agent_obs["plane_type"]
        here = agent_obs["current_airport"]
        overhead = processing_time + _PROCESSING_OVERHEAD
        departs = self._now if agent_obs["state"] == PlaneState.READY_FOR_TAKEOFF else self._now + overhead

        if cargo.location == here:
            at_pickup, pickup_cost = self._now, 0.0
        else:
            reach = self._arrival(state, plane_type, here, departs, cargo.location)
            if reach is None:
                return None
            at_pickup, pickup_cost = reach[0], reach[1]
        loaded = max(at_pickup, cargo.earliest_pickup_time) + overhead
        leg = self._arrival(state, plane_type, cargo.location, loaded, cargo.destination)
        if leg is None:
            return None
        return leg[0] + overhead, pickup_cost + leg[1]

    # ------------------------------------------------------------------ execution

    @staticmethod
    def _deliverable_onboard(agent_obs, active):
        return [active[c] for c in agent_obs["cargo_onboard"] if c in active]

    def _order(self, agent, agent_obs, state, active, processing_time):
        here = agent_obs["current_airport"]
        onboard = self._deliverable_onboard(agent_obs, active)

        to_unload = sorted(c.id for c in onboard if c.destination == here)
        unloaded_weight = sum(c.weight for c in onboard if c.destination == here)
        spare = agent_obs["max_weight"] - agent_obs["current_weight"] + unloaded_weight
        at_airport = set(agent_obs["cargo_at_current_airport"])
        to_load = []
        for cargo_id in self._plans[agent]:
            cargo = active[cargo_id]
            if cargo_id in at_airport and cargo.weight <= spare:
                to_load.append(cargo_id)
                spare -= cargo.weight
        if to_unload or to_load:
            return ActionHelper.process_action(cargo_to_load=sorted(to_load), cargo_to_unload=to_unload)

        remaining = [c for c in onboard if c.destination != here]
        if remaining:
            target = min(remaining, key=lambda c: (c.hard_deadline, c.soft_deadline, c.id)).destination
        else:
            pickups = [active[c] for c in self._plans[agent] if c not in agent_obs["cargo_onboard"]]
            elsewhere = [c for c in pickups if c.location not in (here, NOAIRPORT_ID)]
            if not elsewhere:
                return ActionHelper.noop_action()  # nothing to do, or waiting for cargo to be released
            target = min(elsewhere, key=lambda c: (c.hard_deadline, c.soft_deadline, c.id)).location

        departs = self._now if agent_obs["state"] == PlaneState.READY_FOR_TAKEOFF \
            else self._now + processing_time + _PROCESSING_OVERHEAD
        route = self._arrival(state, agent_obs["plane_type"], here, departs, target)
        if route is None:
            # Unreachable for this plane type: give up the pick-ups so another plane can try.
            if not remaining:
                for cargo_id in list(self._plans[agent]):
                    self._unclaim(cargo_id)
            return ActionHelper.noop_action()
        next_hop = route[2]
        if next_hop not in agent_obs["available_routes"]:
            return ActionHelper.noop_action()  # waiting for the route to reopen is fastest
        return ActionHelper.takeoff_action(next_hop)

    # ------------------------------------------------------------------ travel model

    def _arrival(self, state, plane_type, source, departs, target):
        """(arrival step, flight cost, first hop) from ``source`` to ``target``, or None.

        The first hop is ``None`` when ``source == target``.
        """
        if source == target:
            return departs, 0.0, None
        key = (plane_type, source, departs)
        table = self._search_cache.get(key)
        if table is None:
            table = self._search(state["route_map"][plane_type], source, departs,
                                 self._processing_time(state) + _PROCESSING_OVERHEAD)
            self._search_cache[key] = table
        return table.get(target)

    def _search(self, graph, source, departs, stop_time):
        """Time-dependent Dijkstra with waiting for disrupted routes.

        Returns {airport: (landing step, flight cost, first hop)}.  Waiting never makes a
        later departure arrive earlier, so the label-setting search is exact for this model.
        """
        if source not in graph:
            return {}
        results = {}
        heap = [(departs, 0.0, source, None)]
        settled = set()
        while heap:
            ready, cost, node, first_hop = heapq.heappop(heap)
            if node in settled:
                continue
            settled.add(node)
            if node != source:
                results[node] = (ready - stop_time, cost, first_hop)
            for neighbour in sorted(graph.successors(node)):
                if neighbour in settled:
                    continue
                edge = graph[node][neighbour]
                opens = self._now if edge.get("route_available", True) else self._now + int(edge.get("mal") or 0)
                landing = max(ready, opens) + _TAKEOFF_STEPS + int(edge["time"])
                hop = neighbour if node == source else first_hop
                heapq.heappush(heap, (landing + stop_time, cost + float(edge["cost"]), neighbour, hop))
        return results
