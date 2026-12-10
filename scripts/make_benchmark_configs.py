"""Regenerate the bundled benchmark configurations (airlift/benchmark/configs/*.json).

All presets share one scenario definition, written once here, so their scenarios cannot
drift apart. Run from the repository root:

    python scripts/make_benchmark_configs.py airlift/benchmark/configs

Changing a scenario or seed changes every result that depends on it: bump the
configuration names or document the change.
"""
import copy, json, sys, pathlib

out = pathlib.Path(sys.argv[1])

ordinary = {
    "max_cycles": 2000,
    "airports": {"count": 12, "pick_up": 2, "drop_off": 2, "processing_time": 3, "working_capacity": 2,
                 "airports_per_unit_area": 1, "map": "plain"},
    "plane_types": [{"id": 0, "max_range": 2.0, "speed": 0.1, "max_weight": 5}],
    "planes": 4,
    "routes": {"route_ratio": 2, "disruption": None},
    "cargo": {"initial": 16, "max_stagger_steps": 100, "max_weight_exclusive": 3,
              "soft_deadline_multiplier": 8, "hard_deadline_multiplier": 16, "dynamic": None},
}

def variant(changes):
    world = copy.deepcopy(ordinary)
    for path, value in changes.items():
        node = world
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        assert keys[-1] in node, path
        node[keys[-1]] = value
    return world

scenarios = [
    ("ordinary", "Reference scenario: 12 airports, 4 planes, 16 cargo items released over the first 100 steps, "
                 "generous deadlines, no route disruptions.", {}),
    ("tight-deadlines", "As ordinary, but soft/hard deadline multipliers 1.5/3 instead of 8/16.",
     {"cargo.soft_deadline_multiplier": 1.5, "cargo.hard_deadline_multiplier": 3}),
    ("congestion", "As ordinary, but processing time 6 instead of 3, one plane processed at a time per airport "
                   "instead of two, and 8 planes instead of 4.",
     {"airports.processing_time": 6, "airports.working_capacity": 1, "planes": 8}),
    ("disruptions", "As ordinary, but routes break down: on average 0.3 new disruptions per step, each lasting "
                    "11 to 30 steps.",
     {"routes.disruption": {"rate": 0.3, "min_duration": 10, "max_duration": 30}}),
    ("dynamic-cargo", "As ordinary, but only 6 cargo items exist at the start; up to 14 more appear during the "
                      "episode (on average one every 50 steps).",
     {"cargo.initial": 6, "cargo.dynamic": {"count": 14, "creation_rate": 0.02}}),
]
scenario_list = [{"name": n, "description": d, "world": variant(c)} for n, d, c in scenarios]
POLICIES = ["random", "shortest-path", "deadline-aware"]

def config(name, description, seed_set, seeds, max_steps=None, scen=scenario_list):
    return {"format": "airlift-benchmark-config", "version": 1, "name": name, "description": description,
            "seed_set": seed_set, "policies": POLICIES, "max_steps": max_steps,
            "seeds": [{"env": e, "policy": p} for e, p in seeds], "scenarios": scen}

configs = {
    "smoke": config("smoke", "Bounded smoke test: every scenario and policy once, capped at 1000 steps "
                    "(a run still going at 1000 steps stops with status step_limit and partial metrics). Checks that the pipeline works; "
                    "says nothing about policy quality.", "smoke", [(11, 21)], max_steps=1000),
    "development": config("development", "Policy-development comparison: five scenarios, ten seed pairs, "
                          "full episodes.", "development", [(1000 + i, 5000 + i) for i in range(1, 11)]),
    "heldout": config("heldout", "Held-out evaluation seeds. Not run during development; requires "
                      "--allow-heldout.", "heldout", [(7000 + i, 9000 + i) for i in range(1, 11)]),
}
for name, cfg in configs.items():
    (out / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
