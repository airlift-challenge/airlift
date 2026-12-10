"""Benchmark configuration: a strict, versioned JSON format.

A configuration fully describes an experiment: which policies run, on which
scenarios, with which environment/policy seed pairs, and an optional step budget.
It is plain JSON on purpose (no pickle, no importable code), so a configuration can be
shared, reviewed and stored inside the results it produced.

Validation is strict: unknown fields, missing fields, wrong types, out-of-range values
and unsupported versions are rejected with a message that names the offending field.
``docs/BENCHMARKS.md`` documents every field.
"""
import copy
import hashlib
import json
import math
from importlib import resources

CONFIG_FORMAT = "airlift-benchmark-config"
CONFIG_VERSION = 1

SEED_SETS = ("smoke", "development", "heldout")
POLICY_NAMES = ("random", "shortest-path", "deadline-aware")
MAP_KINDS = ("plain", "perlin")

_BUNDLED_PACKAGE = "airlift.benchmark.configs"


class ConfigError(ValueError):
    """The configuration is invalid; the message names the field."""


# ---------------------------------------------------------------- field checkers

def _fail(path, message):
    raise ConfigError(f"{path}: {message}")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _int(path, value, minimum=None, maximum=None):
    if not _is_int(value):
        _fail(path, f"expected an integer, got {json.dumps(value)}")
    if minimum is not None and value < minimum:
        _fail(path, f"must be at least {minimum}, got {value}")
    if maximum is not None and value > maximum:
        _fail(path, f"must be at most {maximum}, got {value}")
    return value


def _number(path, value, minimum=None, exclusive_minimum=None):
    if not _is_number(value):
        _fail(path, f"expected a finite number, got {json.dumps(value)}")
    if minimum is not None and value < minimum:
        _fail(path, f"must be at least {minimum}, got {value}")
    if exclusive_minimum is not None and value <= exclusive_minimum:
        _fail(path, f"must be greater than {exclusive_minimum}, got {value}")
    return value


def _string(path, value, choices=None, non_empty=True):
    if not isinstance(value, str) or (non_empty and not value.strip()):
        _fail(path, f"expected a non-empty string, got {json.dumps(value)}")
    if choices is not None and value not in choices:
        _fail(path, f"must be one of {', '.join(choices)}; got {json.dumps(value)}")
    return value


def _object(path, value, required, optional=()):
    if not isinstance(value, dict):
        _fail(path, f"expected an object, got {type(value).__name__}")
    unknown = sorted(set(value) - set(required) - set(optional))
    if unknown:
        _fail(path, f"unknown field(s): {', '.join(unknown)}")
    missing = [k for k in required if k not in value]
    if missing:
        _fail(path, f"missing field(s): {', '.join(missing)}")
    return value


def _list(path, value, min_length=1):
    if not isinstance(value, list):
        _fail(path, f"expected a list, got {type(value).__name__}")
    if len(value) < min_length:
        _fail(path, f"must contain at least {min_length} item(s)")
    return value


def _unique(path, values):
    seen = set()
    for value in values:
        if value in seen:
            _fail(path, f"duplicate value {json.dumps(value)}")
        seen.add(value)


# ---------------------------------------------------------------- scenario schema

def _validate_world(path, world):
    _object(path, world, ("max_cycles", "airports", "plane_types", "planes", "routes", "cargo"))
    _int(f"{path}.max_cycles", world["max_cycles"], minimum=1, maximum=100_000)

    airports = _object(f"{path}.airports", world["airports"],
                       ("count", "pick_up", "drop_off", "processing_time", "working_capacity",
                        "airports_per_unit_area", "map"))
    count = _int(f"{path}.airports.count", airports["count"], minimum=3, maximum=500)
    pick_up = _int(f"{path}.airports.pick_up", airports["pick_up"], minimum=1)
    drop_off = _int(f"{path}.airports.drop_off", airports["drop_off"], minimum=1)
    if pick_up + drop_off >= count:
        _fail(f"{path}.airports", "pick_up + drop_off must be less than count")
    _int(f"{path}.airports.processing_time", airports["processing_time"], minimum=0, maximum=999)
    _int(f"{path}.airports.working_capacity", airports["working_capacity"], minimum=1)
    _number(f"{path}.airports.airports_per_unit_area", airports["airports_per_unit_area"], exclusive_minimum=0)
    _string(f"{path}.airports.map", airports["map"], choices=MAP_KINDS)

    plane_types = _list(f"{path}.plane_types", world["plane_types"])
    for i, plane in enumerate(plane_types):
        p = f"{path}.plane_types[{i}]"
        _object(p, plane, ("id", "max_range", "speed", "max_weight"))
        _int(f"{p}.id", plane["id"], minimum=0)
        _number(f"{p}.max_range", plane["max_range"], exclusive_minimum=0)
        _number(f"{p}.speed", plane["speed"], exclusive_minimum=0)
        _int(f"{p}.max_weight", plane["max_weight"], minimum=1, maximum=9999)
    ids = [plane["id"] for plane in plane_types]
    _unique(f"{path}.plane_types[].id", ids)
    if sorted(ids) != list(range(len(ids))):
        _fail(f"{path}.plane_types[].id", "ids must be 0, 1, ..., n-1")

    _int(f"{path}.planes", world["planes"], minimum=1, maximum=1000)

    routes = _object(f"{path}.routes", world["routes"], ("route_ratio", "disruption"))
    if routes["route_ratio"] is not None:
        _number(f"{path}.routes.route_ratio", routes["route_ratio"], exclusive_minimum=0)
    if routes["disruption"] is not None:
        d = f"{path}.routes.disruption"
        _object(d, routes["disruption"], ("rate", "min_duration", "max_duration"))
        _number(f"{d}.rate", routes["disruption"]["rate"], exclusive_minimum=0)
        low = _int(f"{d}.min_duration", routes["disruption"]["min_duration"], minimum=0)
        high = _int(f"{d}.max_duration", routes["disruption"]["max_duration"], minimum=1)
        if high <= low:
            _fail(d, "max_duration must be greater than min_duration")

    cargo = _object(f"{path}.cargo", world["cargo"],
                    ("initial", "max_stagger_steps", "max_weight_exclusive", "soft_deadline_multiplier",
                     "hard_deadline_multiplier", "dynamic"))
    _int(f"{path}.cargo.initial", cargo["initial"], minimum=1, maximum=10_000)
    _int(f"{path}.cargo.max_stagger_steps", cargo["max_stagger_steps"], minimum=0)
    weight = _int(f"{path}.cargo.max_weight_exclusive", cargo["max_weight_exclusive"], minimum=1)
    heaviest = max(weight - 1, 1)
    lightest_plane = min(plane["max_weight"] for plane in plane_types)
    if heaviest > lightest_plane:
        _fail(f"{path}.cargo.max_weight_exclusive",
              f"cargo can weigh {heaviest}, more than the smallest plane capacity ({lightest_plane})")
    soft = _number(f"{path}.cargo.soft_deadline_multiplier", cargo["soft_deadline_multiplier"],
                   exclusive_minimum=0)
    hard = _number(f"{path}.cargo.hard_deadline_multiplier", cargo["hard_deadline_multiplier"],
                   exclusive_minimum=0)
    if hard < soft:
        _fail(f"{path}.cargo", "hard_deadline_multiplier must be at least soft_deadline_multiplier")
    if cargo["dynamic"] is not None:
        d = f"{path}.cargo.dynamic"
        _object(d, cargo["dynamic"], ("count", "creation_rate"))
        _int(f"{d}.count", cargo["dynamic"]["count"], minimum=1, maximum=10_000)
        _number(f"{d}.creation_rate", cargo["dynamic"]["creation_rate"], exclusive_minimum=0)
        if cargo["dynamic"]["creation_rate"] > 1:
            _fail(f"{d}.creation_rate", "must be at most 1 (expected new cargo per step)")


def _validate_scenario(path, scenario):
    _object(path, scenario, ("name", "description", "world"))
    name = _string(f"{path}.name", scenario["name"])
    if not all(ch.isalnum() or ch in "-_" for ch in name):
        _fail(f"{path}.name", "use only letters, digits, '-' and '_'")
    _string(f"{path}.description", scenario["description"])
    _validate_world(f"{path}.world", scenario["world"])


# ---------------------------------------------------------------- top level

def validate_config(config):
    """Validate a parsed configuration and return a deep copy of it.

    :raises ConfigError: with the path of the first invalid field.
    """
    # Identify the format and version first, so a file written for another version
    # is reported as such rather than as a list of unexpected fields.
    if isinstance(config, dict) and "format" in config and config["format"] != CONFIG_FORMAT:
        _fail("config.format", f"expected {json.dumps(CONFIG_FORMAT)}, got {json.dumps(config['format'])}")
    if isinstance(config, dict) and "version" in config and (
            not _is_int(config["version"]) or config["version"] != CONFIG_VERSION):
        _fail("config.version", f"unsupported version {json.dumps(config['version'])}; "
                                f"this airlift supports version {CONFIG_VERSION}")
    _object("config", config,
            ("format", "version", "name", "description", "seed_set", "policies", "max_steps", "seeds",
             "scenarios"))
    if config["format"] != CONFIG_FORMAT:
        _fail("config.format", f"expected {json.dumps(CONFIG_FORMAT)}, got {json.dumps(config['format'])}")
    if not _is_int(config["version"]) or config["version"] != CONFIG_VERSION:
        _fail("config.version", f"unsupported version {json.dumps(config['version'])}; "
                                f"this airlift supports version {CONFIG_VERSION}")
    _string("config.name", config["name"])
    _string("config.description", config["description"])
    _string("config.seed_set", config["seed_set"], choices=SEED_SETS)

    policies = _list("config.policies", config["policies"])
    for i, policy in enumerate(policies):
        _string(f"config.policies[{i}]", policy, choices=POLICY_NAMES)
    _unique("config.policies", policies)

    if config["max_steps"] is not None:
        _int("config.max_steps", config["max_steps"], minimum=1)

    seeds = _list("config.seeds", config["seeds"])
    for i, pair in enumerate(seeds):
        _object(f"config.seeds[{i}]", pair, ("env", "policy"))
        _int(f"config.seeds[{i}].env", pair["env"], minimum=0, maximum=2 ** 32 - 1)
        _int(f"config.seeds[{i}].policy", pair["policy"], minimum=0, maximum=2 ** 32 - 1)
    _unique("config.seeds[].env", [pair["env"] for pair in seeds])

    scenarios = _list("config.scenarios", config["scenarios"])
    for i, scenario in enumerate(scenarios):
        _validate_scenario(f"config.scenarios[{i}]", scenario)
    _unique("config.scenarios[].name", [s["name"] for s in scenarios])

    return copy.deepcopy(config)


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f"duplicate key {json.dumps(key)} in JSON object")
        result[key] = value
    return result


def _reject_constant(name):
    raise ConfigError(f"{name} is not valid JSON")


def parse_config(text, source="<string>"):
    """Parse and validate configuration text (JSON)."""
    try:
        data = json.loads(text, object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"{source}: invalid JSON: {exc}") from None
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from None
    try:
        return validate_config(data)
    except ConfigError as exc:
        raise ConfigError(f"{source}: {exc}") from None


def bundled_config_names():
    """Names of the configurations shipped inside the package."""
    files = resources.files(_BUNDLED_PACKAGE)
    return sorted(entry.name[:-5] for entry in files.iterdir() if entry.name.endswith(".json"))


def bundled_config_text(name):
    if name not in bundled_config_names():
        raise ConfigError(f"no bundled configuration named {json.dumps(name)}; "
                          f"available: {', '.join(bundled_config_names())}")
    return resources.files(_BUNDLED_PACKAGE).joinpath(name + ".json").read_text(encoding="utf-8")


def load_config(name_or_path):
    """Load a bundled configuration by name (e.g. ``"smoke"``) or a JSON file by path.

    :return: ``(config, text, source)``: the validated configuration, the exact text that
        was parsed, and a description of where it came from.
    """
    if name_or_path in bundled_config_names():
        text = bundled_config_text(name_or_path)
        source = f"bundled:{name_or_path}"
    else:
        if not name_or_path.lower().endswith(".json"):
            raise ConfigError(f"{json.dumps(name_or_path)} is neither a bundled configuration "
                              f"({', '.join(bundled_config_names())}) nor a .json file")
        try:
            with open(name_or_path, encoding="utf-8") as f:
                text = f.read()
        except OSError as exc:
            raise ConfigError(f"cannot read {name_or_path}: {exc.strerror or exc}") from None
        source = name_or_path
    return parse_config(text, source), text, source


def config_digest(config):
    """SHA-256 of the canonical JSON form of a configuration (key order and spacing ignored)."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()
