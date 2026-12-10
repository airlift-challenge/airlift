"""Custom gym spaces used by the Airlift observation, state and action spaces.

* :class:`List`: a variable-length list of elements from one space, at most ``maxsize`` long.
* :class:`NamedTuple`: a :class:`gym.spaces.Tuple` whose values are instances of a ``typing.NamedTuple``.
* :class:`DiGraph`: a networkx directed graph whose node IDs are integers below ``nnodes``.

Flattening (``gym.spaces.flatdim``/``flatten``/``unflatten``) is supported for ``List`` and ``NamedTuple``.
``List`` pads unused entries with NaN, so its flat vectors are not members of a ``Box`` and
``flatten_space`` deliberately raises. ``DiGraph`` has no flat encoding: see docs/ENVIRONMENT-AUDIT.md for the
representation options that were considered.
"""
import numbers
import typing

import networkx as nx
import numpy as np

import gym
from gym import Space
from gym.spaces.utils import flatdim, flatten, flatten_space, unflatten

from airlift.utils.seeds import generate_seed

# General note: it appears that recent versions of OpenAI gym are introducing similar space types (e.g., Sequence and Graph).
# We may use these in the future.

class List(Space[typing.List]):
    def __init__(self, space: Space, maxsize: int, dtype=np.int64, seed=None):
        self.space = space
        self.maxsize = maxsize

        super().__init__(None, dtype, seed)

    def seed(self, seed: typing.Optional[int] = None) -> list:
        seeds = super().seed(seed)
        seeds.append(self.space.seed(generate_seed(self.np_random)))

        return seeds # seeds is not the same shape as the set. Does that matter?

    def sample(self) -> typing.List:
        # Number of possible values returned by the space's sample function
        n = flatdim(self.space)

        # Determine how large the set should be.
        # Essentially we are iterating through each possible entry, and determine if it should be included or not.from
        # The probability that the element is not included is the same as the probably that it takes any
        # given value in the space.
        # Note: entries are sampled independently, so a sample can repeat a value.
        nentries = self.np_random.binomial(self.maxsize, n/(n+1))

        # Generate each entry by sampling from the space
        return [self.space.sample() for _ in range(nentries)]

    def contains(self, x) -> bool:
        if isinstance(x, (list, np.ndarray)):
            x = list(x)  # Promote list and ndarray to tuple for contains check
        return (
            isinstance(x, list)
            and len(x) <= self.maxsize
            and all(self.space.contains(part) for part in x)
        )

    def __repr__(self):
        return f"List({self.space},{self.maxsize})"

    def __eq__(self, other) -> bool:
        return isinstance(other, List) and self.maxsize == other.maxsize and self.space == other.space

    def __len__(self):
        return self.maxsize


@flatdim.register(List)
def _flatdim_list(space: List) -> int:
    return space.maxsize * flatdim(space.space)

@flatten.register(List)
# Entries in the ndarray which are unoccupied will be filled with nan's
def _flatten_list(space: List, x) -> np.ndarray:
    if len(x) > space.maxsize:
        raise ValueError(f"Cannot flatten {len(x)} entries into {space}")

    # Build a full-sized ndarray filled with nan's
    a = np.empty((flatdim(space),))
    a[:] = np.nan

    # Fill in the occupied entries
    actualsize = len(x) * flatdim(space.space)
    if actualsize > 0:
        a[0:actualsize] = np.concatenate([flatten(space.space, x_part) for x_part in x])

    return a


@unflatten.register(List)
def _unflatten_list(space: List, x: np.ndarray) -> list:
    """Inverse of the List flattening: entries are read until the first all-NaN chunk."""
    x = np.asarray(x, dtype=float)
    size = flatdim(space.space)
    if x.shape != (flatdim(space),):
        raise ValueError(f"Expected a vector of length {flatdim(space)} for {space}, got shape {x.shape}")
    result = []
    for i in range(space.maxsize):
        chunk = x[i * size:(i + 1) * size]
        if np.all(np.isnan(chunk)):
            break
        result.append(unflatten(space.space, chunk))
    return result


@flatten_space.register(List)
def _flatten_space_list(space: List):
    raise NotImplementedError(
        f"{space} flattens to a NaN-padded vector, which is not a member of any Box; "
        "flatten_space is therefore not defined. Use flatdim/flatten/unflatten.")


class NamedTuple(gym.spaces.Tuple):
    def __init__(
        self, namedtuple: typing.Type[typing.NamedTuple], spaces: typing.Dict[str, Space], seed: typing.Optional[typing.Union[int, typing.List[int]]] = None
    ):
        # Verify that namedtuple is a NamedTuple class.
        assert hasattr(namedtuple, '_fields'), "namedtuple must be a NamedTuple"

        assert frozenset(spaces.keys()) == frozenset(namedtuple._fields), "Keys in spaces must match field names in namedtuple"

        self.namedtuple = namedtuple

        # Assumes field names are returned in proper order
        spacestuple = (spaces[k] for k in namedtuple._fields)
        super().__init__(spacestuple, seed)

    def sample(self) -> tuple:
        # Unpack: the named tuple takes one argument per field (this passed a single generator before).
        return self.namedtuple(*(space.sample() for space in self.spaces))

    def contains(self, x) -> bool:
        if isinstance(x, (list, np.ndarray)):
            if len(x) != len(self.spaces):
                return False
            x = self.namedtuple(*x)  # Promote list and ndarray to the named tuple for contains check

        if not isinstance(x, self.namedtuple):
            return False
        else:
            return super().contains(x)

    def __repr__(self) -> str:
        return self.namedtuple.__name__ + "(" + ", ".join([str(self.namedtuple._fields[i]) + ":" + str(s) for i, s in enumerate(self.spaces)]) + ")"

    def __eq__(self, other) -> bool:
        # Compared the other *space* against the named tuple class before, so equal spaces were never equal.
        return isinstance(other, NamedTuple) and self.namedtuple is other.namedtuple and self.spaces == other.spaces


@unflatten.register(NamedTuple)
def _unflatten_namedtuple(space: NamedTuple, x: np.ndarray):
    dims = np.asarray([flatdim(s) for s in space.spaces], dtype=np.int_)
    parts = np.split(np.asarray(x), np.cumsum(dims[:-1]))
    return space.namedtuple(*(unflatten(s, part) for part, s in zip(parts, space.spaces)))


class DiGraph(Space[nx.DiGraph]):
    """A directed graph whose nodes are airports.

    ``nnodes`` is an exclusive upper bound on node IDs: every node must be an integer in ``[0, nnodes)``, so a
    graph has at most ``nnodes`` nodes. (Airlift numbers airports from 1 and passes ``max_airports + 1``.) Every
    node must carry ``node_attributes`` and every edge ``edge_attributes``; other attributes are allowed. Attribute
    values are not range-checked.

    Earlier versions only compared the node count with ``nnodes`` (rejecting a graph with exactly ``nnodes``
    nodes) and did not look at IDs or attributes.
    """

    def __init__(self, nnodes: int, node_attributes: typing.Container[str], edge_attributes: typing.Container[str], dtype=np.int64, seed=None):
        self.nnodes = nnodes
        self.node_attributes = node_attributes
        self.edge_attributes = edge_attributes

        # Note the shape is too big. We really need a separate a shape for the edges and nodes.
        super().__init__((nnodes, nnodes, len(node_attributes) + len(edge_attributes)), dtype, seed)

    def contains(self, x) -> bool:
        if not isinstance(x, nx.DiGraph) or isinstance(x, nx.MultiDiGraph) or len(x) > self.nnodes:
            return False
        for node, data in x.nodes(data=True):
            if isinstance(node, bool) or not isinstance(node, numbers.Integral) or not 0 <= node < self.nnodes:
                return False
            if any(a not in data for a in self.node_attributes):
                return False
        return all(all(a in data for a in self.edge_attributes) for _, _, data in x.edges(data=True))

    def sample(self):
        raise NotImplementedError("Sampling route-map graphs is not supported")

    def __eq__(self, other) -> bool:
        return isinstance(other, DiGraph) and self.nnodes == other.nnodes \
            and list(self.node_attributes) == list(other.node_attributes) \
            and list(self.edge_attributes) == list(other.edge_attributes)

    def __repr__(self):
        return f"DiGraph({self.nnodes}, {self.node_attributes}, {self.edge_attributes})"


_DIGRAPH_FLATTEN_MESSAGE = (
    "Route-map graphs have no flat encoding: a fixed-size encoding needs a decision on node ordering, "
    "missing edges and attribute scaling that has not been made. Read the graphs directly, or use "
    "nx.to_numpy_array(graph, nodelist=..., weight=...) for the attributes you need. "
    "See docs/ENVIRONMENT-AUDIT.md.")


@flatdim.register(DiGraph)
def _flatdim_digraph(space: DiGraph) -> int:
    raise NotImplementedError(_DIGRAPH_FLATTEN_MESSAGE)

@flatten.register(DiGraph)
def _flatten_digraph(space: DiGraph, x) -> np.ndarray:
    raise NotImplementedError(_DIGRAPH_FLATTEN_MESSAGE)


@unflatten.register(DiGraph)
def _unflatten_digraph(space: DiGraph, x):
    raise NotImplementedError(_DIGRAPH_FLATTEN_MESSAGE)


@flatten_space.register(DiGraph)
def _flatten_space_digraph(space: DiGraph):
    raise NotImplementedError(_DIGRAPH_FLATTEN_MESSAGE)
