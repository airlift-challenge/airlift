# Version of the client/service wire protocol exchanged in PING. It is independent
# of the package version: change it only when messages become incompatible.
# Releases up to 1.0 sent the package version, which was also "1.0".
PROTOCOL_VERSION = "1.0"


class AIRLIFT_RL:
    PING = "AIRLIFT_RL.PING"
    PONG = "AIRLIFT_RL.PONG"

    ENV_CREATE = "AIRLIFT_RL.ENV_CREATE"
    ENV_CREATE_RESPONSE = "AIRLIFT_RL.ENV_CREATE_RESPONSE"

    ENV_RESET = "AIRLIFT_RL.ENV_RESET"
    ENV_RESET_RESPONSE = "AIRLIFT_RL.ENV_RESET_RESPONSE"
    ENV_RESET_TIMEOUT = "AIRLIFT_RL.ENV_RESET_TIMEOUT"

    ENV_STEP = "AIRLIFT_RL.ENV_STEP"
    ENV_STEP_RESPONSE = "AIRLIFT_RL.ENV_STEP_RESPONSE"
    ENV_STEP_TIMEOUT = "AIRLIFT_RL.ENV_STEP_TIMEOUT"

    ENV_SUBMIT = "AIRLIFT_RL.ENV_SUBMIT"
    ENV_SUBMIT_RESPONSE = "AIRLIFT_RL.ENV_SUBMIT_RESPONSE"

    ERROR = "AIRLIFT_RL.ERROR"


def _node_link_kwargs(function):
    # networkx 3.4 added the ``edges`` keyword and 3.6 changed its default from
    # "links" to "edges". Pin "links" (the protocol 1.0 format) so that clients and
    # services on different networkx versions understand each other.
    import inspect

    if "edges" in inspect.signature(function).parameters:
        return {"edges": "links"}
    return {}


def route_map_to_json(graph):
    """Serialize a route-map graph for the wire (node-link format, ``links`` key)."""
    from networkx.readwrite import json_graph

    return json_graph.node_link_data(graph, **_node_link_kwargs(json_graph.node_link_data))


def route_map_from_json(data):
    """Inverse of :func:`route_map_to_json`."""
    from networkx.readwrite import json_graph

    return json_graph.node_link_graph(data, **_node_link_kwargs(json_graph.node_link_graph))
