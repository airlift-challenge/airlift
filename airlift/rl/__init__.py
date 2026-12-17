"""Optional reinforcement-learning interfaces for the Airlift simulator.

Install with the ``rl`` extra (``pip install "airlift-challenge[rl]"``), which adds Gymnasium.
The core simulator does not import this package, so planners and the benchmark do not need Gymnasium.

* :class:`~airlift.rl.gymnasium_env.AirliftGymnasiumEnv`: a *centralised* single-agent Gymnasium
  environment that controls every plane with one factored ``MultiDiscrete`` action. See
  ``docs/RL-INTERFACE.md`` for the contract.
"""
try:
    import gymnasium  # noqa: F401
except ImportError as exc:  # pragma: no cover - exercised only without the extra
    raise ImportError(
        "airlift.rl needs Gymnasium. Install the optional extra: pip install \"airlift-challenge[rl]\" "
        "(or pip install \"gymnasium>=1.0,<2\").") from exc

from airlift.rl.gymnasium_env import (AirliftGymnasiumEnv, AdapterOverflowError, StateInvalidActionError,
                                      OBSERVATION_VERSION)

__all__ = ["AirliftGymnasiumEnv", "AdapterOverflowError", "StateInvalidActionError", "OBSERVATION_VERSION"]
