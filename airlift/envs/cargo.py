from __future__ import annotations

# The following imports from the airport module for type checking only (and avoids circular imports)
# See https://www.stefaanlippens.net/circular-imports-type-hints-python.html
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from airlift.envs import Airport

CargoID = int


class Cargo:
    """Defines the properties of each single piece of Cargo"""

    def __init__(self, id, source_airport, end_airport, weight=1, soft_deadline=2 ** 32, hard_deadline=2 ** 32,
                 earliest_pickup_time=0):
        self.weight: int = weight
        self.earliest_pickup_time = earliest_pickup_time
        self.id: CargoID = id
        self.soft_deadline = soft_deadline
        self.hard_deadline = hard_deadline
        self.source_airport: Airport = source_airport
        self.end_airport: Airport = end_airport
        self.delivery_time = None
        self.reward = 0
        self.missed_softdeadline = False
        self.missed_hardeadline = False

    def is_available(self, elapsed_steps) -> bool:
        """True once the cargo has been released for pickup (``earliest_pickup_time`` has passed).

        This only describes the release time. It stays true after the cargo is delivered or missed; use
        :meth:`is_loadable` to decide whether a plane may pick the cargo up.
        """
        return elapsed_steps >= self.earliest_pickup_time

    @property
    def is_delivered(self) -> bool:
        return self.delivery_time is not None

    def is_missed(self, elapsed_steps) -> bool:
        """True once the hard deadline has passed without a delivery (the same rule as ``AirliftEnv.cargo_missed``).

        ``missed_hardeadline`` is only set at the end of the step in which the deadline passes, so code running
        during that step uses this method rather than the flag.
        """
        return self.delivery_time is None and elapsed_steps > self.hard_deadline

    def is_terminal(self, elapsed_steps) -> bool:
        """Delivered or missed: the cargo's outcome is final and it takes no further part in the episode."""
        return self.is_delivered or self.is_missed(elapsed_steps)

    def is_loadable(self, elapsed_steps) -> bool:
        """Released for pickup and not yet delivered or missed (added in 1.1.0.dev4).

        Earlier versions only checked the release time, so a plane could pick delivered cargo up again at its
        destination and fly it away (it stayed "delivered"), and could load cargo that had already missed its
        hard deadline.
        """
        return self.is_available(elapsed_steps) and not self.is_terminal(elapsed_steps)
