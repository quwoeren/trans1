"""Random non-learning baseline for candidate-action environments."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray


class RandomPolicy:
    """Select random available candidate actions from each local observation."""

    name = "random"

    def __init__(self, seed: int | None = None) -> None:
        self._rng = np.random.default_rng(seed)

    def act(
        self,
        obs: dict[str, Any],
        avail_actions: NDArray[np.bool_],
        agent_id: int = 0,
    ) -> int:
        """Return a random available action index."""
        del obs, agent_id
        available = np.flatnonzero(avail_actions)
        if available.size == 0:
            return 0
        return int(self._rng.choice(available))

    def act_batch(
        self,
        observations: list[dict[str, Any]],
        available_actions: list[NDArray[np.bool_]],
    ) -> list[int]:
        """Return one action per agent."""
        return [
            self.act(obs, mask, agent_id=agent_id)
            for agent_id, (obs, mask) in enumerate(zip(observations, available_actions))
        ]
