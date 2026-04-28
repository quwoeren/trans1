"""Frontier-oriented non-learning baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

COVERAGE_GAIN_COL = 2
DISTANCE_COST_COL = 6


class FrontierSearchPolicy:
    """Prefer available candidates with coverage gain and low travel cost."""

    name = "frontier_search"

    def act(
        self,
        obs: dict[str, Any],
        avail_actions: NDArray[np.bool_],
        agent_id: int = 0,
    ) -> int:
        """Return a frontier-like action based on local candidate features."""
        del agent_id
        candidate_features = obs["candidate_features"]
        available = np.flatnonzero(avail_actions)
        if available.size == 0:
            return 0
        coverage_gain = candidate_features[available, COVERAGE_GAIN_COL]
        distance_cost = candidate_features[available, DISTANCE_COST_COL]
        score = coverage_gain - 0.05 * distance_cost
        return int(available[int(np.argmax(score))])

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
