"""Simple deterministic lawn-mower style sweeping baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

ROW_COL = 0
COL_COL = 1
DISTANCE_COST_COL = 6


class LawnMowerPolicy:
    """Choose candidates that follow a row-wise sweeping pattern."""

    name = "lawn_mower"

    def act(
        self,
        obs: dict[str, Any],
        avail_actions: NDArray[np.bool_],
        agent_id: int = 0,
    ) -> int:
        """Return an available action that advances a simple serpentine sweep."""
        candidate_features = obs["candidate_features"]
        available = np.flatnonzero(avail_actions)
        if available.size == 0:
            return 0

        self_row = float(obs["self_state"][0])
        target_band = (agent_id % 4) / 4.0
        sweep_right = int(np.floor(self_row * 10.0)) % 2 == 0
        rows = candidate_features[available, ROW_COL]
        cols = candidate_features[available, COL_COL]
        distance_cost = candidate_features[available, DISTANCE_COST_COL]
        column_score = cols if sweep_right else 1.0 - cols
        score = column_score - np.abs(rows - target_band) - 0.02 * distance_cost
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
