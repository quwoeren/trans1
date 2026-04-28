"""Greedy feature-based non-learning baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

COVERAGE_GAIN_COL = 2
TARGET_BELIEF_COL = 4


class GreedyCoveragePolicy:
    """Select the available candidate with highest expected coverage gain."""

    name = "greedy_coverage"

    def act(
        self,
        obs: dict[str, Any],
        avail_actions: NDArray[np.bool_],
        agent_id: int = 0,
    ) -> int:
        """Return the action index with maximum expected coverage gain."""
        del agent_id
        return _argmax_available(obs["candidate_features"], avail_actions, COVERAGE_GAIN_COL)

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


class GreedyBeliefSearchPolicy:
    """Select the available candidate with highest target belief score."""

    name = "greedy_belief_search"

    def act(
        self,
        obs: dict[str, Any],
        avail_actions: NDArray[np.bool_],
        agent_id: int = 0,
    ) -> int:
        """Return the action index with maximum target belief score."""
        del agent_id
        return _argmax_available(obs["candidate_features"], avail_actions, TARGET_BELIEF_COL)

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


def _argmax_available(
    candidate_features: NDArray[np.float64],
    avail_actions: NDArray[np.bool_],
    feature_column: int,
) -> int:
    """Return the available index with maximum feature value."""
    available = np.flatnonzero(avail_actions)
    if available.size == 0:
        return 0
    values = candidate_features[available, feature_column]
    return int(available[int(np.argmax(values))])
