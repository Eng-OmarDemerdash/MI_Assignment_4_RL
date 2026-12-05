"""Implement the delivery grid using Gymnasium's Env API."""

from typing import Any

import gymnasium as gym

from rl_lab.contracts import SLIP


class DeliveryEnv(gym.Env[int, int]):
    """One discrete state per grid cell and four movement actions."""

    def __init__(self, slip: float = SLIP) -> None:
        """Set up the Gymnasium spaces for the delivery maze.

        Args:
            slip: Probability that a move executes in a perpendicular direction.
        """
        if not 0 <= slip <= 1:
            raise ValueError("slip must be between 0 and 1.")
        self.slip = slip
        raise NotImplementedError("Set up the action and observation spaces in DeliveryEnv.__init__.")

    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Return (start observation, info) for a new episode.

        Args:
            seed: Gymnasium RNG seed for reproducible transitions. None keeps the current RNG.
            options: Optional reset settings from Gymnasium callers. This maze has none.
        """
        raise NotImplementedError("Implement DeliveryEnv.reset, including Gymnasium seeding.")

    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Return (next observation, reward, terminated, truncated, info).

        Args:
            action: Intended direction ID. Up=0, Right=1, Down=2, Left=3.

        The info fields describe the executed direction and the outcome.
        """
        raise NotImplementedError("Implement DeliveryEnv.step using the maze rules in Part 4.")
