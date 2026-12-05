"""Supplied explicit transition model. The maze geometry is precomputed."""

from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path


type Branch = tuple[float, int, float, bool]


@dataclass(frozen=True)
class FiniteModel:
    """For each state, store one sequence of outcome branches per action."""

    rows: tuple[tuple[tuple[Branch, ...], ...], ...]

    @property
    def states(self) -> range:
        """State IDs in order, including wall cells."""
        return range(len(self.rows))

    @property
    def actions(self) -> range:
        """Action IDs in order for every state."""
        return range(len(self.rows[0]))

    def is_terminal(self, state: int) -> bool:
        """Return whether this state ID has no outgoing actions."""
        return not self.rows[state][0]

    def transitions(self, state: int, action: int) -> tuple[Branch, ...]:
        """Return (probability, next_state, reward, terminated) outcome branches.

        Args:
            state: ID of the state before the move.
            action: ID of the intended move from that state.
        """
        return self.rows[state][action]


@cache
def grids() -> dict[str, dict]:
    return json.loads(Path(__file__).with_name("grid_data.json").read_text(encoding="utf-8"))


def grid_model(name: str, *, slip: float, step_reward: float) -> FiniteModel:
    """Use stored successors to construct each action's weighted branches."""
    grid = grids()[name]
    terrain = "".join(grid["map"])
    terminal_rewards = grid["rewards"]
    rows = []
    for state, successors in enumerate(grid["neighbors"]):
        actions = []
        for action in range(4):
            branches = []
            if terrain[state] not in terminal_rewards and terrain[state] != "#":
                choices = ((1 - slip, action), (slip / 2, (action - 1) % 4),
                           (slip / 2, (action + 1) % 4))
                for probability, direction in choices:
                    if probability > 0:
                        following = successors[direction]
                        tile = terrain[following]
                        branches.append((probability, following, terminal_rewards.get(tile, step_reward),
                                         tile in terminal_rewards))
            actions.append(tuple(branches))
        rows.append(tuple(actions))
    return FiniteModel(tuple(rows))
