"""Validate and describe route choices on the two-goal shaping grid."""

from collections.abc import Sequence
from math import isfinite
from typing import TypedDict

from .model import grids


class Parameters(TypedDict):
    """Settings for one shaping scenario.

    slip is the probability of a slip. gamma discounts future rewards.
    step_reward applies to moves that end in nonterminal cells.
    """

    slip: float
    gamma: float
    step_reward: float


SCENARIOS = {
    "near_risky": "Near goal · cliff route",
    "near_safe": "Near goal · upper route",
    "far_risky": "Far goal · cliff route",
    "far_safe": "Far goal · upper route",
    "avoid_all_exits": "Stay in a cycle",
    "rush_to_exit": "Take the immediate cliff exit",
}


def parameters(values: Parameters) -> Parameters:
    bounds = {"slip": (0, 1), "gamma": (0, .99), "step_reward": (-10, 10)}
    if not isinstance(values, dict) or set(values) != set(bounds):
        raise ValueError("Return a dictionary with slip, gamma, and step_reward.")
    for key, (low, high) in bounds.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not isfinite(value) or not low <= value <= high:
            raise ValueError(f"{key} must be a number between {low} and {high}.")
    return values


def intended_route(name: str, policy: Sequence[int | None]) -> tuple[list[int], bool]:
    """Follow intended actions, stopping on a terminal cell or a repeated state."""
    spec = grids()[name]
    terrain = "".join(spec["map"])
    current = spec["start"]
    path = [current]
    seen = {current}
    while terrain[current] not in spec["rewards"]:
        action = policy[current]
        if action is None:
            return path, False
        if action not in range(4):
            raise ValueError(f"Invalid action {action!r} at state {current}.")
        current = spec["neighbors"][current][action]
        path.append(current)
        if current in seen:
            return path, True
        seen.add(current)
    return path, False


def classify(policy: Sequence[int | None]) -> tuple[str, list[int]]:
    path, cycle = intended_route("shaping", policy)
    if cycle:
        return "avoid_all_exits", path
    terrain = "".join(grids()["shaping"]["map"])
    tile = terrain[path[-1]]
    if tile == "X":
        return ("rush_to_exit" if len(path) == 2 else "other_hazard"), path
    if tile in ("g", "G"):
        via_upper = any(state < 5 for state in path)
        via_cliff = 16 in path
        goal = "near" if tile == "g" else "far"
        if via_upper and not via_cliff:
            return f"{goal}_safe", path
        if via_cliff and not via_upper:
            return f"{goal}_risky", path
        return f"{goal}_other", path
    return "incomplete", path
