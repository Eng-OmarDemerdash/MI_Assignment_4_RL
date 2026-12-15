"""Implement action selection and the two scalar tabular updates."""

import numpy as np
from numpy.typing import ArrayLike


def choose_action(values: ArrayLike, epsilon: float, rng: np.random.Generator) -> int:
    """Return an action index from one row of action values.

    Args:
        values: Q-values for one state, indexed by action ID.
        epsilon: Probability of choosing an action through exploration.
        rng: Supplied random generator for exploration and greedy ties.
    """
    # generate probability and compare it with epsilon
    prob = rng.random()

    # strictly less than epsilon
    # ε = 0 should never explore. With <, no draw can be below 0, so it never does. With <=, a draw of exactly 0.0 would explore.
    # ε = 1 should always explore. With <, every draw (all below 1) qualifies.

    # then we explore
    if epsilon > prob:
        # return a random action index (0 -> len(values) - 1)
        return rng.integers(0, len(values))

    # then we exploit (choose best action)
    max_value = np.max(values)
    max_indices = np.where(values == max_value)[0]

    # if there is more than one action that has same max choose random
    return rng.choice(max_indices)


def q_learning_update(
    current: float,
    reward: float,
    next_values: ArrayLike,
    *,
    alpha: float,
    gamma: float,
    terminated: bool,
) -> float:
    """Return the updated Q-learning value as a scalar.

    Args:
        current: Q-value of the state-action pair before the transition.
        reward: Immediate reward from the environment.
        next_values: Q-values at the successor state, indexed by action ID.
        alpha: Learning rate for the update.
        gamma: Discount factor for future rewards.
        terminated: Whether the transition reached a true terminal state.
    """
    if terminated:
        # the game ended when you entered it. The future return is exactly 0, because no more rewards can ever arrive.
        return current + alpha * (reward - current)

    next_max_value = np.max(next_values)
    return current + alpha * (reward + gamma * next_max_value - current)


def sarsa_update(
    current: float,
    reward: float,
    next_values: ArrayLike,
    next_action: int | None,
    *,
    alpha: float,
    gamma: float,
    terminated: bool,
) -> float:
    """Return the updated SARSA value as a scalar.

    Args:
        current: Q-value of the state-action pair before the transition.
        reward: Immediate reward from the environment.
        next_values: Q-values at the successor state, indexed by action ID.
        next_action: Action already chosen at the successor state. None on termination.
        alpha: Learning rate for the update.
        gamma: Discount factor for future rewards.
        terminated: Whether the transition reached a true terminal state.
    """
    if terminated:
        # the game ended when you entered it. The future return is exactly 0, because no more rewards can ever arrive.
        return current + alpha * (reward - current)
    
    return current + alpha * (reward + gamma * next_values[next_action] - current)
