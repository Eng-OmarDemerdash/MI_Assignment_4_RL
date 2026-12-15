"""Implement Bellman action values, a synchronous sweep, and value iteration."""

import math

from collections.abc import Sequence

from rl_lab.model import FiniteModel


def action_values(
    model: FiniteModel, values: Sequence[float], state: int, gamma: float
) -> tuple[float, ...]:
    """Return one expected return per action in model.actions order.

    Args:
        model: Supplied transition model with states, actions, and outcome branches.
        values: Current estimates of V(s), indexed by state ID.
        state: ID of the state whose actions are being evaluated.
        gamma: Discount factor for future rewards.
    """
    actions_value_list = list()
    if model.is_terminal(state):
        # any action at terminal state has zero value return a tuple of zeros
        actions_value_list = [0 for x in model.actions]
        return tuple(actions_value_list)

    for action in model.actions:
        # (probability, next_state, reward, terminated)
        action_outcomes = model.transitions(state, action)

        sum = 0
        for outcome in action_outcomes:
            probability, next_state, reward, terminated = outcome
            if terminated:
                sum += probability * reward
            else:
                sum += probability * (reward + gamma * values[next_state])
        actions_value_list.append(sum)

    return tuple(actions_value_list)


def value_iteration_sweep(
    model: FiniteModel, values: Sequence[float], gamma: float
) -> tuple[list[float], list[int | None], float]:
    """Return (new_values, policy, max_delta) for one synchronous sweep.

    Args:
        model: Supplied transition model defining the states and action IDs.
        values: Read-only estimates from the previous sweep, indexed by state ID.
        gamma: Discount factor for future rewards.

    The new values and policy are indexed by state ID. max_delta measures
    the largest absolute change from the supplied values.
    """
    new_values_list = list()
    new_policy = list()
    max_delta = -math.inf

    for state in model.states:
        state_action_values = action_values(model, values, state, gamma)
        max_value = max(state_action_values)
        max_value_action_id = state_action_values.index(max_value)

        # if a terminal state no action would be taken
        if model.is_terminal(state):
            max_value_action_id = None

        # add new value
        new_values_list.append(max_value)

        # get max absolute diff
        max_delta = max(max_delta, abs(max_value - values[state]))

        # add new policy action
        new_policy.append(max_value_action_id)

    return new_values_list, new_policy, max_delta


def value_iteration(
    model: FiniteModel,
    *,
    gamma: float,
    max_iterations: int = 200,
    tolerance: float = 1e-6,
) -> tuple[list[float], list[int | None], int]:
    """Return (values, policy, completed_sweeps) for a planning run.

    Args:
        model: Supplied transition model to plan on.
        gamma: Discount factor for future rewards.
        max_iterations: Maximum number of sweeps, including zero for the initial result.
        tolerance: Largest value change that counts as convergence.
    """
    sweeps = 0
    current_values_list = [0 for state in model.states]
    policy = None
    while True:
        sweeps += 1
        new_values_list, new_policy, max_delta = value_iteration_sweep(
            model, current_values_list, gamma
        )

        # update for next iteration
        current_values_list = new_values_list
        policy = new_policy

        # we reached convergence tolerance break
        if max_delta <= tolerance:
            break
        if sweeps == max_iterations:
            break

    return current_values_list, policy, sweeps
