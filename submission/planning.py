"""Implement Bellman action values, a synchronous sweep, and value iteration."""

from collections.abc import Sequence

from rl_lab.model import FiniteModel


def action_values(model: FiniteModel, values: Sequence[float], state: int, gamma: float) -> tuple[float, ...]:
    """Return one expected return per action in model.actions order.

    Args:
        model: Supplied transition model with states, actions, and outcome branches.
        values: Current estimates of V(s), indexed by state ID.
        state: ID of the state whose actions are being evaluated.
        gamma: Discount factor for future rewards.
    """
    raise NotImplementedError("Implement the expected action values in action_values.")


def value_iteration_sweep(model: FiniteModel, values: Sequence[float], gamma: float
                          ) -> tuple[list[float], list[int | None], float]:
    """Return (new_values, policy, max_delta) for one synchronous sweep.

    Args:
        model: Supplied transition model defining the states and action IDs.
        values: Read-only estimates from the previous sweep, indexed by state ID.
        gamma: Discount factor for future rewards.

    The new values and policy are indexed by state ID. max_delta measures
    the largest absolute change from the supplied values.
    """
    raise NotImplementedError("Implement one synchronous sweep in value_iteration_sweep.")


def value_iteration(model: FiniteModel, *, gamma: float, max_iterations: int = 200,
                    tolerance: float = 1e-6) -> tuple[list[float], list[int | None], int]:
    """Return (values, policy, completed_sweeps) for a planning run.

    Args:
        model: Supplied transition model to plan on.
        gamma: Discount factor for future rewards.
        max_iterations: Maximum number of sweeps, including zero for the initial result.
        tolerance: Largest value change that counts as convergence.
    """
    raise NotImplementedError("Repeat sweeps until convergence or the iteration cap in value_iteration.")
