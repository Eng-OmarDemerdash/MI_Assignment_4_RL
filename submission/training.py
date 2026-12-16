"""Connect your agents to an environment and record the training metrics."""

from typing import Protocol

import gymnasium as gym
import numpy as np
from numpy.typing import NDArray

from rl_lab.contracts import Algorithm, Episode
from .agents import choose_action, q_learning_update, sarsa_update


class Logger(Protocol):
    def log(self, data: dict[str, int | float]) -> None: ...


def run_episode(env: gym.Env[int, int], q: NDArray[np.float64], algorithm: Algorithm, *,
                alpha: float, gamma: float, epsilon: float, rng: np.random.Generator,
                seed: int, training: bool) -> Episode:
    """Run one episode and return Episode(total_reward, steps, outcome).

    Args:
        env: Gymnasium environment for this episode. The app wraps it with TimeLimit.
        q: Mutable Q-table indexed by [state, action], shared across episodes.
        algorithm: Update rule to use during training, "q-learning" or "sarsa".
        alpha: Learning rate passed to the update rule.
        gamma: Discount factor for future rewards.
        epsilon: Exploration probability during training.
        rng: Supplied generator for action selection, including ties.
        seed: Seed to pass when resetting the environment.
        training: True for exploration and updates. False for greedy evaluation with a frozen table.
    """
    # 1) reset env
    #    so that every episode starts from scratch (q-table retains info learned from old episodes)
    state, info = env.reset(seed=seed)
    total_reward = 0.0
    steps = 0

    # 2) two modes: training & evaluation
    #    disable exploration during evaluation
    #    evaluation (epsilon = 0, no exploration, no q-update)
    if not training:
        epsilon = 0.0

    # 3) choose first action
    #    exploitation: selects action with largest q-value
    #    exploration : selects random action
    action = choose_action(q[state], epsilon, rng)
    # this action here is intended action not actual performed
    # actual action peformed is determined by env.step func
    
    while True:
        # 4) execute action
        next_state, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        next_action = None

        # 5) update q-table during training
        if training:

            if algorithm == "q-learning":

                q[state, action] = q_learning_update(
                    q[state, action],
                    reward,
                    q[next_state],
                    alpha=alpha,
                    gamma=gamma,
                    terminated=terminated
                )

            elif algorithm == "sarsa":
                # sarsa needs to select next action before updating q-table
                if not terminated:
                    next_action = choose_action(
                        q[next_state], epsilon, rng
                    )

                q[state, action] = sarsa_update(
                    q[state, action],
                    reward,
                    q[next_state],
                    next_action,
                    alpha=alpha,
                    gamma=gamma,
                    terminated=terminated
                )

        # 6) check if episode ended
        if terminated:
            outcome = info["outcome"]
            break

        if truncated:
            outcome = "limit"
            break

        # 7) update state and action for next iteration
        state = next_state

        if next_action is None:
            action = choose_action(q[state], epsilon, rng)
        else:
            action = next_action

    # 8) return episode results
    return Episode(total_reward, steps, outcome)


def log_episode(run: Logger, episode: int, result: Episode) -> None:
    """Call run.log with the three training metrics listed in the handout.

    Args:
        run: Supplied logger that forwards the row to W&B and the comparison report.
        episode: One-based training episode number.
        result: Total reward, step count, and outcome returned by run_episode.
    """
    # reaching goal = 1
    # limit or hazard = 0
    if result.outcome == "goal":
        goal_reached = 1
    else:
        goal_reached = 0

    run.log({
        "episode": episode,
        "episode_return": result.total_reward,
        "goal_reached": goal_reached
    })
