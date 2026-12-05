"""Small public cases with actionable reports for the required tasks."""

import importlib
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import ModuleType

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import numpy as np

from .contracts import ALGORITHMS, Episode, START
from .model import FiniteModel, grid_model
from .shaping import SCENARIOS, classify, parameters


def close(actual, expected, label):
    assert math.isclose(actual, expected, rel_tol=1e-8, abs_tol=1e-8), (
        f"{label}: expected {expected:g}; got {actual!r}."
    )


def env_api(module):
    env = module.DeliveryEnv(slip=0)
    assert isinstance(env.action_space, gym.spaces.Discrete) and env.action_space.n == 4, "Use Discrete(4) for actions."
    assert isinstance(env.observation_space, gym.spaces.Discrete) and env.observation_space.n == 35, "Use Discrete(35) for observations."
    check_env(env, skip_render_check=True, skip_close_check=True)
    assert env.reset(seed=7)[0] == START, "Reset must return the start observation, 14."


def grid_movement(module):
    env = module.DeliveryEnv(slip=0)
    env.reset(seed=11)
    for action, expected in ((3, 14), (0, 7), (0, 0), (1, 1), (1, 1)):
        state, reward, terminated, truncated, info = env.step(action)
        assert (state, reward, terminated, truncated) == (expected, -1, False, False), (
            f"Action {action}: expected observation {expected}, reward -1, and both flags False; "
            f"got {(state, reward, terminated, truncated)}."
        )
        assert info.get("actual_action") == action, "Return the actual action in info['actual_action']."


def grid_endings(module):
    env = module.DeliveryEnv(slip=0)
    env.reset(seed=1)
    for _ in range(6):
        goal = env.step(1)
    assert goal[:4] == (20, 20, True, False), f"The delivery should end at state 20 with reward +20; got {goal[:4]}."
    assert goal[4].get("outcome") == "goal", "A delivery sets info['outcome'] to 'goal'."
    env.reset(seed=1)
    env.step(1)
    hazard = env.step(2)
    assert hazard[:4] == (22, -25, True, False), f"The hazard should end at state 22 with reward -25; got {hazard[:4]}."
    assert hazard[4].get("outcome") == "hazard", "A hazard sets info['outcome'] to 'hazard'."


def grid_slip(module):
    env = module.DeliveryEnv(slip=1)
    outcomes = []
    for seed in range(24):
        env.reset(seed=seed)
        first = env.step(1)
        env.reset(seed=seed)
        assert first == env.step(1), "Resetting with the same seed must reproduce the same step."
        direction = first[4].get("actual_action")
        assert direction in (0, 2), "At full slip, Right should execute as Up or Down."
        assert first[0] == (7 if direction == 0 else 21), "The observation must follow the actual move."
        outcomes.append(direction)
    assert set(outcomes) == {0, 2}, "Both perpendicular directions must be possible."


def action_selection(module):
    rng = np.random.default_rng(9)
    assert module.choose_action([0, -3, 8, 7], 0, rng) == 2, "Greedy selection should take the highest-valued action."
    ties = {module.choose_action([8, -3, 8, 7], 0, rng) for _ in range(64)}
    assert ties == {0, 2}, f"Greedy ties should sample both best actions; got {ties}."
    explored = {module.choose_action([0, -3, 8, 7], 1, rng) for _ in range(64)}
    assert explored == {0, 1, 2, 3}, "With epsilon=1 every action should be possible."


def q_update(module):
    actual = module.q_learning_update(2, -1, [2, 8, 0, -4], alpha=.5, gamma=.5, terminated=False)
    close(actual, 2.5, "Q-learning should use the maximum next value")
    terminal = module.q_learning_update(2, -5, [2, 8], alpha=.5, gamma=.5, terminated=True)
    close(terminal, -1.5, "A true terminal step uses only the immediate reward")


def sarsa_update(module):
    actual = module.sarsa_update(2, -1, [2, 8, 0, -4], 0, alpha=.5, gamma=.5, terminated=False)
    close(actual, 1, "SARSA should use the sampled next action")
    terminal = module.sarsa_update(2, -5, [2, 8], None, alpha=.5, gamma=.5, terminated=True)
    close(terminal, -1.5, "A true terminal step needs no next action")


class ScriptedEpisode:
    """One or two predetermined transitions with a recorded action and seed."""

    def __init__(self, transitions):
        self.transitions = transitions
        self.actions = []

    def reset(self, *, seed=None):
        self.seed = seed
        return 0, {}

    def step(self, action):
        assert len(self.actions) < len(self.transitions), "Stop when the environment signals an ending."
        self.actions.append(action)
        return self.transitions[len(self.actions) - 1]


def run(module, env, q, algorithm="q-learning", *, training=True, epsilon=0):
    return module.run_episode(env, q, algorithm, alpha=.5, gamma=.5, epsilon=epsilon,
                              rng=np.random.default_rng(12), seed=131, training=training)


def episode_training(module):
    env = ScriptedEpisode([(1, -1, False, False, {}), (2, 20, True, False, {"outcome": "goal"})])
    q = np.array([[0., 1., 0., 0.], [4., 0., 0., 0.], [8., 8., 8., 8.]])
    result = run(module, env, q, "sarsa")
    assert result == Episode(19, 2, "goal"), f"Expected Episode(19, 2, 'goal'); got {result!r}."
    assert env.seed == 131 and env.actions == [1, 0], "Forward the seed and use the agent's actions."
    close(q[0, 1], 1, "First transition")
    close(q[1, 0], 12, "Terminal transition")


def check_time_limit(module, algorithm):
    env = ScriptedEpisode([(1, -1, False, True, {})])
    q = np.array([[0., 1., 0., 0.], [0., 8., 0., 0.]])
    try:
        result = run(module, env, q, algorithm)
    except NotImplementedError:
        raise
    except Exception as error:
        raise RuntimeError(f"{algorithm} time-limit episode raised {type(error).__name__}: {error}") from error
    assert result == Episode(-1, 1, "limit"), f"{algorithm}: expected Episode(-1, 1, 'limit'); got {result!r}."
    close(q[0, 1], 2, f"{algorithm} must bootstrap from the final observation at a time limit")


def episode_truncation(module):
    for algorithm in ALGORITHMS:
        check_time_limit(module, algorithm)


def episode_eval(module):
    env = ScriptedEpisode([(1, -20, True, False, {"outcome": "hazard"})])
    q = np.array([[0., 0., 8., 0.], [0., 8., 0., 0.]])
    initial = q.copy()
    result = run(module, env, q, training=False, epsilon=1)
    assert result == Episode(-20, 1, "hazard"), "Evaluation must keep the real outcome."
    assert env.actions == [2], "Evaluation must always exploit, even if training epsilon is nonzero."
    assert np.array_equal(q, initial), "Evaluation must leave the learned Q-table unchanged."


def logging(module):
    class Run:
        def __init__(self):
            self.rows = []

        def log(self, row):
            self.rows.append(row)

    run = Run()
    module.log_episode(run, 7, Episode(13, 8, "goal"))
    module.log_episode(run, 8, Episode(-30, 6, "hazard"))
    assert run.rows == [
        {"episode": 7, "episode_return": 13, "goal_reached": 1},
        {"episode": 8, "episode_return": -30, "goal_reached": 0},
    ], f"Log one row per episode using the handout's three keys; got {run.rows!r}."


def planning_example() -> FiniteModel:
    return FiniteModel((
        (((.25, 1, 2, False), (.75, 2, -2, True)), ((1.0, 1, -1, False),)),
        (((1.0, 2, 5, True),), ((1.0, 1, 0, False),)),
        ((), ()),
    ))


def planning_action_values(module: ModuleType) -> None:
    model = planning_example()
    q = module.action_values(model, [6., 4., 77.], 0, .5)
    assert len(q) == 2, "Return one score per action, including actions with negative value."
    close(q[0], -.5, "Weight both branches and omit future value on the terminal branch")
    close(q[1], 1, "Include discounted future value on a continuing branch")
    assert tuple(module.action_values(model, [6., 4., 77.], 2, .5)) == (0., 0.), "Terminal states have zero action values."


def planning_sweep(module: ModuleType) -> None:
    model = planning_example()
    initial = [0., 0., 0.]
    first, policy, delta = module.value_iteration_sweep(model, initial, .5)
    assert initial == [0., 0., 0.], "Keep the input values unchanged."
    assert list(first) == [-1., 5., 0.] and list(policy) == [0, 0, None], (
        f"Expected values [-1, 5, 0] and policy [0, 0, None]. Got {first}, {policy}."
    )
    close(delta, 5., "Maximum change on the first sweep")
    second, policy, delta = module.value_iteration_sweep(model, first, .5)
    assert list(second) == [1.5, 5., 0.] and list(policy) == [1, 0, None], "The second sweep should use the first sweep's values."
    close(delta, 2.5, "Maximum change on the second sweep")


def planning_convergence(module: ModuleType) -> None:
    model = planning_example()
    values, policy, count = module.value_iteration(model, gamma=.5)
    assert list(values) == [1.5, 5., 0.] and list(policy) == [1, 0, None] and count == 3, (
        f"Three sweeps should converge on the example. Got {values}, {policy}, and {count} sweeps."
    )
    values, policy, count = module.value_iteration(model, gamma=.5, max_iterations=1)
    assert list(values) == [-1., 5., 0.] and list(policy) == [0, 0, None] and count == 1, (
        "At the cap, return the values and policy from the last completed sweep."
    )


def shaping_case(key: str, solve=None):
    def check(module: ModuleType) -> None:
        if solve is None:
            from submission.planning import value_iteration
        else:
            value_iteration = solve
        settings = parameters(getattr(module, key)())
        model = grid_model("shaping", slip=settings["slip"], step_reward=settings["step_reward"])
        _, policy, _ = value_iteration(model, gamma=settings["gamma"], max_iterations=2000)
        actual, path = classify(policy)
        description = SCENARIOS.get(actual, actual.replace("_", " "))
        raise_if = f"Expected {SCENARIOS[key]}. Your intended route gives {description}. States visited: {path}."
        assert actual == key, raise_if
    return check


def comparison_workflow(_: ModuleType) -> None:
    from .experiment import compare
    from .planning import shaping_results, student_plans
    from .report import read_report_data

    plans = student_plans()
    shaping = shaping_results()
    for scenario in shaping:
        assert scenario["status"] == "Pass", (
            f"{scenario['title']} in the report: {scenario.get('detail', scenario['status'])}."
        )
    with TemporaryDirectory(prefix="cmps402-comparison-") as directory:
        report, _ = compare(Path(directory), quick=True, mode="disabled", progress=lambda _: None,
                            plans=plans, shaping=shaping)
        runs = read_report_data(report)["runs"]
    assert tuple(run["algorithm"] for run in runs) == ALGORITHMS, "The report should include both algorithms."
    for run in runs:
        assert len(run["returns"]) == 30 and len(run["attempts"]) == 4, (
            f"{run['algorithm']} should have 30 training returns and four replay checkpoints."
        )


PUBLIC = {
    "planning-action-values": ("planning", planning_action_values),
    "planning-sweep": ("planning", planning_sweep),
    "planning-convergence": ("planning", planning_convergence),
    **{f"shape-{key.replace('_', '-')}": ("shaping", shaping_case(key)) for key in SCENARIOS},
    "gym-api": ("environment", env_api),
    "grid-movement": ("environment", grid_movement),
    "grid-endings": ("environment", grid_endings),
    "seeded-slips": ("environment", grid_slip),
    "epsilon-greedy": ("agents", action_selection),
    "q-learning-update": ("agents", q_update),
    "sarsa-update": ("agents", sarsa_update),
    "train-episode": ("training", episode_training),
    "time-limit": ("training", episode_truncation),
    "frozen-evaluation": ("training", episode_eval),
    "experiment-log": ("training", logging),
    "comparison-workflow": ("training", comparison_workflow),
}


def run_case(cases, key, folder):
    import types

    # Load the submitted modules under their normal names in a fresh process.
    package = types.ModuleType("submission")
    package.__path__ = [str(folder)]
    sys.modules["submission"] = package
    file, check = cases[key]
    check(importlib.import_module(f"submission.{file}"))


def worker(cases, key, folder):
    try:
        run_case(cases, key, Path(folder).resolve())
    except NotImplementedError as error:
        print(error)
        return 3
    except AssertionError as error:
        print(error or "The result did not meet this case's specification.")
        return 2
    except Exception as error:
        print(f"{type(error).__name__}: {error}")
        return 4
    print("Passed.")
    return 0


def collect(command, cases, folder, timeout=8, cwd=None):
    rows = []
    verdicts = {0: "PASS", 2: "WRONG ANSWER", 3: "NOT IMPLEMENTED", 4: "RUNTIME ERROR"}
    for key in cases:
        try:
            result = subprocess.run([sys.executable, *command, key, str(folder)], capture_output=True,
                                    encoding="utf-8", errors="replace", timeout=timeout, cwd=cwd,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            status = verdicts.get(result.returncode, "RUNTIME ERROR")
            detail = (result.stdout.strip() or result.stderr.strip() or "No result returned.")[-1000:]
        except subprocess.TimeoutExpired:
            status, detail = "TIME LIMIT", f"Exceeded {timeout} seconds. Check for an episode that never ends."
        rows.append((key, status, detail))
    return rows


if __name__ == "__main__":
    raise SystemExit(worker(PUBLIC, sys.argv[1], sys.argv[2]))
