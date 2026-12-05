"""Run a student's value-iteration sweeps and prepare report frames."""

from collections.abc import Callable, Sequence
from math import isfinite

from .contracts import GAMMA, SLIP, STEP_REWARD
from .model import FiniteModel, grid_model
from .shaping import SCENARIOS, classify, parameters

type ActionValues = Callable[[FiniteModel, Sequence[float], int, float], Sequence[float]]
type Sweep = Callable[[FiniteModel, Sequence[float], float], tuple[Sequence[float], Sequence[int | None], float]]


def record_plan(model: FiniteModel, actions: ActionValues, sweep: Sweep) -> list[dict]:
    previous = [0.0] * len(model.states)
    frames = [{"delta": 0.0, "q": [[0.0] * len(model.actions) for _ in model.states],
               "policy": [None] * len(model.states), "values": previous.copy()}]
    for _ in range(100):
        scores = [list(actions(model, previous, state, GAMMA)) for state in model.states]
        values, policy, delta = sweep(model, previous, GAMMA)
        if (len(values) != len(model.states) or len(policy) != len(model.states)
            or not all(len(row) == len(model.actions) and all(isfinite(value) for value in row) for row in scores)
            or not all(isfinite(value) for value in values) or not isfinite(delta) or delta < 0
            or any(action is not None and action not in model.actions for action in policy)):
            raise ValueError("Return a valid action value, state value, and policy for each state.")
        frames.append({"delta": round(float(delta), 6),
                       "q": [[round(float(value), 3) for value in row] for row in scores],
                       "policy": [None if action is None else int(action) for action in policy],
                       "values": [round(float(value), 3) for value in values]})
        if delta <= 1e-6:
            break
        previous = list(values)
    return frames


def student_plans() -> dict[str, list[dict]]:
    from submission.planning import action_values, value_iteration_sweep

    return {f"{slip:g}": record_plan(grid_model("delivery", slip=slip, step_reward=STEP_REWARD),
                                    action_values, value_iteration_sweep) for slip in (SLIP, .30)}


def shaping_results() -> list[dict]:
    from submission import shaping
    from submission.planning import value_iteration

    results = []
    for key, title in SCENARIOS.items():
        entry = {"id": key, "title": title}
        try:
            settings = parameters(getattr(shaping, key)())
            model = grid_model("shaping", slip=settings["slip"], step_reward=settings["step_reward"])
            values, policy, _ = value_iteration(model, gamma=settings["gamma"], max_iterations=2000)
            if (len(values) != len(model.states) or len(policy) != len(model.states)
                or not all(isfinite(value) for value in values)):
                raise ValueError("Return one finite value and one policy entry per state.")
            actual, path = classify(policy)
            entry.update(settings=settings, actual=actual, path=path,
                         values=[round(float(value), 3) for value in values],
                         policy=[None if action is None else int(action) for action in policy],
                         status="Pass" if key == actual else "Different route")
        except (NotImplementedError, ValueError, TypeError, IndexError, KeyError) as error:
            entry.update(status="Check your code", detail=str(error))
        results.append(entry)
    return results
