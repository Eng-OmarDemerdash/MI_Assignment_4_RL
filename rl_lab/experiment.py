"""Run comparable experiments and produce a report from the same logged data."""

from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from statistics import mean
from collections.abc import Callable
from tempfile import mkdtemp
from typing import Literal

import gymnasium as gym
import numpy as np

from .contracts import (
    ACTION_NAMES, ALGORITHMS, ALPHA, EPSILON, EVALUATION_SEEDS, GAMMA, SLIP, SEEDS,
    STATE_COUNT, STEP_LIMIT, TRAINING_EPISODES, Algorithm,
)
from .report import write_report

TRACKING_LABELS = {"offline": "W&B offline", "disabled": "Local report only"}
type TrackingMode = Literal["offline", "disabled"]
type Snapshot = Callable[[Algorithm, int, int, int, list[list[float]]], None]


class EpisodeLogger:
    def __init__(self, run) -> None:
        self.run = run
        self.history: list[float] = []

    def log(self, row: dict[str, int | float]) -> None:
        if set(row) != {"episode", "episode_return", "goal_reached"}:
            raise ValueError("log_episode must send episode, episode_return, and goal_reached.")
        if row["episode"] != len(self.history) + 1:
            raise ValueError("Log each episode exactly once, in order starting at 1.")
        if row["goal_reached"] not in (0, 1):
            raise ValueError("goal_reached must be 1 for a delivery or 0 otherwise.")
        data = {name: float(value) for name, value in row.items()}
        if not np.isfinite(list(data.values())).all():
            raise ValueError("Log only finite numeric metrics.")
        self.run.log(data, step=int(row["episode"]))
        self.history.append(data["episode_return"])


class Trace(gym.Wrapper):
    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.frames = [self.frame(observation, "Start", 0)]
        return observation, info

    @staticmethod
    def frame(observation: int, action: str, reward: float) -> dict:
        return dict(state=int(observation), action=action, reward=float(reward))

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "actual_action" not in info:
            raise ValueError("DeliveryEnv.step must include info['actual_action'] on every step.")
        actual = int(info["actual_action"])
        if not 0 <= actual < len(ACTION_NAMES):
            raise ValueError("info['actual_action'] must be a direction from 0 to 3.")
        label = ACTION_NAMES[action]
        if actual != action:
            label += f" (slipped {ACTION_NAMES[actual].lower()})"
        self.frames.append(self.frame(observation, label, reward))
        return observation, reward, terminated, truncated, info


def one_run(env_factory, play_episode, log_episode, algorithm: Algorithm, seed: int, episodes: int,
            eval_seeds: tuple[int, ...], run, on_snapshot: Snapshot | None = None) -> dict:
    q = np.zeros((STATE_COUNT, len(ACTION_NAMES)))
    policy_rng = np.random.default_rng(seed)
    env = Trace(gym.wrappers.TimeLimit(env_factory(slip=SLIP), STEP_LIMIT))
    train_seeds = np.random.default_rng(seed + 100_000).integers(0, 2**31, size=episodes)
    logger = EpisodeLogger(run)
    milestones = {1, 2, 4, 8, 15, 25, episodes, *range(50, episodes, max(50, episodes // 14))}
    snapshots = [{"episode": 0, "q": q.tolist()}]
    replay_episodes = {0, episodes // 4, episodes // 2, episodes} if seed == SEEDS[0] else set()
    checkpoints = {0: q.copy()} if 0 in replay_episodes else {}

    def play(training: bool, seed: int, rng: np.random.Generator):
        return play_episode(env, q, algorithm, alpha=ALPHA, gamma=GAMMA, epsilon=EPSILON,
                            rng=rng, seed=int(seed), training=training)

    stage = "training setup"
    try:
        for index, episode_seed in enumerate(train_seeds, start=1):
            stage = f"training episode {index}/{episodes}"
            result = play(True, episode_seed, policy_rng)
            log_episode(logger, index, result)
            if len(logger.history) != index or logger.history[-1] != result.total_reward:
                raise ValueError("log_episode must record the return of the episode just completed.")
            if index in replay_episodes:
                checkpoints[index] = q.copy()
            if index in milestones:
                values = q.round(3).tolist()
                snapshots.append({"episode": index, "q": values})
                if on_snapshot is not None:
                    on_snapshot(algorithm, seed, index, episodes, values)

        evaluations, replays = [], []
        failures = set()
        for eval_seed in eval_seeds:
            stage = f"evaluation seed {eval_seed}"
            result = play(False, eval_seed, np.random.default_rng(eval_seed + 100_000))
            evaluations.append(result)
            if len(evaluations) == 1 or (result.outcome != "goal" and result.outcome not in failures):
                replays.append(dict(seed=eval_seed, outcome=result.outcome, frames=env.frames.copy()))
                if result.outcome != "goal":
                    failures.add(result.outcome)

        attempts = []
        if checkpoints:
            stage = "replay setup"
            replay_seed = eval_seeds[0]
            with Trace(gym.wrappers.TimeLimit(env_factory(slip=SLIP), STEP_LIMIT)) as replay_env:
                for episode, table in checkpoints.items():
                    stage = f"replay after training episode {episode}"
                    result = play_episode(replay_env, table, algorithm, alpha=ALPHA, gamma=GAMMA,
                                          epsilon=0.0, rng=np.random.default_rng(replay_seed + 100_000),
                                          seed=replay_seed, training=False)
                    attempts.append(dict(episode=episode, seed=replay_seed, outcome=result.outcome,
                                         total_reward=float(result.total_reward), frames=replay_env.frames.copy()))
        stage = "evaluation summary"
        overall = {
            "evaluation_success_rate": mean(result.outcome == "goal" for result in evaluations),
            "evaluation_hazard_rate": mean(result.outcome == "hazard" for result in evaluations),
            "evaluation_timeout_rate": mean(result.outcome == "limit" for result in evaluations),
            "evaluation_mean_return": mean(float(result.total_reward) for result in evaluations),
        }
        run.summary.update(overall)
        return dict(algorithm=algorithm, seed=seed, returns=logger.history,
                    stats=overall, snapshots=snapshots, replays=replays, attempts=attempts)
    except NotImplementedError:
        raise
    except Exception as error:
        raise ValueError(f"{algorithm}, seed {seed}, {stage}\n{type(error).__name__}: {error}") from error
    finally:
        env.close()


class TrackingError(RuntimeError):
    """The offline W&B run could not start."""


class LocalRun:
    def __init__(self) -> None:
        self.summary: dict[str, float] = {}

    def log(self, data: dict[str, float], *, step: int) -> None:
        # EpisodeLogger already retains the returns for the local HTML report.
        pass


def tracking_run(folder: Path, name: str, mode: TrackingMode, config: dict):
    if mode == "disabled":
        return nullcontext(LocalRun())

    try:
        import wandb

        return wandb.init(project="cmps402-rl", group=folder.name, name=name, config=config, dir=str(folder),
                          mode="offline", save_code=False,
                          settings=wandb.Settings(console="off", silent=True, disable_git=True))
    except Exception as error:
        raise TrackingError(f"{name}\n{type(error).__name__}: {error}") from error


def compare(output: Path, *, quick: bool, mode: TrackingMode, progress: Callable[[str], None],
            plans: dict[str, list[dict]] | None = None, shaping: list[dict] | None = None,
            on_snapshot: Snapshot | None = None) -> tuple[Path, list]:
    from submission.environment import DeliveryEnv
    from submission.training import log_episode, run_episode

    tracking_label = TRACKING_LABELS[mode]
    output.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    folder = Path(mkdtemp(prefix=f"{stamp}-", dir=output)).resolve()
    runs, stats = [], []
    seeds = SEEDS[:1] if quick else SEEDS
    episodes = 30 if quick else TRAINING_EPISODES
    eval_seeds = EVALUATION_SEEDS[:5] if quick else EVALUATION_SEEDS
    for algorithm in ALGORITHMS:
        for seed in seeds:
            name = f"{algorithm}-{seed}"
            progress(f"Running {name} ({episodes} training episodes).")
            config = {"algorithm": algorithm, "seed": seed, "episodes": episodes, "alpha": ALPHA,
                      "gamma": GAMMA, "epsilon": EPSILON, "slip": SLIP, "step_limit": STEP_LIMIT,
                      "evaluation_seeds": list(eval_seeds)}
            with tracking_run(folder, name, mode, config) as tracker:
                if mode != "disabled":
                    tracker.define_metric("episode")
                    tracker.define_metric("episode_return", step_metric="episode")
                    tracker.define_metric("goal_reached", step_metric="episode")
                result = one_run(DeliveryEnv, run_episode, log_episode, algorithm, seed, episodes,
                                 eval_seeds, tracker, on_snapshot)
                runs.append(result)
                stats.append((algorithm, seed, result["stats"]))
    report = folder / "report.html"
    write_report(report, runs=runs, episodes=episodes, count=len(eval_seeds),
                 tracking=tracking_label, quick=quick, plans=plans, shaping=shaping)
    return report, stats
