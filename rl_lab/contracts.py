"""Shared constants and data types for the tabular delivery lab."""

from dataclasses import dataclass
from typing import Literal

MAP = ("..#....", ".......", "S.....G", ".XXXX..", ".......")
ROWS, COLS = len(MAP), len(MAP[0])
STATE_COUNT = ROWS * COLS
START = 2 * COLS
MOVES = ((-1, 0), (0, 1), (1, 0), (0, -1))
ACTION_NAMES = ("Up", "Right", "Down", "Left")
REWARDS = {"G": 20, "X": -25}
STEP_REWARD = -1
SLIP = 0.02
STEP_LIMIT = 60
SHAPING_MAP = (".....", ".#...", ".#g#G", "S....", "XXXXX")
SHAPING_REWARDS = {"g": 1, "G": 10, "X": -10}
SHAPING_START = 15

type Algorithm = Literal["q-learning", "sarsa"]
type Outcome = Literal["goal", "hazard", "limit"]
ALGORITHMS: tuple[Algorithm, ...] = ("q-learning", "sarsa")
SEEDS = (17, 41, 73)
EVALUATION_SEEDS = tuple(range(8100, 8140))
TRAINING_EPISODES = 1000
ALPHA, GAMMA, EPSILON = 0.08, 0.95, 0.20


@dataclass(frozen=True)
class Episode:
    """Total reward, number of steps, and outcome of one episode."""

    total_reward: float
    steps: int
    outcome: Outcome
