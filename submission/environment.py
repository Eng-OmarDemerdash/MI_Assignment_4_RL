"""Implement the delivery grid using Gymnasium's Env API."""

from typing import Any

import gymnasium as gym

from rl_lab.contracts import SLIP, STATE_COUNT, MOVES, START, MAP, COLS, REWARDS, STEP_REWARD


class DeliveryEnv(gym.Env[int, int]):
    """One discrete state per grid cell and four movement actions."""

    def __init__(self, slip: float = SLIP) -> None:
        """Set up the Gymnasium spaces for the delivery maze.

        Args:
            slip: Probability that a move executes in a perpendicular direction.
        """
        super().__init__() # initialize parent Gymnasium env
        
        if not 0 <= slip <= 1:
            raise ValueError("slip must be between 0 and 1.")
        self.slip = slip
        
        self.observation_space = gym.spaces.Discrete(STATE_COUNT) # define number of states on state space (35 states, 0-34)
        self.action_space = gym.spaces.Discrete(len(MOVES))       # define actions (up, down,right, left)


    def reset(self, *, seed: int | None = None,
              options: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """Return (start observation, info) for a new episode.

        Args:
            seed: Gymnasium RNG seed for reproducible transitions. None keeps the current RNG.
            options: Optional reset settings from Gymnasium callers. This maze has none.
        """
        
        super().reset(seed=seed) # initialize gymnasium's random number generator
                                 # if we use the same seed and repeat the same actions, we get the same random moves
        self.state = START # return report to start
        return self.state, {}


    def step(self, action: int) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Return (next observation, reward, terminated, truncated, info).

        Args:
            action: Intended direction ID. Up=0, Right=1, Down=2, Left=3.

        The info fields describe the executed direction and the outcome.
        """
        # 1) determine actual action (slip)
        # get perpendiculars of intended action
        if action == 0 or action == 2:
            perpendicular = (1, 3)
        else:
            perpendicular = (0, 2)

        random_value = self.np_random.random() # generate a random num from 0 to 1

        # here we choose move that is actual going to be executed
        # slip is divided equally between two perpendiculars of intended action
        # depedning on slip we have three ranges:
        #     perpendicular[0]            perpendicular[1]                        intended action
        # 0 <------------------> slip/2 <------------------> slip <-----------------------------------------> 1
        # here i follow order of actions so if perpen = (1,3) first range always chooses 1 (perpedicular[0])
        # however it flipped this wont make a difference if perpen = (3,1) as both perpen have same probabilites, just change in sequence of movements
        if random_value < self.slip / 2: # (0 < x < slip/2)
            actual_action = perpendicular[0]
        elif random_value < self.slip:   # (slip/2 < x < slip)
            actual_action = perpendicular[1]
        else:                            # (x > slip)
            actual_action = int(action)

        # 2) current state to row, column (state = 7 * row + column)
        # COLS is 7 which is number of cols in env
        row = self.state // COLS
        col = self.state % COLS

        # 3) find new position
        # MOVES: contains change in ROW and COL depending on action (d_row and d_col)
        dr, dc = MOVES[actual_action]
        new_row = row + dr
        new_col = col + dc

        # 4) check boundaries and walls
        if (0 <= new_row < len(MAP) and
                0 <= new_col < COLS and
                MAP[new_row][new_col] != "#"):

            self.state = new_row * COLS + new_col

        # 5) Calculate reward and check termination
        cell = MAP[self.state // COLS][self.state % COLS]
        # why not use (new_row, new_col): bec robot may hit a wall hence state not changing hence using wrong state)

        reward = float(STEP_REWARD)
        terminated = False
        outcome = None

        if cell == "G":
            reward = float(REWARDS["G"])
            terminated = True
            outcome = "goal"

        elif cell == "X":
            reward = float(REWARDS["X"])
            terminated = True
            outcome = "hazard"


        info = {
            "actual_action": actual_action,
            "outcome": outcome
        }
        return self.state, reward, terminated, False, info
