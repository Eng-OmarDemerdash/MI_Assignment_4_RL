# CMPS402 Assignment 4: Reinforcement Learning

Plan and train a delivery robot. First use a supplied maze model to calculate a policy. Then change the rewards and dynamics, build the Gymnasium environment, and compare SARSA and Q-learning.

| Item       | Details                                                          |
| ---------- | ---------------------------------------------------------------- |
| Work       | Individually or in pairs                                         |
| Marks      | 7 per student, plus up to 1.5 optional bonus marks               |
| Submission | One ZIP with source files and W&B results per individual or pair |
| Deadline   | **Saturday 12 December 2026 at 11:59 PM**                  |

**Plagiarism and cheating are prohibited.** You may use AI tools while developing your submission, including the bonus. Each student is responsible for the submitted work and must explain and apply it independently in discussion.

## 1. Get started

Extract the student ZIP and open a terminal in the folder containing **app.py** and **pyproject.toml**. If you need uv, see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/). On Windows with WinGet, run `winget install --id=astral-sh.uv -e`, then reopen the terminal.

```text
uv sync --locked
uv run --locked app.py
```

The core lab uses **Python 3.14** and runs on CPU. Use Up/Down and Enter in the app, or add `--plain-menu` for numbered input. Open **Guide > Interactive walkthrough** for worked routes and the shaping sandbox. **Experiments** generates reports from your code. Hover over a starter function or use your editor's signature help to read its parameter descriptions.

| What you want to do                      | Command                                                   |
| ---------------------------------------- | --------------------------------------------------------- |
| Open the walkthrough                     | `uv run --locked app.py walkthrough`                    |
| Run all public checks                    | `uv run --locked app.py check`                          |
| Check one scenario                       | `uv run --locked app.py check --case shape-near-safe`   |
| Compute your planning and shaping report | `uv run --locked app.py plan`                           |
| Try a short run without W&B              | `uv run --locked app.py compare --quick --local-report` |
| Run the full comparison                  | `uv run --locked app.py compare`                        |
| Run without the live heatmap             | `uv run --locked app.py compare --no-watch`             |
| Open the latest comparison report        | `uv run --locked app.py report`                         |
| Build the submission ZIP                 | `uv run --locked app.py submit`                         |

**NOT IMPLEMENTED** means a function still needs code. **WRONG ANSWER** shows an expected behavior that did not match. **RUNTIME ERROR** shows a Python exception. **TIME LIMIT** means the check did not finish. You can re-run all checks, re-run failures, or choose one.

## 2. Solve the maze model

Implement the value-iteration functions covered in lecture in **submission/planning.py**. The supplied `FiniteModel` exposes state and action IDs and the possible outcomes of each action. Hover over `model.transitions` in your editor for the four fields in each outcome.

| Function                  | Required result                                                                                                                                            |
| ------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `action_values`         | One expected return per action, in action order. A terminal input state has zero action values.                                                            |
| `value_iteration_sweep` | The values and greedy policy after one synchronous sweep, plus the largest absolute change. Leave the input values intact.                                 |
| `value_iteration`       | Values, policy, and completed sweep count. The initial values are zero and the initial policy has no actions. Stop on convergence or at the iteration cap. |

Use the lowest action ID on a policy tie. Terminal cells and walls have value 0 and policy `None`. A sweep meets the tolerance when its largest change is at most `tolerance`. A cap of zero returns the initial result.

Run **Experiments > Planning and shaping** to inspect your policy at 2% and 30% slip. Compare the action at S across the two settings.

## 3. Shape the reward and policy

In **submission/shaping.py**, choose settings that produce the six requested routes. Each function returns a dictionary with three numeric settings. Use `slip` from 0 to 1, `gamma` from 0 to 0.99, and `step_reward` from -10 to 10. The step reward applies to moves that end in nonterminal cells. The destinations keep their fixed rewards.

```text
          0 1 2 3 4
Row 0     . . . . .
Row 1     . # . . .
Row 2     . # g # G
Row 3     S . . . .
Row 4     X X X X X
```

**g** is the near goal (+1), **G** is the far goal (+10), and **X** is a terminal cliff (-10). The cliff route passes through row 3, column 1 without visiting row 0. The upper route visits row 0 and avoids row 3, column 1.

| Function              | Intended route                                     |
| --------------------- | -------------------------------------------------- |
| `near_risky()`      | Reach g by the cliff route.                        |
| `near_safe()`       | Reach g by the upper route.                        |
| `far_risky()`       | Reach G by the cliff route.                        |
| `far_safe()`        | Reach G by the upper route.                        |
| `avoid_all_exits()` | Revisit a state before reaching any terminal cell. |
| `rush_to_exit()`    | Enter the cliff directly from S.                   |

Use **Shaping sandbox** in the walkthrough to try settings. **Experiments > Planning and shaping** shows the results of the settings you submitted to your program. Routes follow intended actions and end at a terminal cell or the first repeated state. For discussion, pick two settings and explain what changed.

## 4. Build the Gymnasium environment

Edit **submission/environment.py**. This uses the **delivery** maze from Part 2. Its cells, rewards, and action order are in **rl_lab/contracts.py**.

```text
          0 1 2 3 4 5 6
Row 0     . . # . . . .
Row 1     . . . . . . .
Row 2     S . . . . . G
Row 3     . X X X X . .
Row 4     . . . . . . .
```

| Part              | What to implement                                                                                                                                                                                                                                              |
| ----------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Spaces            | Use `Discrete(35)` for observations and `Discrete(4)` for actions. State ID is `row * 7 + column`. Action order is 0 Up, 1 Right, 2 Down, 3 Left.                                                                                                        |
| Reset             | Follow Gymnasium's seeded-reset contract and return `(14, {})`. Repeating a seed must reproduce transitions.                                                                                                                                                 |
| Movement          | Slip equally often in either perpendicular direction, with total probability `slip`. Walls and boundaries block movement.                                                                                                                                    |
| Ending and reward | Entering G terminates with +20. Entering X terminates with -25. Every other step costs -1, including a blocked move.                                                                                                                                           |
| Return and info   | Return `(state, reward, terminated, truncated, info)`. The base environment returns `False` for truncation. Record the executed direction in `info["actual_action"]` even if blocked. Use `"goal"`, `"hazard"`, or `None` for `info["outcome"]`. |

## 5. Train

Implement epsilon-greedy action selection and the Q-learning and SARSA updates from the Chapter 21 lecture slides in **submission/agents.py**. Use the supplied RNG for uniform exploration and greedy ties.

In **submission/training.py**, connect both agents to Gymnasium. A training run updates the shared Q-table in place. A greedy evaluation keeps it frozen. SARSA's next action must match the action used for its update. End the episode on either Gymnasium flag. Bootstrap at a time limit alone and treat true termination as terminal, including when both flags are set. [Gymnasium time limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)

Return `Episode(total_reward, steps, outcome)` with outcome `"goal"`, `"hazard"`, or `"limit"`. Log one row per training episode with `episode` (one-based), `episode_return` (undiscounted), and `goal_reached` (1 for a delivery, otherwise 0).

## 6. Compare

The public `comparison-workflow` check trains both agents briefly, evaluates them, and builds a local report. After the checks pass, run **Experiments > Run comparison**. Both agents train for **1,000 episodes per seed** on seeds 17, 41 and 73 with 2% slip, α = 0.08, γ = 0.95, and ε = 0.20. Each frozen policy is evaluated on the same 40 seeds. The app saves W&B files and a single HTML report with routes, planning sweeps, shaping results, learned policies, curves, and evaluation metrics.

The terminal heatmap updates as each agent trains. Red indicates negative values, cream is near zero, and green indicates positive values. In the report, open **Training results > Watch training attempts**. Pick an agent and drag **Training episode** to see its route at that checkpoint. Press **Play** to watch from the start, or drag **Replay step** to inspect a move. Both agents replay from the same starting seed. The evaluation summary uses all 40 evaluation seeds.

The comparison saves six local `.wandb` files without a W&B account. If W&B cannot start, use `compare --local-report` to troubleshoot. Run the full comparison with offline logging to generate the files for submission.

## 7. Assessment and submission

| Assessment                                                                                     |       Marks |
| ---------------------------------------------------------------------------------------------- | ----------: |
| Shared code. 0.5 each for planning, shaping, environment, agent updates, and the episode loop. |         2.5 |
| Shared experiment tracking and comparison                                                      |           1 |
| Individual explanation of implementation and results                                           |         1.5 |
| Individual application to a new case                                                           |           2 |
| **Total**                                                                                | **7** |

1. Keep your main Python files in **submission/**. In the app, choose **Submit > Enter member details**, then choose one or two students.
2. Re-run the public checks and complete a full W&B comparison. Choose **Submit > Build ZIP with W&B results**. The app includes the latest complete full report and its six `.wandb` files.
3. Check the ZIP in **output/submissions/**. It contains **submission/** and **results/**, plus **bonus_submission/** if you attempted the bonus. Upload one ZIP to Google Classroom.

## 8. Optional bonus: LunarLander DQN

Build a DQN for Gymnasium's discrete **LunarLander-v3**. Use **PyTorch** for the action-value network and training, **Gymnasium** for interaction and recordings, and **Weights & Biases** for tracking. Include experience replay and a target network. You may use AI assistance and work locally, on Kaggle, or in another notebook runtime.

For local setup, use a separate Python 3.12 or 3.13 environment with `gymnasium[box2d]`, `torch`, `wandb`, `matplotlib`, and `moviepy`. Add Jupyter for a notebook. [LunarLander](https://gymnasium.farama.org/environments/box2d/lunar_lander/) · [PyTorch setup](https://pytorch.org/get-started/locally/) · [Gymnasium recording](https://gymnasium.farama.org/introduction/record_agent/)

### Starting configuration and tuning

- Two 128-unit ReLU hidden layers, Adam at `5e-4`, Huber loss, and discount `0.99`.
- Replay capacity `50,000` and batches of `64`. Update every four environment steps once replay holds at least `128` transitions. Soft-update the target network with `tau = 0.02` after each optimizer update.
- Start epsilon at `1.0` and decay it exponentially toward `0.05` with a `12,000`-step decay constant.
- Train for `60,000` environment steps with a `450`-step cap per episode.

One completed run is enough for full credit. For an optional tuning experiment, try a `24,000`-step epsilon decay constant. Keep the training seed, step budget, and other settings fixed. Compare the two policies on the same validation seeds and reserve separate held-out seeds for the final evaluation.

Evaluate the final greedy policy and a uniform-random policy on the same 10 or more held-out seeds with identical environment settings. Record the seeds and both mean returns in W&B. Use `wandb.init(mode="offline")` to save the run locally.

### Submit your run

Put these files in **bonus_submission/** before building your ZIP. The main results and bonus files together can total up to 100 MiB.

| Deliverable                    | What to include                                                                                                     |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------- |
| Python source or notebook      | Your training and evaluation code, including how you recorded the attempts.                                         |
| W&B run file                   | At least one local `.wandb` file with episode returns, epsilon, and the run configuration.                        |
| `training-return.png`        | Plot the tracked episode returns and mark the early and late checkpoints. Label the window if you smooth the curve. |
| `early.mp4` and `late.mp4` | Two greedy attempts using different checkpoints on the same held-out seed.                                          |

### Individual discussion: 1.5 marks

Bring your graph, clips, and both evaluation means. Completing training and evaluation and producing the submitted results earns **0.5 mark**. Each discussion topic is worth **0.25 mark**.

1. Work through a DQN target for a new transition and explain what changes if it terminates.
2. Explain what goes into experience replay and how the online and target networks are updated.
3. Explain why you used matched held-out seeds and what the two clips and the full evaluation each show.
4. Interpret a point in your graph or a moment in a clip. Propose one change and a test that would tell you if it helped.

We assess your understanding and evaluation method at any achieved return or landing rate.
