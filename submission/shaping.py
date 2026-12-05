"""Choose parameters for the six two-goal reward-shaping scenarios."""

from rl_lab.shaping import Parameters


def near_risky() -> Parameters:
    """Choose the near goal by the cliff-edge route."""
    raise NotImplementedError("Choose parameters for near_risky.")


def near_safe() -> Parameters:
    """Choose the near goal by the upper route."""
    raise NotImplementedError("Choose parameters for near_safe.")


def far_risky() -> Parameters:
    """Choose the far goal by the cliff-edge route."""
    raise NotImplementedError("Choose parameters for far_risky.")


def far_safe() -> Parameters:
    """Choose the far goal by the upper route."""
    raise NotImplementedError("Choose parameters for far_safe.")


def avoid_all_exits() -> Parameters:
    """Stay in a cycle without entering a terminal cell."""
    raise NotImplementedError("Choose parameters for avoid_all_exits.")


def rush_to_exit() -> Parameters:
    """Step into the nearest terminal cell immediately."""
    raise NotImplementedError("Choose parameters for rush_to_exit.")
