"""Choose parameters for the six two-goal reward-shaping scenarios."""

from rl_lab.shaping import Parameters

"""
slip	
- How likely a move goes sideways. 
- High slip makes walking beside the cliff dangerous.	
- Range 0 to 1
gamma  
- How much future rewards count. 
- Low gamma makes far-away rewards (the +10 goal) nearly worthless.	
- Range: 0 to 0.99

step_reward	
- The reward for every move that ends in a non-terminal cell. 
- Negative punishes wandering; positive rewards it.	
- Range: -10 to 10

"""


def near_risky() -> Parameters:
    """
    Choose the near goal by the cliff-edge route.
        Slip (0.01): Very low, so walking beside the cliff is almost free and the short route wins.
        Gamma (0.25): Low, so the far +10 shrinks below the near +1 and the agent picks g.
        Step reward (-0.04): Slightly negative, so the agent finishes instead of wandering.
    """
    return {"slip": 0.01, "gamma": 0.25, "step_reward": -0.04}


def near_safe() -> Parameters:
    """
    Choose the near goal by the upper route.
        Slip (0.34): High enough that walking beside the cliff is risky, so the upper route wins.
        Gamma (0.35): Low, so the far +10 shrinks below the near +1 and the agent picks g.
        Step reward (-0.04): Slightly negative, so the agent finishes instead of wandering.

    """
    return {"slip": 0.34, "gamma": 0.35, "step_reward": -0.04}


def far_risky() -> Parameters:
    """
    Choose the far goal by the cliff-edge route.
        Slip (~0.06): Low, so walking beside the cliff is cheap and the short route wins.
        Gamma (~0.9): High, so the far +10 still beats the near +1.
        Step reward (small negative): Pushes toward finishing quickly, but not so much that G stops being worth the trip.
    """
    return {"slip": 0.06, "gamma": 0.9, "step_reward": -0.04}


def far_safe() -> Parameters:
    """
    Choose the far goal by the upper route.
        Slip (0.25): High enough that walking along row 3 beside the cliff is risky, so the agent takes the upper route.
        Gamma (0.9): High, so the far +10 stays valuable after discounting and beats the near +1.
        Step reward (-0.04): Slightly negative, so the agent doesn't wander and prefers shorter paths, but not so negative that the long trip to G stops being worth it.

    """
    return {"slip": 0.25, "gamma": 0.9, "step_reward": -0.04}


def avoid_all_exits() -> Parameters:
    """
    Stay in a cycle without entering a terminal cell.
        Slip (0.8): It barely matters, because the high step reward outweighs everything else.
        Gamma (0.3): Not 0, because at 0 the +10 goal ties with a normal move and the agent might take it.
        Step reward (10): Staying alive pays more than reaching the goal, so the agent loops forever.
    """
    return {"slip": 0.1, "gamma": 0.3, "step_reward": 10}


def rush_to_exit() -> Parameters:
    """
    Step into the nearest terminal cell immediately.
        Slip (0.2): Slip is low enough that moving Down from S reliably enters the cliff, so the exit is easy to reach.
        Gamma (0.2): Gamma is not 0, because at 0 every action at S would tie and the agent would take the lowest ID, which is Up. A small positive gamma breaks the tie.
        Step reward (-10): The step reward is very negative, so every move that keeps the agent alive is painful and it prefers to end the suffering as soon as possible.
    """
    return {"slip": 0.2, "gamma": 0.2, "step_reward": -10}
