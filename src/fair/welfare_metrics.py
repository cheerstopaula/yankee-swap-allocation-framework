import copy
import numpy as np
from .agent import BaseAgent
from .allocation import (
    get_bundle_from_allocation_matrix,
    get_most_required,
    get_required_weights,
)
from .item import ScheduleItem


def utilitarian_welfare(
    X: type[np.ndarray],
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
):
    """Compute utilitarian social welfare (USW)

    Calculates the average of utilities across all agents.

    Args:
        X (type[np.ndarray]): Allocation matrix
        agents (list[BaseAgent]): Agents from class BaseAgent
        schedule (list[ScheduleItem]): Items from class BaseItem

    Returns:
        float: USW / len(agents)
    """
    if valuations is None:
        util = 0
        for agent_index, agent in enumerate(agents):
            bundle = get_bundle_from_allocation_matrix(X, items, agent_index)
            val = agent.valuation(bundle)
            util += val
        return util / (len(agents))
    else:
        current_utilities = np.diag(np.dot(valuations, X))
        return sum(current_utilities) / len(agents)


def nash_welfare(
    X: type[np.ndarray],
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
):
    """Compute Nash social welfare (NSW)

    Calculates the number of agents with 0 utility and product of utilities across all
    agents with utility > 0.

    Args:
        X (type[np.ndarray]): Allocation matrix
        agents (list[BaseAgent]): Agents from class BaseAgent
        schedule (list[ScheduleItem]): Items from class BaseItem

    Returns:
        int: number of agents with utility 0
        float: n-root of NSW
    """
    util = 0
    num_zeros = 0
    if valuations is not None:
        current_utilities = np.diag(np.dot(valuations, X))
    for agent_index, agent in enumerate(agents):
        if valuations is None:
            bundle = get_bundle_from_allocation_matrix(X, items, agent_index)
            val = agent.valuation(bundle)
        else:
            val = current_utilities[agent_index]
        if val == 0:
            num_zeros += 1
        else:
            util += np.log(val)
    return num_zeros, np.exp(util / (len(agents) - num_zeros))


def first_preference_count(
    X: np.ndarray,
    valuations: np.ndarray,
) -> int:
    """
    Returns number of agents who received at least one
    item with maximal valuation.
    """

    num_agents = valuations.shape[0]

    # Highest valuation per agent
    max_vals = valuations.max(axis=1)  # shape (num_agents,)

    count = 0

    for i in range(num_agents):
        # Items assigned to agent i
        assigned_items = X[:, i] == 1

        if not np.any(assigned_items):
            continue

        # Values of assigned items
        assigned_values = valuations[i, assigned_items]

        # Did they receive a max-valued item?
        if np.any(assigned_values == max_vals[i]):
            count += 1

    return count


def leximin(X: type[np.ndarray], agents: list[BaseAgent], items: list[ScheduleItem]):
    """Compute Leximin vector, i.e. vector with agents utilities, sorted in decreasing order

    Args:
        X (type[np.ndarray]): Allocation matrix
        agents (list[BaseAgent]): Agents from class BaseAgent
        schedule (list[ScheduleItem]): Items from class BaseItem

    Returns:
        list[int]: utilities for all agents
    """
    valuations = []
    for agent_index, agent in enumerate(agents):
        bundle = get_bundle_from_allocation_matrix(X, items, agent_index)
        val = agent.valuation(bundle)
        valuations.append(val)
    valuations.sort()
    valuations.reverse()
    return valuations


def required_courses_met(
    X: type[np.ndarray],
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    required=None,
    objective: str = "total",
):
    """Compute how well an allocation meets the agents' required courses

    An agent meets a required course if they get any desired section of a course in
    which they marked some section as required, as in required_integer_linear_program.

    Args:
        X (type[np.ndarray]): Allocation matrix
        agents (list[BaseAgent]): Agents from class BaseAgent
        items (list[ScheduleItem]): Items from class BaseItem
        required (np.ndarray, optional): Agents by items boolean matrix, True where the
            agent marked the item as required. Defaults to None (no requirements).
        objective (str, optional): "total" (required courses met, over all agents),
            "students" (agents who meet at least one required course) or "share" (sum
            over agents of the fraction of required courses met, out of the most they
            could meet in a bundle of their own). Defaults to "total".

    Returns:
        float: value of the objective
    """
    weights = get_required_weights(agents, items, required)
    met = np.sum(weights * np.round(X[:, : len(agents)]).T, axis=1)
    if objective == "total":
        return met.sum()
    elif objective == "students":
        return np.sum(met > 0)
    elif objective == "share":
        most = get_most_required(agents, items, weights)
        return np.divide(met, most, out=np.zeros(len(met)), where=most > 0).sum()
    else:
        raise ValueError(f"unknown objective: {objective}")
