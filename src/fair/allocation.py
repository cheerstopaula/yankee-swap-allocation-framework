import copy
import time
from collections import defaultdict

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy

from .agent import BaseAgent
from .item import ScheduleItem
from .market import (
    candidate_bundles,
    envy_pairs,
    order_pairs,
    select_candidates,
)
from .optimization import StudentAllocationProgram, StudentProblem, student_constraints

"""Initializations functions"""


def initialize_allocation_matrix(items: list[ScheduleItem], agents: list[BaseAgent]):
    """Initialize allocation matrix.

    Initially, no items are allocated, matrix X is all zeros, except for last column, which displays
    course capacities.

    Args:
        items (list[ScheduleItem]): Items from class BaseItem
        agents (list[BaseAgent]): Agents from class BaseAgent

    Returns:
        X: len(items) x (len(agents)+1) numpy array
    """
    n = len(agents)
    m = len(items)
    X = np.zeros([m, n + 1], dtype=int)
    for i in range(m):
        X[i][n] = items[i].capacity
    return X


def initialize_exchange_graph(items: list[ScheduleItem]):
    """Generate exchange graph.

    There is one node for every item and a sink node 't' representing the pile of unnasigned items.
    Initially, there are no edges between items, and an edge from every item node to node 't'.
    Disclaimer: The previous assumes that every item has capacity > 0

    Args:
        N (int): number of items

    Returns:
        nx.graph: networkx graph object
    """
    exchange_graph = nx.DiGraph()
    exchange_graph.add_node("t")
    for i, item in enumerate(items):
        exchange_graph.add_node(i)
        if item.capacity > 0:
            exchange_graph.add_edge(i, "t", weight=1)
    return exchange_graph


"""Helper functions"""


def get_bundle_from_allocation_matrix(
    X: type[np.ndarray], items: list[ScheduleItem], agent_index: int
):
    """Get list of agent's current bundle

    Get list of all items currently owned by a certain agent (bundle), given the current allocation

    Args:
        X (type[np.ndarray]): Allocation matrix
        items (list[ScheduleItem]): List of items from class BaseItem
        agent_index (int): index of the agent for which we want to get the current bundle
    Returns:
        list[ScheduleItem]: List of items from the BaseItem class currently owned by the agent
    """
    bundle0 = []
    items_list = X[:, agent_index]
    for i in range(len(items_list)):
        if int(items_list[i]) == 1:
            bundle0.append(items[i])
    return bundle0


def get_bundle_indexes_from_allocation_matrix(X: type[np.ndarray], agent_index: int):
    """Get list of agent's current bundle's indices.

    Get list of indices of all items currently owned by a certain agent (bundle), given the current allocation

    Args:
        X (type[np.ndarray]): Allocation matrix
        agent_index (int): index of the agent for which we want to get the current bundle
    Returns:
        list[int]: List of indices of the items from the BaseItem class currently owned by the agent
    """
    bundle_indexes = []
    items_list = X[:, agent_index]
    for i in range(len(items_list)):
        if int(items_list[i]) == 1:
            bundle_indexes.append(i)
    return bundle_indexes


def get_gain_function(
    agent,
    agent_idx,
    bundle,
    criteria: str,
    weights: list[float],
):
    """
    Get agent's current gain function value.

    Get gain function for a certain agent from the current allocation, according to the gain function criteria and agent assigned weight.
    This function is used to update the gain function for the agent that just played, to keep track of priority agents.

    Args:
        X (type[np.ndarray]): allocation matrix
        agents (list[BaseAgent]): Agents from class BaseAgent
        items (list[ScheduleItem]): Items from class BaseItem
        agent_picked (int): index of the agent that just played
        criteria (str): general yankee swap criteria
        weights (list[float]): list of weights assigned to the agents, if any

    Returns:
        float: updated gain fucntion for the agent that just played
    """
    val = agent.valuation(bundle)
    if criteria == "LorenzDominance":
        return -val
    w_i = weights[agent_idx]
    if criteria == "WeightedLeximin":
        return -val / w_i
    if criteria == "WeightedNash":
        if val == 0:
            return float("inf")
        else:
            return (1 + 1 / val) ** w_i
    if criteria == "WeightedHarmonic":
        return w_i / (val + 1)


def get_required_weights(
    agents: list[BaseAgent], items: list[ScheduleItem], required=None
):
    """Indicator of the desired sections of each agent's required courses

    A course is required for an agent if they marked some section of it as required.
    Agents get at most one section per course, so the weighted sum of a bundle counts
    the required courses it meets.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        required (np.ndarray, optional): Agents by items boolean matrix, True where the
            agent marked the item as required. Defaults to None (no requirements).

    Returns:
        np.ndarray: Agents by items matrix, 1 on the desired sections of required courses
    """
    weights = np.zeros((len(agents), len(items)))
    if required is not None:
        for i, agent in enumerate(agents):
            courses = {items[j].value(agent.course) for j in np.nonzero(required[i])[0]}
            for j in agent.get_desired_items_indexes(items):
                if items[j].value(agent.course) in courses:
                    weights[i, j] = 1
    return weights


def get_most_value(
    agents: list[BaseAgent], items: list[ScheduleItem], weights: type[np.ndarray]
):
    """Most value each agent could get in a bundle of their own, for integer weights

    Considers the agent's schedule constraints and course limit, and sections with no
    seats, but not the other agents. With the weights of get_required_weights, this is
    the most required courses each agent could meet.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        weights (np.ndarray): Agents by items matrix of integer weights

    Returns:
        np.ndarray: Most value of each agent
    """
    capacities = np.array([item.capacity for item in items])
    most = np.zeros(len(agents), dtype=int)
    for i, (A, b) in enumerate(student_constraints(agents)):
        if weights[i].any():
            problem = StudentProblem(weights[i], A, b, capacities > 0)
            most[i] = round(weights[i] @ problem.demand(np.zeros(len(items)), 1))
    return most


def update_allocation(
    X: type[np.ndarray],
    exchange_graph: type[nx.Graph],
    edge_matrix: list[list],
    edges: list[list],
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    path_og: list[int],
    agent_picked: int,
    desired_item_indexes,
    bundles,
    bundle_items,
):
    """Udate allocation matrix, edge matrix, and exchange graph.

    Execute the transfer path found, updating the allocation of items and edge matrix accordingly.
    Edge matrix is a list of lists containing the indices of agents responsible for each edge on the exchange graph
    This function is for the edge_matrix version of yankee swap

    Args:
        X (type[np.ndarray]): allocation matrix
        exchange_graph (type[nx.Graph]): exchange graph
        edge_matrix (list[list]): edge matrix
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        path_og (list[int]): shortest path, list of items indices
        agent_picked (int): index of the agent currently playing

    Returns:
        X (type[np.ndarray]): updated allocation matrix
        exchange_graph (type[nx.Graph]): updated exchange graph
        edge_matrix (list[list]): updated edge matrix
        agents_involved (list[int]): indices of the agents involved in the transfer path
    """
    path = list(path_og[1:-1])
    last_item = path[-1]
    agents_involved = [agent_picked]
    X[last_item, len(agents)] -= 1
    while len(path) > 0:
        last_item = path.pop(len(path) - 1)
        if len(path) > 0:
            next_to_last_item = path[-1]
            current_agent = edge_matrix[next_to_last_item][last_item][0]
            agents_involved.append(current_agent)
            X[last_item, current_agent] = 1
            X[next_to_last_item, current_agent] = 0
            bundles[current_agent].add(last_item)
            bundles[current_agent].remove(next_to_last_item)
            bundle_items[current_agent].add(items[last_item])
            bundle_items[current_agent].remove(items[next_to_last_item])
            for item_index in desired_item_indexes[current_agent]:
                if current_agent in edge_matrix[next_to_last_item][item_index]:
                    edge_matrix[next_to_last_item][item_index].remove(current_agent)
                    if (
                        len(edge_matrix[next_to_last_item][item_index]) == 0
                        and edges[next_to_last_item][item_index]
                    ):
                        exchange_graph.remove_edge(next_to_last_item, item_index)
                        edges[next_to_last_item][item_index] = False
        else:
            X[last_item, agent_picked] = 1
            bundles[agent_picked].add(last_item)
            bundle_items[agent_picked].add(items[last_item])
    return X, exchange_graph, edge_matrix, edges, agents_involved, bundles, bundle_items


def find_shortest_path(G: type[nx.Graph], start: str, end: str, weight=None):
    """Find shortest path on exchange graph.

    Find and return shortest path from start to end nodes on graph G. Return False if there is no path

    Args:
        G (type[nx.Graph]): exchange graph
        start (str): start node
        end (str): target node

    Returns:
        list[int]: list of nodes (item indices) on the shortest path
        of False: if there is no such path
    """
    try:
        if weight is None:
            # unweighted BFS (FASTEST case)
            return nx.shortest_path(G, source=start, target=end)

        # weighted case: direct Dijkstra (faster than wrapper)
        _, path = nx.single_source_dijkstra(G, source=start, target=end, weight=weight)
        return path

    except nx.NetworkXNoPath:
        return False


def add_agent_to_exchange_graph(
    agent,
    agent_picked: int,
    bundle,
    exchange_graph: type[nx.Graph],
    items: list[ScheduleItem],
    valuations,
    desired_item_indexes,
):
    """Add picked agent to the exchange graph.

    Create node representing the agent currently playing, add edges from the node to items that would increase their utility

    Args:
        X (type[np.ndarray]): allocation matrix
        exchange_graph (type[nx.Graph]): exchange graph
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        agent_picked (int): index of the agent currently playing

    Returns:
        exchange_graph (type[nx.Graph]): Updated exchange graph
    """
    exchange_graph.add_node("s")
    agent_desired_items = desired_item_indexes[agent_picked]
    for i in agent_desired_items:
        g = items[i]
        if agent.marginal_contribution(bundle, g) == 1:
            if valuations is None:
                exchange_graph.add_edge("s", i, weight=1)
            else:
                exchange_graph.add_edge(
                    "s", i, weight=(8 - valuations[agent_picked, i]) * len(items)
                )
    return exchange_graph


def update_exchange_graph(
    X: type[np.ndarray],
    exchange_graph: type[nx.Graph],
    edge_matrix: list[list],
    edges: list[list],
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    path: list[int],
    agents_involved: list[int],
    valuations,
    desired_item_indexes,
    bundles,
    bundle_items,
):
    """Update the exchange graph and edge matrix after the transfers made.

    Given the updated allocation, path found and list of involved agents in the transfer path, update the exchange graph and edge matrix.
    This function is for the edge_matrix version of yankee swap (general_yankee_swap_E)

    Args:
        X (type[np.ndarray]): allocation matrix
        exchange_graph (type[nx.Graph]): exchange graph
        edge_matrix (list[list]): edge matrix
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        path_og (list[int]): shortest path, list of items indices
        agents_involved (list[int]): list of the indices of the agents invovled in the transfer path

    Returns:
        exchange_graph (type[nx.Graph]): updated exchange graph
        edge_matrix (list[list]): updated edge matrix
    """
    path = path[1:-1]
    last_item = path[-1]
    if X[last_item, len(agents)] == 0:
        exchange_graph.remove_edge(last_item, "t")
    for agent_index in agents_involved:
        agent = agents[agent_index]
        agent_bundle = bundles[agent_index]
        agent_bundle_items = bundle_items[agent_index]
        agent_desired_items = desired_item_indexes[agent_index]
        Axs = agent.compute_bundle_Axs(agent_bundle_items)
        for item1_idx in agent_bundle:
            item1 = items[item1_idx]
            Axs_base = agent.Axs_minus_item(Axs, item1)
            for item2_idx in agent_desired_items:
                if item1_idx == item2_idx:
                    continue
                item2 = items[item2_idx]
                if item2_idx in agent_bundle:
                    # item2 is already owned — swap impossible, remove stale edge
                    if (
                        edges[item1_idx][item2_idx]
                        and agent_index in edge_matrix[item1_idx][item2_idx]
                    ):
                        edge_matrix[item1_idx][item2_idx].remove(agent_index)
                        if len(edge_matrix[item1_idx][item2_idx]) == 0:
                            exchange_graph.remove_edge(item1_idx, item2_idx)
                            edges[item1_idx][item2_idx] = False
                else:
                    can_swap = agent.feasible_swap(Axs_base, item2)
                    if (
                        edges[item1_idx][item2_idx]
                        and agent_index in edge_matrix[item1_idx][item2_idx]
                    ):
                        if not can_swap:
                            edge_matrix[item1_idx][item2_idx].remove(agent_index)
                            if len(edge_matrix[item1_idx][item2_idx]) == 0:
                                exchange_graph.remove_edge(item1_idx, item2_idx)
                                edges[item1_idx][item2_idx] = False
                    else:
                        if can_swap:
                            if valuations is None or (
                                valuations[agent_index, item1_idx]
                                == valuations[agent_index, item2_idx]
                            ):
                                edge_matrix[item1_idx][item2_idx].append(agent_index)
                                exchange_graph.add_edge(item1_idx, item2_idx, weight=1)
                                edges[item1_idx][item2_idx] = True
    return exchange_graph, edge_matrix, edges


def deferred_acceptance(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    X: type[np.ndarray],
    desired_item_indexes: list[list[int]],
    valuations=None,
    required=None,
):
    """Single iteration of iterative_deferred_acceptance: student-proposing Gale-Shapley

    Each student ranks the items they can still add to their current bundle in X
    (desired items with seats left and positive marginal contribution), ties broken by item index.
    Each item ranks the students who marked it as required first, then students in the order of agents.
    Students propose down their rankings, and each item holds its highest-priority proposers up
    to its remaining seats, rejecting the rest.
    The matches are added to X and the remaining seats updated.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent, in priority order
        items (list[ScheduleItem]): List of items from class BaseItem
        X (type[np.ndarray]): Allocation matrix, updated in place
        desired_item_indexes (list[list[int]]): Indices of each agent's desired items
        valuations (np.ndarray, optional): Agents by items valuations. Defaults to None
            (binary valuations).
        required (np.ndarray, optional): Agents by items boolean matrix, True where the
            agent marked the item as required. Defaults to None (no requirements).

    Returns:
        tuple[np.ndarray, int]: Updated allocation matrix, and number of items assigned
        in this iteration
    """
    n = len(agents)
    rankings = []
    for i, agent in enumerate(agents):
        bundle = get_bundle_from_allocation_matrix(X, items, i)
        values = {}
        for item_idx in desired_item_indexes[i]:
            if X[item_idx, n] <= 0:
                continue
            value = agent.marginal_contribution(bundle, items[item_idx])
            if valuations is not None:
                value *= valuations[i, item_idx]
            if value > 0:
                values[item_idx] = value
        # stable sort: equal values stay in item index order
        rankings.append(sorted(values, key=lambda item_idx: -values[item_idx]))

    def priority(i, item_idx):  # lower is better, considering requirements
        return i - n * bool(required[i, item_idx]) if required is not None else i

    proposals = [0] * n  # next position in each student's ranking
    held = defaultdict(list)  # students each item holds
    free = list(range(n - 1, -1, -1))
    while free:
        i = free.pop()
        if proposals[i] == len(rankings[i]):
            continue
        item_idx = rankings[i][proposals[i]]
        proposals[i] += 1
        held[item_idx].append(i)
        if len(held[item_idx]) > X[item_idx, n]:
            rejected = max(held[item_idx], key=lambda j: priority(j, item_idx))
            held[item_idx].remove(rejected)
            free.append(rejected)

    assigned = 0
    for item_idx, students in held.items():
        for i in students:
            X[item_idx, i] = 1
            X[item_idx, n] -= 1
            assigned += 1

    return X, assigned


"""Allocation algorithms"""


def integer_linear_program(
    agents: list[BaseAgent], items: list[ScheduleItem], valuations=None
):
    if valuations is not None:
        valuations = valuations.flatten()
    orig_students = [student.student for student in agents]
    program = StudentAllocationProgram(orig_students, items).compile()
    opt_alloc = program.formulateUSW(valuations=valuations).solve()
    return opt_alloc.reshape(len(agents), len(items)).transpose()


def required_integer_linear_program(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
    required=None,
    objective: str = "total",
    time_limit: float = None,
):
    """Integer linear program that meets required courses as much as possible

    A student meets a required course if they get any section of a course in which they
    marked some section as required. The objective decides what "as much as possible"
    means:

    - "total": the number of required courses met, over all students
    - "students": the number of students who meet at least one required course
    - "share": the sum over students of the fraction of their required courses met, out
      of the most they could meet in a bundle of their own (given their schedule
      constraints and course limit, but not other students)

    Among the allocations that are best for the objective, returns one of maximum
    utilitarian welfare, as integer_linear_program.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        valuations (np.ndarray, optional): Agents by items valuations. Defaults to None
            (binary valuations).
        required (np.ndarray, optional): Agents by items boolean matrix, True where the
            agent marked the item as required. Defaults to None (no requirements).
        objective (str, optional): "total", "students" or "share". Defaults to "total".
        time_limit (float, optional): Time limit in seconds for each of the two
            solves; the best allocation found in time is returned. Defaults to None (no
            limit).

    Returns:
        X (type[np.ndarray]): allocation matrix, as in integer_linear_program
    """
    n, m = len(agents), len(items)
    weights = get_required_weights(agents, items, required)

    orig_students = [student.student for student in agents]
    program = StudentAllocationProgram(orig_students, items).compile()
    goal = np.zeros(n * m)  # objective over all variables, to maximize
    if objective == "total":
        goal[:] = weights.flatten()
    elif objective == "students":
        # y_i = 1 only if student i meets some required course: y_i <= weighted sum
        students = np.nonzero(weights.any(axis=1))[0]
        y = program.add_variables(len(students))
        goal = np.zeros(program.A.shape[1])
        goal[y] = 1
        rows = scipy.sparse.lil_matrix((len(students), program.A.shape[1]))
        for row, i in enumerate(students):
            rows[row, i * m + np.nonzero(weights[i])[0]] = -1
            rows[row, y[row]] = 1
        program.add_constraint(rows.tocsr(), np.zeros((len(students), 1)))
    elif objective == "share":
        most = get_most_value(agents, items, weights)
        # fractions scaled by a common multiple of the denominators, to stay integers
        scale = np.lcm.reduce(most[most > 0]) if np.any(most > 0) else 1
        fractions = np.divide(scale, most, out=np.zeros(n), where=most > 0)
        goal[:] = (weights * fractions[:, None]).flatten()
    else:
        raise ValueError(f"unknown objective: {objective}")

    best = goal @ np.round(program.formulate(-goal).solve(time_limit))
    # keep the objective at its best (an integer, hence the margin of 0.5)
    program.add_constraint(-goal.reshape(1, -1), np.array([[0.5 - best]]))
    if valuations is not None:
        valuations = valuations.flatten()
    opt_alloc = program.formulateUSW(valuations=valuations).solve(time_limit)
    return opt_alloc[: n * m].reshape(n, m).transpose()


def leximin_integer_linear_program(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
    time_limit: float = None,
):
    """Integer linear program that is leximin in the number of items per agent

    For k = 1, 2, ..., maximizes the number of agents with at least k items, keeping
    the numbers reached for smaller k, until no agent can get k items. This is the same
    as maximizing the smallest bundle size, then the second smallest, and so on.

    Among the leximin allocations, returns one of maximum utilitarian welfare, as
    integer_linear_program.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        valuations (np.ndarray, optional): Agents by items valuations. Defaults to None
            (binary valuations).
        time_limit (float, optional): Time limit in seconds for each solve (one per k,
            and the last for welfare); the best allocation found in time is returned.
            Defaults to None (no limit).

    Returns:
        X (type[np.ndarray]): allocation matrix, as in integer_linear_program
    """
    n, m = len(agents), len(items)
    orig_students = [student.student for student in agents]
    program = StudentAllocationProgram(orig_students, items).compile()
    k = 1
    while True:
        # z_i = 1 only if agent i has at least k items: k z_i <= number of items of i
        z = program.add_variables(n)
        rows = scipy.sparse.lil_matrix((n, program.A.shape[1]))
        for i in range(n):
            rows[i, i * m : (i + 1) * m] = -1
            rows[i, z[i]] = k
        program.add_constraint(rows.tocsr(), np.zeros((n, 1)))
        goal = np.zeros(program.A.shape[1])
        goal[z] = 1
        best = goal @ np.round(program.formulate(-goal).solve(time_limit))
        if best == 0:
            break
        # keep the number of agents with at least k items (an integer, hence the 0.5)
        program.add_constraint(-goal.reshape(1, -1), np.array([[0.5 - best]]))
        k += 1

    if valuations is not None:
        valuations = valuations.flatten()
    opt_alloc = program.formulateUSW(valuations=valuations).solve(time_limit)
    return opt_alloc[: n * m].reshape(n, m).transpose()


def no_downward_envy_integer_linear_program(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
    student_status_map: dict = None,
    time_limit: float = None,
    return_info: bool = False,
):
    """Integer linear program of maximum utilitarian welfare without downward envy

    No agent envies an agent of lower status, where an agent's value for another's
    bundle is that of its best feasible subset, as in the downward envy of
    fair.fairness_metrics.EF_violations_responses. Without a student_status_map, every
    agent is ahead of all agents after it, as in aceei.

    The conflict constraints (time slots, one section per course) are the same for all
    agents, so another agent's bundle is conflict-free for agent i, and i's best subset
    of it is made of the total_courses items of it that i values most. For each pair of
    agents i of higher status and k of lower status that desire some common item, the
    program requires u_i >= that value, where u_i is i's own utility:

    - if k cannot hold more of the common items than i's total_courses (one per course,
      at most k's total_courses), as the sum of i's values for k's common items
    - otherwise, as the sum of the largest total_courses of them, written linearly as
      total_courses * t + sum_j s_j with s_j >= value of item j to i if k has it - t,
      s_j >= 0 and t >= 0

    This is exact when the agents' constraints are those conflicts, their desired items
    and their total_courses; with further constraints, there is still no downward envy,
    but the welfare may be below the optimum.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent, whose students
            have total_courses
        items (list[ScheduleItem]): List of items from class BaseItem
        valuations (np.ndarray, optional): Agents by items valuations. Defaults to None
            (binary valuations).
        student_status_map (dict, optional): Maps agent -> status int, higher statuses
            have priority. Defaults to None (status by order in the list of agents).
        time_limit (float, optional): Time limit in seconds; the best allocation found
            in time is returned. Defaults to None (no limit).
        return_info (bool, optional): Also return a dictionary with the solver's
            relative gap to the optimal welfare. Defaults to False.

    Returns:
        X (type[np.ndarray]): allocation matrix, as in integer_linear_program. If
        return_info, also a dictionary of diagnostics.
    """
    n, m = len(agents), len(items)
    if student_status_map is None:
        statuses = -np.arange(n)
    else:
        statuses = np.array([student_status_map[agent] for agent in agents])
    # as in aceei, only desired items have value
    utilities = np.zeros((n, m))
    for i, agent in enumerate(agents):
        desired = agent.get_desired_items_indexes(items)
        utilities[i, desired] = 1 if valuations is None else valuations[i, desired]
    capacities = np.array([item.capacity for item in items])
    desired = (utilities > 0) & (capacities > 0)
    limits = np.array([agent.student.total_courses for agent in agents])
    # indicator of the course of each item
    courses = [items[j].value(agents[0].course) for j in range(m)] if n else []
    _, course_index = np.unique(courses, return_inverse=True)
    course_of = np.zeros((m, course_index.max() + 1 if m else 0))
    course_of[np.arange(m), course_index] = 1

    # pairs (i, k, common items), split by whether i can take all k holds of them
    additive, top = [], []
    for i in range(n):
        lower = np.nonzero(statuses < statuses[i])[0]
        common = desired[i] & desired[lower]
        most = np.minimum((common @ course_of > 0).sum(axis=1), limits[lower])
        for row in np.nonzero(common.any(axis=1))[0]:
            pair = (i, lower[row], np.nonzero(common[row])[0])
            (additive if most[row] <= limits[i] else top).append(pair)

    orig_students = [student.student for student in agents]
    program = StudentAllocationProgram(orig_students, items).compile()
    u = program.add_variables(n, lb=0, ub=np.inf, integral=False)
    t = program.add_variables(len(top), lb=0, ub=np.inf, integral=False)
    s = program.add_variables(
        sum(len(common) for _, _, common in top), lb=0, ub=np.inf, integral=False
    )
    # rows of the constraints <= 0, as (columns, values)
    constraints = []
    for i in range(n):  # u_i <= utility of i
        js = np.nonzero(desired[i])[0]
        constraints.append(([u[i], *(i * m + js)], [1, *(-utilities[i, js])]))
    for i, k, common in additive:  # value of i for k's common items <= u_i
        constraints.append(([*(k * m + common), u[i]], [*utilities[i, common], -1]))
    start = 0
    for p, (i, k, common) in enumerate(top):
        s_p = s[start : start + len(common)]
        start += len(common)
        # total_courses of i * t + sum_j s_j <= u_i
        constraints.append(([t[p], *s_p, u[i]], [limits[i], *np.ones(len(common)), -1]))
        for j, s_j in zip(common, s_p):  # value of j to i if k has it - t - s_j <= 0
            constraints.append(([k * m + j, t[p], s_j], [utilities[i, j], -1, -1]))
    rows = np.repeat(np.arange(len(constraints)), [len(c) for c, _ in constraints])
    cols = np.concatenate([c for c, _ in constraints])
    vals = np.concatenate([v for _, v in constraints])
    A = scipy.sparse.csr_matrix(
        (vals, (rows, cols)), shape=(len(constraints), program.A.shape[1])
    )
    program.add_constraint(A, np.zeros((len(constraints), 1)))

    if valuations is not None:
        valuations = valuations.flatten()
    opt_alloc = program.formulateUSW(valuations=valuations).solve(time_limit)
    X = np.round(opt_alloc[: n * m]).reshape(n, m).transpose()

    if not return_info:
        return X
    return X, {"mip_gap": program.mip_gap}


def nash_welfare_integer_linear_program(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
    time_limit: float = None,
    return_info: bool = False,
):
    """Integer linear program of maximum Nash welfare

    As usual when some agents must get zero utility, first maximizes the number of
    agents with positive utility, then the sum of their log utilities (the log of the
    Nash welfare of fair.welfare_metrics.nash_welfare).

    Utilities are integers, so the log is exactly the minimum of the lines through
    (k, log k) and (k + 1, log(k + 1)), for k up to the most utility the agent could
    get in a bundle of their own: the program has one such constraint per line.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        valuations (np.ndarray, optional): Agents by items matrix of integer values.
            Defaults to None (binary valuations).
        time_limit (float, optional): Time limit in seconds for each of the two
            solves; the best allocation found in time is returned. Defaults to None (no
            limit).
        return_info (bool, optional): Also return a dictionary with the number of
            agents with positive utility and the solver's relative gap to the optimal
            sum of log utilities. Defaults to False.

    Returns:
        X (type[np.ndarray]): allocation matrix, as in integer_linear_program. If
        return_info, also a dictionary of diagnostics.
    """
    n, m = len(agents), len(items)
    # as in aceei, only desired items have value
    utilities = np.zeros((n, m))
    for i, agent in enumerate(agents):
        desired = agent.get_desired_items_indexes(items)
        utilities[i, desired] = 1 if valuations is None else valuations[i, desired]
    # the most utility each agent could get in a bundle of their own
    most = get_most_value(agents, items, utilities)
    students = np.nonzero(most > 0)[0]

    orig_students = [student.student for student in agents]
    program = StudentAllocationProgram(orig_students, items).compile()
    # for each agent who can get positive utility: utility u, indicator p that it is
    # positive, and w = log u if p = 1, else 0
    u = program.add_variables(len(students), lb=0, ub=np.inf, integral=False)
    p = program.add_variables(len(students))
    w = program.add_variables(len(students), lb=0, ub=np.inf, integral=False)
    rows = scipy.sparse.lil_matrix((2 * len(students) + most.sum(), program.A.shape[1]))
    row = 0
    for r, i in enumerate(students):
        rows[row, i * m : (i + 1) * m] = -utilities[i]  # u <= utility of i
        rows[row, u[r]] = 1
        rows[row + 1, [p[r], u[r]]] = [1, -1]  # p = 1 only if u >= 1
        rows[row + 2, [w[r], p[r]]] = [1, -np.log(most[i])]  # w = 0 if p = 0
        row += 3
        for k in range(1, most[i]):
            # w <= log k + slope (u - k) if p = 1, and w <= slope u if p = 0
            slope = np.log(k + 1) - np.log(k)
            rows[row, [w[r], u[r], p[r]]] = [1, -slope, k * slope - np.log(k)]
            row += 1
    program.add_constraint(rows[:row].tocsr(), np.zeros((row, 1)))

    goal = np.zeros(program.A.shape[1])
    goal[p] = 1
    positive = goal @ np.round(program.formulate(-goal).solve(time_limit))
    # keep the number of agents with positive utility (an integer, hence the 0.5)
    program.add_constraint(-goal.reshape(1, -1), np.array([[0.5 - positive]]))
    goal = np.zeros(program.A.shape[1])
    goal[w] = 1
    opt_alloc = program.formulate(-goal).solve(time_limit)
    X = np.round(opt_alloc[: n * m]).reshape(n, m).transpose()

    if not return_info:
        return X
    return X, {"positive": int(positive), "mip_gap": program.mip_gap}


def serial_dictatorship(
    agents: list[BaseAgent], items: list[ScheduleItem], valuations=None
):
    """SPIRE allocation algorithm.

    In each round, give the playing agent all items they can add to their bundle that give them positive utility

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem

    Returns:
         X (type[np.ndarray]): allocation matrix
    """
    if valuations is None:
        X = initialize_allocation_matrix(items, agents)
        capacities = X[:, len(agents)]
        for agent_index, agent in enumerate(agents):
            bundle = []
            desired_items = agent.get_desired_items_indexes(items)
            for item_idx in desired_items:
                if capacities[item_idx] <= 0:
                    continue

                item_obj = items[item_idx]
                if agent.marginal_contribution(bundle, item_obj) > 0:
                    X[item_idx, agent_index] = 1
                    capacities[item_idx] -= 1
                    bundle.append(item_obj)
        return X
    else:
        # Initialize allocation
        n = len(agents)
        m = len(items)
        X = np.zeros([m, n], dtype=int)
        # Make deep copy of the schedule to alter capacities
        schedule_copy = [copy.copy(item) for item in items]

        for student_idx in range(len(agents)):
            small_ilp_students = agents[student_idx : student_idx + 1]
            c_small_ilp = np.array([valuations[student_idx]])
            orig_students = [student.student for student in small_ilp_students]
            program = StudentAllocationProgram(orig_students, schedule_copy).compile()
            opt_alloc = program.formulateUSW(valuations=c_small_ilp.flatten()).solve()
            X[:, student_idx] = opt_alloc
            for i, take in enumerate(opt_alloc):
                if take == 1:
                    schedule_copy[i].capacity -= 1
        return X


def round_robin(agents: list[BaseAgent], items: list[ScheduleItem], valuations=None):
    """Round Robin allocation algorithm.

    In each round, give the playing agent one item they can add to their bundle that give them positive utility, if any

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem

    Returns:
         X (type[np.ndarray]): allocation matrix
    """
    n = len(agents)
    players = list(range(n))
    X = initialize_allocation_matrix(items, agents)
    capacities = X[:, n]
    available_items = set(np.where(capacities > 0)[0])
    gain_vector = np.zeros(n)
    desired_item_indexes = [agent.get_desired_items_indexes(items) for agent in agents]

    bundle_indexes = [set() for _ in agents]
    bundle_items = [list() for _ in agents]

    while players:
        player = np.argmax(gain_vector)
        agent = agents[player]
        desired_items = desired_item_indexes[player]
        bundle = bundle_items[player]
        best_item = None
        best_val = 0

        for item_idx in desired_items:
            if item_idx not in available_items:
                continue

            item_obj = items[item_idx]

            if valuations is None:
                current_val = agent.marginal_contribution(
                    bundle,
                    item_obj,
                )

            else:
                current_val = (
                    agent.marginal_contribution(
                        bundle,
                        item_obj,
                    )
                    * valuations[player, item_idx]
                )

            if current_val > best_val:
                best_val = current_val
                best_item = item_idx

        if best_item is not None:
            X[best_item, player] = 1
            capacities[best_item] -= 1
            if capacities[best_item] == 0:
                available_items.remove(best_item)

            # Update maintained bundles
            bundle_indexes[player].add(best_item)
            bundle_items[player].append(items[best_item])

            # Update gain
            gain_vector[player] = get_gain_function(
                agents[player],
                player,
                bundle_items[player],
                criteria="LorenzDominance",
                weights=[],
            )

        else:
            players.remove(player)
            gain_vector[player] = float("-inf")

    return X


def iterative_deferred_acceptance(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
    required=None,
):
    """Iterative deferred acceptance (GS+IAF of Utture et al., 2019)

    Repeats rounds of student-proposing Gale-Shapley (deferred_acceptance), in which
    each student gains at most one item, until a round assigns nothing.

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent, in priority order
        items (list[ScheduleItem]): List of items from class BaseItem
        valuations (np.ndarray, optional): Agents by items valuations. Defaults to None
            (binary valuations).
        required (np.ndarray, optional): Agents by items boolean matrix, True where the
            agent marked the item as required. Defaults to None (no requirements).

    Returns:
        X (type[np.ndarray]): allocation matrix
    """
    X = initialize_allocation_matrix(items, agents)
    desired_item_indexes = [agent.get_desired_items_indexes(items) for agent in agents]
    assigned = None
    while assigned != 0:
        X, assigned = deferred_acceptance(
            agents, items, X, desired_item_indexes, valuations, required
        )

    return X


def yankee_swap(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    criteria: str = "LorenzDominance",
    weights: list = [],
    plot_exchange_graph: bool = False,
    valuations=None,
):
    """General Yankee swap allocation algorithm, edge matrix version.
    ("smart" bookkeeping to speed things up)

    Args:
        agents (list[BaseAgent]): List of agents from class BaseAgent
        items (list[ScheduleItem]): List of items from class BaseItem
        criteria (str, optional): gain function criteria. Defaults to "LorenzDominance". See get_gain_function to see other alternatives
        weights (list[float]): list of agents assigned weights
        plot_exchange_graph (bool, optional): Defaults to False. Change to True to display exchange graph plot after every modification to it.
        valuations : algorithm runs considering binary valuations by default, but it is allowed to receive non-binary matrix with valuations.

    Returns:
        X (type[np.ndarray]): allocation matrix
    """

    n = len(agents)
    m = len(items)
    players = list(range(n))
    X = initialize_allocation_matrix(items, agents)
    exchange_graph = initialize_exchange_graph(items)
    edge_matrix = [[[] for _ in range(m)] for _ in range(m)]
    edges = [[False for _ in range(m)] for _ in range(m)]
    gain_vector = np.zeros([n])
    desired_item_indexes = [agent.get_desired_items_indexes(items) for agent in agents]
    bundles = [set() for _ in agents]
    bundle_items = [set() for _ in agents]
    count = 0
    while len(players) > 0:
        # print("Iteration: %d" % count, end="\r")
        count += 1
        agent_picked = np.argmax(gain_vector)
        exchange_graph = add_agent_to_exchange_graph(
            agents[agent_picked],
            agent_picked,
            bundle_items[agent_picked],
            exchange_graph,
            items,
            valuations,
            desired_item_indexes,
        )
        if plot_exchange_graph:
            nx.draw(exchange_graph, with_labels=True)
            plt.show()

        path = find_shortest_path(
            exchange_graph, "s", "t", weight=None if valuations is None else "weight"
        )
        exchange_graph.remove_node("s")

        if path == False:
            players.remove(agent_picked)
            gain_vector[agent_picked] = float("-inf")
        else:
            (
                X,
                exchange_graph,
                edge_matrix,
                edges,
                agents_involved,
                bundles,
                bundle_items,
            ) = update_allocation(
                X,
                exchange_graph,
                edge_matrix,
                edges,
                agents,
                items,
                path,
                agent_picked,
                desired_item_indexes,
                bundles,
                bundle_items,
            )
            exchange_graph, edge_matrix, edges = update_exchange_graph(
                X,
                exchange_graph,
                edge_matrix,
                edges,
                agents,
                items,
                path,
                agents_involved,
                valuations,
                desired_item_indexes,
                bundles,
                bundle_items,
            )
            gain_vector[agent_picked] = get_gain_function(
                agents[agent_picked],
                agent_picked,
                list(bundle_items[agent_picked]),
                criteria,
                weights,
            )
            if plot_exchange_graph:
                nx.draw(exchange_graph, with_labels=True)
                plt.show()
    return X


def aceei(
    agents: list[BaseAgent],
    items: list[ScheduleItem],
    valuations=None,
    beta: float = 0.04,
    epsilon: float = None,
    warmup_step: float = 0.005,
    step: float = 0.001,
    warmup_iters: int = None,
    max_iters: int = 200,
    priority: str = "eftb",
    student_status_map: dict = None,
    tie_break: bool = True,
    seed: int = 0,
    stop: str = "cleared",
    time_limit: float = None,
    ilp_time_limit: float = None,
    verbose: bool = False,
    return_info: bool = False,
):
    """Practical A-CEEI (Approximate Competitive Equilibrium from Equal Incomes)

    Follows the practical A-CEEI heuristic of Budish, Gao, Othman, Rubinstein and Zhang
    (arXiv:2305.11406):

    Items without seats are not for sale. Ties in demand are broken by price, then by
    the total capacity of the bundle.

    1. Initial budgets in [1 + beta/4, 1 + 3*beta/4], decreasing in the agents' priority
       order (index 0 first), as in the sequential mechanisms.
    2. Warm-up: tatonnement at the initial budgets, p <- max(0, p + warmup_step * z),
       where z is the excess demand.
    3. Refinement: each agent's demanded bundles for budgets within epsilon of their
       initial budget are candidates; an integer program picks one per agent to minimize
       the clearing error, then budget deviation, subject to the priority constraints;
       prices are updated with step. Demand is computed only at the budgets where it
       changes.
    4. Stop when the market clears (see stop), after max_iters refinement iterations or
       at the time limit, returning the allocation with the least clearing error found.

    As in Budish et al., the clearing error is the total oversubscription plus the empty
    seats of items with a positive price: an item that is not full should be free. Ties
    break by oversubscription. The returned allocation may exceed some capacities if no
    allocation without oversubscription was found; the last column then shows negative
    remaining seats.

    Values are assumed to be integers, as with ratings. Integer values often tie, e.g.
    when a student rates two sections of a course alike, and then every indifferent
    student demands the cheaper one at once, so that prices oscillate instead of
    converging. With tie_break, each agent's values are scaled by 1000 and get random
    integer noise smaller than 1000 summed over any of the agent's feasible bundles, so
    the noise only reorders bundles of exactly equal value: bundles, best responses and
    envy under the noisy values remain so under the given values.

    The priority constraints on the perturbation are one of:

    * "eftb": no agent envies a lower-priority agent (EF-TB, as in Budish et al.); an
      agent's value for another's bundle is that of its best feasible subset. With a
      student_status_map, only envy toward agents of lower status is ruled out, which
      is the downward envy of fair.fairness_metrics.EF_violations_responses; otherwise
      every agent is ahead of all agents after it.
    * "order": budgets stay strictly decreasing in priority order, which implies EF-TB.
    * "none": budgets move freely within epsilon.

    Args:
        agents (list[BaseAgent]): Agents, ordered by priority
        items (list[ScheduleItem]): Items
        valuations (np.ndarray, optional): Agents by items matrix of integer values.
            Defaults to None (binary valuations).
        beta (float, optional): Width of the budget band. Defaults to 0.04.
        epsilon (float, optional): Maximum budget perturbation. Defaults to beta / 4.
        warmup_step (float, optional): Price step in the warm-up. Defaults to 0.005.
        step (float, optional): Price step in the refinement. Defaults to 0.001.
        warmup_iters (int, optional): Warm-up iterations. Defaults to None, i.e.
            (1 + beta) / warmup_step, as in Budish et al.
        max_iters (int, optional): Refinement iterations. Defaults to 200.
        priority (str, optional): "eftb", "order" or "none". Defaults to "eftb".
        student_status_map (dict, optional): Maps agent -> status int, higher statuses
            first in the list of agents; used only by "eftb". Defaults to None.
        tie_break (bool, optional): Break ties in values with random noise. Defaults to
            True.
        seed (int, optional): Seed of the tie-breaking noise. Defaults to 0.
        stop (str, optional): "cleared" stops at zero clearing error; "feasible" stops
            at the first allocation without oversubscription. Defaults to "cleared".
        time_limit (float, optional): Time limit for the whole run, in seconds. Defaults
            to None.
        ilp_time_limit (float, optional): Time limit per selection ILP, in seconds.
            Defaults to None.
        verbose (bool, optional): Print progress. Defaults to False.
        return_info (bool, optional): Also return a dictionary with prices, budgets, the
            clearing error and its history, and time spent per step. Defaults to False.

    Raises:
        ValueError: Thrown if priority or stop is not one of the above, or if statuses
            increase along the list of agents

    Returns:
        np.ndarray: len(items) x (len(agents) + 1) allocation matrix; the last column holds
        the remaining seats of each item. If return_info, also a dictionary of diagnostics.
    """
    if priority not in ("eftb", "order", "none"):
        raise ValueError(f"unknown priority constraints: {priority}")
    if stop not in ("cleared", "feasible"):
        raise ValueError(f"unknown stopping rule: {stop}")
    statuses = None
    if student_status_map is not None:
        statuses = np.array([student_status_map[agent] for agent in agents])
        # initial budgets decrease along the list, so statuses must not increase
        if np.any(np.diff(statuses) > 0):
            raise ValueError("agents must be ordered by non-increasing status")
    epsilon = beta / 4 if epsilon is None else epsilon
    if warmup_iters is None:
        warmup_iters = round((1 + beta) / warmup_step)
    run_start = time.perf_counter()

    # as in round_robin and yankee_swap, only desired items have value
    utilities = np.zeros((len(agents), len(items)))
    for i, agent in enumerate(agents):
        desired = agent.get_desired_items_indexes(items)
        utilities[i, desired] = 1 if valuations is None else valuations[i, desired]
    capacities = np.array([item.capacity for item in items])
    available = capacities > 0  # items without seats are not for sale
    problems = [
        StudentProblem(utilities[i], A, b, available, capacities)
        for i, (A, b) in enumerate(student_constraints(agents))
    ]
    if tie_break:
        # noise below 1000 / (largest bundle size) per item stays below 1000 in total
        rng = np.random.default_rng(seed)
        for problem in problems:
            size = problem.max_bundle_size()
            if size > 0:
                noise = rng.integers(0, 999 // size + 1, size=len(problem.items))
                problem.utility = 1000 * problem.utility + noise
    # initial budgets decrease evenly along the list, from 1 + 3*beta/4 to 1 + beta/4, so
    # that perturbations of up to beta/4 keep every budget within [1, 1 + beta]
    n = len(agents)
    if n == 1:
        initial_budgets = np.array([1 + beta / 2])
    else:
        initial_budgets = 1 + 3 * beta / 4 - (beta / 2) * np.arange(n) / (n - 1)
    prices = np.zeros(len(items))

    best = None
    history = []
    timing = {"warmup": 0.0, "candidates": 0.0, "pairs": 0.0, "selection": 0.0}
    num_pairs = []

    def record(phase, iteration, bundles, budgets):
        """Keep the best allocation so far; True if the run should stop"""
        nonlocal best
        z = bundles.sum(axis=0) - capacities
        over = int(np.maximum(z, 0).sum())
        empty = int(np.maximum(-z, 0)[prices > 0].sum())  # empty seats of priced items
        history.append((phase, iteration, over, empty))
        if verbose:
            print(
                f"[{phase}] iter {iteration:3d} | oversubscription {over} | "
                f"empty priced seats {empty}"
            )
        if best is None or (over + empty, over) < (best["error"], best["over"]):
            best = {
                "error": over + empty,
                "over": over,
                "empty": empty,
                "bundles": bundles,
                "budgets": budgets,
                "prices": prices.copy(),
            }
        return over == 0 and (empty == 0 or stop == "feasible")

    def out_of_time():
        return time_limit is not None and time.perf_counter() - run_start > time_limit

    done = False
    start = time.perf_counter()
    for iteration in range(warmup_iters):
        if out_of_time():
            break
        bundles = np.array(
            [p.demand(prices, initial_budgets[i]) for i, p in enumerate(problems)]
        )
        if record("warmup", iteration, bundles, initial_budgets):
            done = True
            break
        z = (
            bundles.sum(axis=0) - capacities
        )  # excess demand, negative if seats are left
        prices = np.maximum(0.0, prices + warmup_step * z)
    timing["warmup"] = time.perf_counter() - start

    for iteration in range(0 if done else max_iters):
        if out_of_time():
            break
        start = time.perf_counter()
        candidates = candidate_bundles(problems, prices, initial_budgets, epsilon)
        timing["candidates"] += time.perf_counter() - start

        start = time.perf_counter()
        if priority == "eftb":
            forbidden = envy_pairs(candidates, problems, prices, statuses)
        elif priority == "order":
            forbidden = order_pairs(candidates)
        else:
            forbidden = None
        num_pairs.append(0 if forbidden is None else len(forbidden))
        timing["pairs"] += time.perf_counter() - start

        start = time.perf_counter()
        bundles, budgets = select_candidates(
            candidates,
            initial_budgets,
            capacities,
            prices,
            epsilon,
            forbidden,
            ordered=priority == "order",
            time_limit=ilp_time_limit,
        )
        timing["selection"] += time.perf_counter() - start
        if record("refine", iteration, bundles, budgets):
            break
        z = bundles.sum(axis=0) - capacities
        prices = np.maximum(0.0, prices + step * z)

    X = np.zeros((len(items), len(agents) + 1), dtype=int)
    X[:, : len(agents)] = best["bundles"].T
    X[:, len(agents)] = capacities - best["bundles"].sum(axis=0)

    if not return_info:
        return X

    info = {
        "prices": best["prices"],
        "budgets": best["budgets"],
        "initial_budgets": initial_budgets,
        "clearing_error": best["error"],
        "oversubscription": best["over"],
        "empty_priced_seats": best["empty"],
        "history": history,
        "timing": timing,
        "num_pairs": num_pairs,
    }
    return X, info
