"""Market for Approximate Competitive Equilibrium from Equal Incomes (A-CEEI)

Building blocks of fair.allocation.aceei, the practical A-CEEI heuristic of Budish, Gao,
Othman, Rubinstein and Zhang (arXiv:2305.11406), adapted to course allocation: each
student demands their best affordable bundle subject to their own constraints
(schedule conflicts, one section per course, courses they are interested in, and their
course load), as solved by fair.optimization.StudentProblem. All optimization uses
scipy.optimize.milp (HiGHS).
"""

from typing import NamedTuple

import numpy as np
import scipy

from fair.optimization import StudentProblem


def student_problems(utilities, constraints, available=None, capacities=None):
    """Restricted demand problem of every student

    Args:
        utilities (np.ndarray): Students by items matrix of values
        constraints (list): (A, b) pair per student, from
            fair.optimization.student_constraints
        available (np.ndarray, optional): Boolean mask of items that can be bought.
            Defaults to None (all items).
        capacities (np.ndarray, optional): Seats per item, for tie-breaking. Defaults to
            None.

    Returns:
        list[StudentProblem]: One problem per student
    """
    return [
        StudentProblem(utilities[i], A, b, available, capacities)
        for i, (A, b) in enumerate(constraints)
    ]


class Candidates(NamedTuple):
    """Candidate bundles of all agents, one entry per candidate, grouped by agent

    The bundle of each candidate is demanded by its agent at every budget in
    [low, high], and budget is the one in that range closest to the agent's initial
    budget. Candidate k is column k of the selection program in select_candidates.
    """

    agent: np.ndarray  # agent of each candidate
    bundles: np.ndarray  # candidates by items matrix of bundles
    budget: np.ndarray
    low: np.ndarray
    high: np.ndarray


def candidate_bundles(problems, prices, budgets, epsilon):
    """Every bundle each agent demands at some budget within epsilon of their own

    Demand is constant between the budgets at which a better bundle becomes affordable,
    so instead of evaluating a grid of budgets, walk the interval from one such change
    point to the next: from the demanded bundle of value v, the next change point is
    the price of the cheapest bundle worth at least v + 1.

    Args:
        problems (list[StudentProblem]): One problem per agent
        prices (np.ndarray): Price of each item
        budgets (np.ndarray): Initial budget of each agent
        epsilon (float): Maximum budget perturbation

    Returns:
        Candidates: The distinct demanded bundles of every agent
    """
    prices = np.asarray(prices, dtype=float)
    agent, bundles, budget, low, high = [], [], [], [], []
    for i, problem in enumerate(problems):
        start, end = budgets[i] - epsilon, budgets[i] + epsilon
        bundle = problem.demand(prices, start)
        while True:
            value = problem.utility @ bundle[problem.items]
            better = problem.next_improvement(prices, value)
            change = np.inf if better is None else prices @ better
            # demanded on [start, change); stay clear of change by more than the
            # affordability tolerance in demand
            top = min(end, change - 1e-6)
            agent.append(i)
            bundles.append(bundle)
            budget.append(min(max(budgets[i], start), top))
            low.append(start)
            high.append(top)
            if change > end or change <= start:  # second test guards against rounding
                break
            start = change
            bundle = problem.demand(prices, start)

    return Candidates(
        np.array(agent),
        np.array(bundles),
        np.array(budget),
        np.array(low),
        np.array(high),
    )


ORDER_GAP = 1e-9  # minimum difference between consecutive budgets in priority order


def ordered_budgets(lows, highs, budgets):
    """Budgets strictly decreasing in priority order, within ranges, closest to targets

    With agents in priority order, the lowest budgets that keep the order are
    L_i = max over j >= i of lows_j + (j - i) * ORDER_GAP, and the highest are
    U_i = min over j <= i of highs_j - (i - j) * ORDER_GAP. Clipping each target to
    [L_i, U_i] keeps consecutive budgets at least ORDER_GAP apart, provided the targets
    themselves are, as the initial budgets are.

    Args:
        lows (np.ndarray): Lowest allowed budget of each agent
        highs (np.ndarray): Highest allowed budget of each agent
        budgets (np.ndarray): Target budgets, strictly decreasing

    Raises:
        ValueError: Thrown if the ranges admit no strictly decreasing budgets

    Returns:
        np.ndarray: Budget of each agent
    """
    n = len(budgets)
    steps = ORDER_GAP * np.arange(n)
    lower = np.maximum.accumulate((lows + steps)[::-1])[::-1] - steps
    upper = np.minimum.accumulate(highs + steps) - steps
    if np.any(lower > upper):
        raise ValueError("no budgets in the given ranges keep the priority order")

    return np.clip(budgets, lower, upper)


def order_pairs(candidates: Candidates):
    """Pairs of candidates that cannot keep the budgets in priority order

    For agents i < j, candidates whose budget ranges would force b_i <= b_j, leaving no
    room for an ORDER_GAP per agent from i to j, cannot both be chosen.

    Args:
        candidates (Candidates): Candidates of all agents, from candidate_bundles

    Returns:
        np.ndarray: Pairs of candidate indices, one per row
    """
    agent, low, high = candidates.agent, candidates.low, candidates.high
    later = agent[None, :] - agent[:, None]
    first, second = np.nonzero(
        (later > 0) & (high[:, None] < low[None, :] + ORDER_GAP * later)
    )
    return np.column_stack([first, second])


def envy_pairs(candidates: Candidates, problems, prices, statuses=None):
    """Pairs of candidates that would make an agent envy a lower-priority agent (EF-TB)

    For agents i ahead of j, i's candidate a and j's candidate c cannot both be chosen
    if i values some feasible subset of c more than a, as in the EF-TB constraints of
    Budish et al. The exact check is needed only if c costs more than the top of a's
    budget range (otherwise i could afford c, and a is i's demand) and c's total value
    to i exceeds a's.

    Args:
        candidates (Candidates): Candidates of all agents, from candidate_bundles
        problems (list[StudentProblem]): One problem per agent
        prices (np.ndarray): Price of each item
        statuses (np.ndarray, optional): Status of each agent; i is ahead of j if its
            status is higher, so agents of equal status may envy each other. Defaults
            to None, in which case i is ahead of j if i < j.

    Returns:
        np.ndarray: Pairs of candidate indices, one per row
    """
    agent, bundles, high = candidates.agent, candidates.bundles, candidates.high
    values = np.zeros((len(problems), len(agent)))  # value of each candidate's items
    for i, problem in enumerate(problems):
        values[i] = bundles[:, problem.items] @ problem.utility
    own = values[agent, np.arange(len(agent))]
    cost = bundles @ np.asarray(prices, dtype=float)

    rank = -agent if statuses is None else np.asarray(statuses)[agent]
    later = rank[None, :] < rank[:, None]
    first, second = np.nonzero(
        later & (cost[None, :] > high[:, None]) & (values[agent] > own[:, None])
    )
    best = {}  # agent i's best feasible value within candidate c
    envious = []
    for a, c in zip(first, second):
        i = agent[a]
        if (i, c) not in best:
            best[i, c] = problems[i].best_within(bundles[c])
        envious.append(best[i, c] > own[a])

    return np.column_stack([first, second])[np.array(envious, dtype=bool)]


def select_candidates(
    candidates: Candidates,
    budgets,
    capacities,
    epsilon,
    forbidden=None,
    ordered=False,
    time_limit=None,
):
    """Choose one candidate per agent, minimizing oversubscription, then budget deviation

    Solves the integer program over candidate bundles: binary y[k] selects candidate k,
    and continuous o[j] >= 0 is the oversubscription of item j. The objective is the
    total oversubscription plus a weighted total budget deviation, with a weight small
    enough that deviation only breaks ties.

    Forbidden pairs of candidates (from order_pairs or envy_pairs) cannot both be
    chosen. Choosing every agent's candidate at their initial budget satisfies both
    kinds, so the program stays feasible.

    Args:
        candidates (Candidates): Candidates of all agents, from candidate_bundles
        budgets (np.ndarray): Initial budget of each agent
        capacities (np.ndarray): Seats per item
        epsilon (float): Maximum budget perturbation
        forbidden (np.ndarray, optional): Pairs of candidate indices, one per row.
            Defaults to None (no pairs).
        ordered (bool, optional): Return budgets strictly decreasing in priority order,
            which order_pairs makes possible. Defaults to False, in which case each
            agent gets the budget closest to their initial one in the chosen range.
        time_limit (float, optional): Solver time limit in seconds. Defaults to None.

    Raises:
        ValueError: Thrown if the solver finds no solution

    Returns:
        tuple[np.ndarray, np.ndarray]: Chosen bundles (agents by items) and budgets
    """
    num_agents, num_items = len(budgets), len(capacities)
    num_y = len(candidates.agent)
    forbidden = np.zeros((0, 2), dtype=int) if forbidden is None else forbidden

    deviation = np.abs(candidates.budget - budgets[candidates.agent])
    # oversubscription is integral, so a total deviation below 1 never outweighs it
    weight = 1.0 / (num_agents * epsilon + 1.0)
    c = np.concatenate([weight * deviation, np.ones(num_items)])

    # one candidate per agent
    choose = scipy.sparse.csr_matrix(
        (np.ones(num_y), (candidates.agent, np.arange(num_y))),
        shape=(num_agents, num_y + num_items),
    )
    # seats taken - oversubscription <= capacity
    seats = scipy.sparse.hstack(
        [
            scipy.sparse.csr_matrix(candidates.bundles.T),
            -scipy.sparse.identity(num_items),
        ]
    )
    # forbidden pairs: y[a] + y[c] <= 1
    pairs = scipy.sparse.csr_matrix(
        (
            np.ones(2 * len(forbidden)),
            (np.repeat(np.arange(len(forbidden)), 2), forbidden.ravel()),
        ),
        shape=(len(forbidden), num_y + num_items),
    )
    constraints = [
        scipy.optimize.LinearConstraint(choose, lb=1, ub=1),
        scipy.optimize.LinearConstraint(seats.tocsr(), ub=capacities),
    ]
    if len(forbidden) > 0:
        constraints.append(scipy.optimize.LinearConstraint(pairs, ub=1))

    options = {} if time_limit is None else {"time_limit": time_limit}
    res = scipy.optimize.milp(
        c=c,
        integrality=np.concatenate([np.ones(num_y), np.zeros(num_items)]),
        bounds=scipy.optimize.Bounds(
            np.zeros(num_y + num_items),
            np.concatenate([np.ones(num_y), np.full(num_items, np.inf)]),
        ),
        constraints=constraints,
        options=options,
    )

    if res.x is None:
        raise ValueError(f"no candidate selection found: {res.message}")

    picked = np.nonzero(res.x[:num_y] > 0.5)[0]
    chosen = np.zeros(num_agents, dtype=int)  # chosen candidate of each agent
    chosen[candidates.agent[picked]] = picked
    bundles = candidates.bundles[chosen]
    if ordered:
        selected = ordered_budgets(
            candidates.low[chosen], candidates.high[chosen], budgets
        )
    else:
        selected = candidates.budget[chosen]

    return bundles, selected
