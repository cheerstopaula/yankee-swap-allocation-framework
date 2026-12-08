import itertools
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from fair.agent import LegacyStudent
from fair.allocation import aceei
from fair.constraint import CourseTimeConstraint, MutualExclusivityConstraint
from fair.fairness_metrics import EF_violations_responses
from fair.feature import Course, Section, Slot, Weekday, slots_for_time_range
from fair.item import ScheduleItem
from fair.market import candidate_bundles
from fair.optimization import StudentProblem, student_constraints
from fair.simulation import RenaissanceMan

SCHEDULE_PATH = os.path.join(
    os.path.dirname(__file__), "../resources/fall2023schedule.csv"
)


def course_instance(num_students: int, seed: int = 0, capacity_scale: float = 0.5):
    """Random students over the example schedule, as in scripts/run_allocation_algorithms.py"""
    df = pd.read_csv(SCHEDULE_PATH)
    course = Course(df["Catalog"].astype(str).unique().tolist())
    slot = Slot.from_time_ranges(df["Mtg Time"].dropna().unique(), "15T")
    weekday = Weekday()
    section = Section(df["Section"].dropna().unique().tolist())
    features = [course, slot, weekday, section]

    schedule = []
    topic_map = defaultdict(list)
    for idx, (_, row) in enumerate(df.iterrows()):
        item = ScheduleItem(
            features,
            [
                str(row["Catalog"]),
                slots_for_time_range(row["Mtg Time"], slot.times),
                tuple(day.strip() for day in row["zc.days"].split(" ")),
                row["Section"],
            ],
            index=idx,
            capacity=round(row["CICScapacity"] * capacity_scale),
        )
        schedule.append(item)
        topic_map[row["Categories"]].append(item)
    topics = list(topic_map.values())

    global_constraints = [
        CourseTimeConstraint.from_items(schedule, slot, weekday, False),
        MutualExclusivityConstraint.from_items(schedule, course, False),
    ]
    students = []
    for i in range(num_students):
        student = RenaissanceMan(
            topics,
            [min(len(topic), 5) for topic in topics],
            3,
            6,
            course,
            section,
            global_constraints,
            schedule,
            seed=seed * num_students + i,
        )
        students.append(LegacyStudent(student, student.preferred_courses, course))

    rng = np.random.default_rng(seed)
    valuations = np.zeros((num_students, len(schedule)), dtype=int)
    for i, student in enumerate(students):
        desired = student.get_desired_items_indexes(schedule)
        valuations[i, desired] = rng.integers(1, 8, size=len(desired))

    # values only on desired items, as aceei sees them
    return students, schedule, valuations


def brute_force_demand(utility, A, b, prices, budget, candidates):
    """Best affordable feasible bundle over all subsets of the candidate items"""
    best_value, best_cost = -1, np.inf
    for size in range(len(candidates) + 1):
        for subset in itertools.combinations(candidates, size):
            x = np.zeros(len(utility))
            x[list(subset)] = 1
            cost = prices @ x
            if cost > budget + 1e-9 or np.any(A @ x > b + 1e-9):
                continue
            value = utility @ x
            if value > best_value or (value == best_value and cost < best_cost):
                best_value, best_cost = value, cost

    return best_value, best_cost


def check_demand(students, schedule, utilities, rng, trials):
    constraints = student_constraints(students)
    for i, (A, b) in enumerate(constraints):
        candidates = students[i].get_desired_items_indexes(schedule)
        for _ in range(trials):
            prices = rng.uniform(0, 0.6, size=len(schedule))
            budget = rng.uniform(1, 1.04)
            x = StudentProblem(utilities[i], A, b).demand(prices, budget)

            # feasible and affordable
            assert np.all(A @ x <= b + 1e-9)
            assert prices @ x <= budget + 1e-9

            # optimal, and the cheapest among optimal bundles
            best_value, best_cost = brute_force_demand(
                utilities[i], A, b, prices, budget, candidates
            )
            assert utilities[i] @ x == pytest.approx(best_value)
            assert prices @ x == pytest.approx(best_cost)


def test_demand_binary(renaissance1, renaissance2, schedule, course):
    students = [
        LegacyStudent(student, student.preferred_courses, course)
        for student in (renaissance1, renaissance2)
    ]
    utilities = np.zeros((len(students), len(schedule)))
    for i, student in enumerate(students):
        utilities[i, student.get_desired_items_indexes(schedule)] = 1
    check_demand(students, schedule, utilities, np.random.default_rng(0), trials=20)


def test_demand_course_instance():
    students, schedule, valuations = course_instance(num_students=4)
    check_demand(students, schedule, valuations, np.random.default_rng(1), trials=10)


def test_undesired_items_are_not_allocated():
    students, schedule, valuations = course_instance(
        num_students=6, capacity_scale=0.02
    )
    desired = np.zeros(valuations.shape, dtype=bool)
    for i, student in enumerate(students):
        desired[i, student.get_desired_items_indexes(schedule)] = True
    # positive values outside each student's desired items are ignored
    valuations = np.where(desired, valuations, 7)
    X = aceei(
        students,
        schedule,
        valuations=valuations,
        warmup_iters=10,
        max_iters=3,
    )
    assert not np.any(X[:, : len(students)].T[~desired])


def test_max_bundle_size():
    students, schedule, valuations = course_instance(num_students=6)
    for i, (A, b) in enumerate(student_constraints(students)):
        problem = StudentProblem(valuations[i], A, b)
        if len(problem.items) > 16:
            continue
        sizes = [
            len(subset)
            for size in range(len(problem.items) + 1)
            for subset in itertools.combinations(problem.items, size)
            if np.all(A[:, list(subset)].sum(axis=1).A1 <= b + 1e-9)
        ]
        assert problem.max_bundle_size() == max(sizes)


def test_candidate_bundles_match_fine_grid():
    students, schedule, valuations = course_instance(
        num_students=6, capacity_scale=0.02
    )
    capacities = np.array([item.capacity for item in schedule])
    problems = [
        StudentProblem(valuations[i], A, b, capacities > 0)
        for i, (A, b) in enumerate(student_constraints(students))
    ]
    budgets = np.full(len(students), 1.02)
    epsilon = 0.01
    rng = np.random.default_rng(2)
    for _ in range(5):
        prices = rng.uniform(0, 0.5, size=len(schedule))
        candidates = candidate_bundles(problems, prices, budgets, epsilon)
        # grouped by agent, every agent with at least one candidate
        assert np.array_equal(np.unique(candidates.agent), np.arange(len(problems)))
        assert np.all(np.diff(candidates.agent) >= 0)
        for i, problem in enumerate(problems):
            own = candidates.agent == i
            found = {bundle.tobytes() for bundle in candidates.bundles[own]}
            # every bundle demanded on a fine budget grid is a candidate
            grid = np.linspace(budgets[i] - epsilon, budgets[i] + epsilon, 401)
            on_grid = {problem.demand(prices, budget).tobytes() for budget in grid}
            assert on_grid <= found
            # and every candidate is demanded throughout its budget range
            for bundle, budget, low, high in zip(
                candidates.bundles[own],
                candidates.budget[own],
                candidates.low[own],
                candidates.high[own],
            ):
                assert low <= budget <= high
                assert (
                    budgets[i] - epsilon - 1e-12 <= low and high <= budgets[i] + epsilon
                )
                for b in (low, budget, high):
                    assert np.array_equal(problem.demand(prices, b), bundle)


@pytest.mark.parametrize(
    "priority, by_status, tie_break",
    [
        ("eftb", False, True),
        ("eftb", True, True),
        ("order", False, True),
        ("none", False, True),
        ("eftb", True, False),
    ],
)
def test_aceei_output(priority, by_status, tie_break):
    """Budgets meet the priority constraints, every bundle is a best response under the
    given values (also with tie-breaking noise), no higher-priority student envies a
    lower-priority one (EF-TB), and the clearing error is exact"""
    num_students = 20
    students, schedule, valuations = course_instance(num_students, capacity_scale=0.02)
    # four statuses of five students each, highest first; without them, every student
    # is ahead of all students after them
    statuses = {student: 4 - i // 5 for i, student in enumerate(students)}
    X, info = aceei(
        students,
        schedule,
        valuations=valuations,
        warmup_iters=30,
        max_iters=10,
        priority=priority,
        student_status_map=statuses if by_status else None,
        tie_break=tie_break,
        return_info=True,
    )
    capacities = np.array([item.capacity for item in schedule])
    allocation = X[:, :num_students]
    prices, budgets = info["prices"], info["budgets"]

    # budgets within epsilon of the initial ones, which decrease in priority order
    assert np.all(np.diff(info["initial_budgets"]) < 0)
    assert np.all(np.abs(budgets - info["initial_budgets"]) <= 0.04 / 4 + 1e-12)
    if priority == "order":
        assert np.all(np.diff(budgets) < 0)

    # every bundle is as valuable as the student's demand at the returned prices and
    # budget under the given values (with tie-breaking, possibly another bundle of equal
    # value), and exactly the demand without tie-breaking
    utilities = valuations
    constraints = student_constraints(students)
    problems = [
        StudentProblem(utilities[i], A, b, capacities > 0, capacities)
        for i, (A, b) in enumerate(constraints)
    ]
    for i, problem in enumerate(problems):
        bundle = allocation[:, i]
        demand = problem.demand(prices, budgets[i])
        assert utilities[i] @ bundle == utilities[i] @ demand
        if not tie_break:
            assert np.array_equal(demand, bundle)
        assert prices @ bundle <= budgets[i] + 1e-9
        assert np.all(constraints[i][0] @ bundle <= constraints[i][1] + 1e-9)
        # and it is optimal over all subsets of the student's items (where enumerable)
        if len(problem.items) <= 16:
            best_value, _ = brute_force_demand(
                utilities[i], *constraints[i], prices, budgets[i], list(problem.items)
            )
            assert utilities[i] @ bundle == pytest.approx(best_value)

    # EF-TB, checked with the framework's envy metric as downward envy: across statuses
    # when given, otherwise with status = rank, i.e. toward any lower-priority student
    if priority != "none":
        ranks = {student: num_students - i for i, student in enumerate(students)}
        envy = EF_violations_responses(
            allocation, students, schedule, valuations, statuses if by_status else ranks
        )
        assert envy[4] == 0

    # the clearing error (oversubscription plus empty seats of priced sections) and the
    # remaining seats are consistent with the allocation
    z = allocation.sum(axis=1) - capacities
    oversubscription = np.maximum(z, 0).sum()
    empty_priced = np.maximum(-z, 0)[prices > 0].sum()
    assert info["oversubscription"] == oversubscription
    assert info["empty_priced_seats"] == empty_priced
    assert info["clearing_error"] == oversubscription + empty_priced
    assert np.array_equal(X[:, num_students], capacities - allocation.sum(axis=1))


def test_aceei_status_order():
    """Students must be listed with non-increasing status"""
    students, schedule, valuations = course_instance(4, capacity_scale=0.02)
    statuses = {student: i for i, student in enumerate(students)}
    with pytest.raises(ValueError):
        aceei(students, schedule, valuations=valuations, student_status_map=statuses)
