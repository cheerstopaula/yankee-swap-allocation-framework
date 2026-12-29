import itertools

import numpy as np
import pytest

from fair.allocation import (
    integer_linear_program,
    iterative_deferred_acceptance,
    leximin_integer_linear_program,
    required_integer_linear_program,
    round_robin,
    yankee_swap,
)
from fair.optimization import student_constraints
from fair.welfare_metrics import required_courses_met


def required_sections(students, schedule, required):
    """For each student, their desired sections of courses they marked as required"""
    sections = []
    for i, student in enumerate(students):
        courses = {
            schedule[j].value(student.course) for j in np.nonzero(required[i])[0]
        }
        sections.append(
            [
                j
                for j in student.get_desired_items_indexes(schedule)
                if schedule[j].value(student.course) in courses
            ]
        )
    return sections


def most_required(students, schedule, sections):
    """Most required courses each student could meet in a bundle of their own, by
    enumerating subsets of their required sections with seats"""
    capacities = np.array([item.capacity for item in schedule])
    most = []
    for (A, b), own in zip(student_constraints(students), sections):
        own = [j for j in own if capacities[j] > 0]
        best = 0
        for size in range(1, len(own) + 1):
            for subset in itertools.combinations(own, size):
                x = np.zeros(len(schedule))
                x[list(subset)] = 1
                if np.all(A @ x <= b):
                    best = size
                    break
            if best < size:  # no feasible subset of this size, so none larger
                break
        most.append(best)
    return np.array(most)


def required_metrics(X, sections, most):
    """Total required courses met, students meeting at least one, and sum of shares,
    computed independently of required_courses_met"""
    # a student gets at most one section per course, so sections count courses
    met = np.array([int(np.round(X[own, i]).sum()) for i, own in enumerate(sections)])
    share = np.divide(met, most, out=np.zeros(len(met)), where=most > 0).sum()
    return {"total": met.sum(), "students": np.sum(met > 0), "share": share}


def welfare(X, valuations):
    num_students = valuations.shape[0]
    return np.sum(valuations * np.round(X[:, :num_students]).T)


def check_feasible(X, students, schedule):
    num_students = len(students)
    allocation = np.round(X[:, :num_students]).astype(int)
    capacities = np.array([item.capacity for item in schedule])
    assert np.all(allocation.sum(axis=1) <= capacities)
    for i, (A, b) in enumerate(student_constraints(students)):
        assert np.all(A @ allocation[:, i] <= b)
        desired = students[i].get_desired_items_indexes(schedule)
        assert set(np.nonzero(allocation[:, i])[0]) <= set(desired)


@pytest.mark.parametrize("seed", [0, 1])
def test_required_integer_linear_program(seed, course_instance):
    """Each objective gives a feasible allocation that is at least as good for it as the
    allocations of the other objectives and mechanisms, with no more welfare than the
    ILP; without requirements, every objective matches the ILP's welfare"""
    students, schedule, valuations = course_instance(30, seed=seed, capacity_scale=0.02)
    required = valuations == 7

    ilp = integer_linear_program(students, schedule, valuations=valuations)
    allocations = {
        "ILP": ilp,
        "RR": round_robin(students, schedule, valuations=valuations),
        "IDA": iterative_deferred_acceptance(
            students, schedule, valuations=valuations, required=required
        ),
    }
    objectives = ["total", "students", "share"]
    for objective in objectives:
        X = required_integer_linear_program(
            students,
            schedule,
            valuations=valuations,
            required=required,
            objective=objective,
        )
        check_feasible(X, students, schedule)
        assert welfare(X, valuations) <= welfare(ilp, valuations)
        allocations[objective] = X

    for objective in objectives:
        best = required_courses_met(
            allocations[objective], students, schedule, required, objective
        )
        for X in allocations.values():
            value = required_courses_met(X, students, schedule, required, objective)
            assert best >= value - 1e-9

    for objective in objectives:
        X = required_integer_linear_program(
            students, schedule, valuations=valuations, objective=objective
        )
        assert welfare(X, valuations) == welfare(ilp, valuations)


@pytest.mark.parametrize("seed", [0, 1])
def test_required_courses_met(seed, course_instance):
    """The metric matches a brute-force count on several allocations, and is 0 without
    requirements"""
    students, schedule, valuations = course_instance(30, seed=seed, capacity_scale=0.02)
    required = valuations == 7
    sections = required_sections(students, schedule, required)
    most = most_required(students, schedule, sections)

    allocations = [
        integer_linear_program(students, schedule, valuations=valuations),
        round_robin(students, schedule, valuations=valuations),
        iterative_deferred_acceptance(
            students, schedule, valuations=valuations, required=required
        ),
    ]
    for X in allocations:
        expected = required_metrics(X, sections, most)
        assert expected["total"] > 0
        for objective in ["total", "students", "share"]:
            value = required_courses_met(X, students, schedule, required, objective)
            assert value == pytest.approx(expected[objective])
            assert required_courses_met(X, students, schedule, None, objective) == 0
    with pytest.raises(ValueError):
        required_courses_met(allocations[0], students, schedule, required, "other")


def bundle_size_profile(X, num_students):
    """Number of students with at least k items, for k = 1, 2, ...; a larger profile in
    lexicographic order is a leximin improvement in bundle sizes"""
    sizes = np.round(X[:, :num_students]).sum(axis=0)
    return tuple(int(np.sum(sizes >= k)) for k in range(1, int(sizes.max()) + 2))


@pytest.mark.parametrize("seed", [0, 1])
def test_leximin_integer_linear_program(seed, course_instance):
    """The leximin allocation is feasible, has a bundle size profile at least as good as
    the other mechanisms' (strictly better than the ILP's on these instances), and no
    more welfare than the ILP"""
    students, schedule, valuations = course_instance(30, seed=seed, capacity_scale=0.02)
    n = len(students)

    X = leximin_integer_linear_program(students, schedule, valuations=valuations)
    check_feasible(X, students, schedule)
    ilp = integer_linear_program(students, schedule, valuations=valuations)
    assert welfare(X, valuations) <= welfare(ilp, valuations)

    profile = bundle_size_profile(X, n)
    others = [
        ilp,
        round_robin(students, schedule, valuations=valuations),
        iterative_deferred_acceptance(
            students, schedule, valuations=valuations, required=valuations == 7
        ),
        yankee_swap(students, schedule, valuations=valuations),
    ]
    for other in others:
        assert profile >= bundle_size_profile(other, n)
    assert profile > bundle_size_profile(ilp, n)
