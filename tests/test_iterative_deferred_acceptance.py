import itertools

import numpy as np
import pytest

from fair.allocation import (
    deferred_acceptance,
    initialize_allocation_matrix,
    iterative_deferred_acceptance,
    round_robin,
)
from fair.optimization import student_constraints


def contested_instance(course_instance, compatible=False):
    """Two students and two sections, j < k, that both students desire, with one seat
    each and value 7 to both; all their other values are at most 6. With compatible=True,
    the second student can take both sections (different courses, no time conflict)"""
    students, schedule, valuations = course_instance(10, capacity_scale=0.5)
    for a, b in itertools.combinations(range(len(students)), 2):
        shared = sorted(
            set(students[a].get_desired_items_indexes(schedule))
            & set(students[b].get_desired_items_indexes(schedule))
        )
        for j, k in itertools.combinations(shared, 2):
            if (
                compatible
                and students[b].marginal_contribution([schedule[j]], schedule[k]) <= 0
            ):
                continue
            values = np.minimum(valuations[[a, b]], 6)
            values[:, [j, k]] = 7
            schedule[j].capacity = schedule[k].capacity = 1
            return [students[a], students[b]], schedule, values, j, k
    raise ValueError("no contested sections found")


@pytest.mark.parametrize("seed, capacity_scale", [(0, 0.02), (0, 0.1), (1, 0.02)])
@pytest.mark.parametrize("valued", [True, False])
def test_matches_round_robin(seed, capacity_scale, valued, course_instance):
    """Without requirements, every section ranks students in the same order, and each
    round of deferred acceptance gives what a round of round_robin gives"""
    students, schedule, valuations = course_instance(
        30, seed=seed, capacity_scale=capacity_scale
    )
    valuations = valuations if valued else None
    X = iterative_deferred_acceptance(students, schedule, valuations=valuations)
    assert np.array_equal(X, round_robin(students, schedule, valuations=valuations))


def test_required_student_displaces_higher_priority(course_instance):
    """Both students want the same one-seat section most; the first student in the order
    gets it, unless the second one marked it as required"""
    students, schedule, values, j, _ = contested_instance(course_instance)
    X = iterative_deferred_acceptance(students, schedule, valuations=values)
    assert X[j, 0] == 1 and X[j, 1] == 0

    required = np.zeros(values.shape, dtype=bool)
    required[1, j] = True
    X = iterative_deferred_acceptance(
        students, schedule, valuations=values, required=required
    )
    assert X[j, 0] == 0 and X[j, 1] == 1


def test_seats_are_kept_between_iterations(course_instance):
    """The second student marked both sections as required and gets j in the first
    iteration, while the first student, who wants k most, gets k. In the second iteration
    k is no longer available, so the requirement does not take the seat back"""
    students, schedule, values, j, k = contested_instance(
        course_instance, compatible=True
    )
    values[0, j] = 0
    required = np.zeros(values.shape, dtype=bool)
    required[1, [j, k]] = True
    X = iterative_deferred_acceptance(
        students, schedule, valuations=values, required=required
    )
    assert X[j, 1] == 1 and X[k, 0] == 1 and X[k, 1] == 0


@pytest.mark.parametrize("valued", [True, False])
def test_clean_bundles(valued, course_instance):
    """Capacities hold, every bundle is feasible and only has sections the student
    values, and no student could still add a section with seats left"""
    num_students = 30
    students, schedule, valuations = course_instance(num_students, capacity_scale=0.02)
    required = valuations == 7
    X = iterative_deferred_acceptance(
        students, schedule, valuations=valuations if valued else None, required=required
    )
    allocation, remaining = X[:, :num_students], X[:, num_students]
    capacities = np.array([item.capacity for item in schedule])
    assert np.all(remaining >= 0)
    assert np.array_equal(remaining, capacities - allocation.sum(axis=1))

    for i, (A, b) in enumerate(student_constraints(students)):
        assert np.all(A @ allocation[:, i] <= b)
        desired = students[i].get_desired_items_indexes(schedule)
        taken = np.nonzero(allocation[:, i])[0]
        assert set(taken) <= set(desired)
        if valued:
            assert np.all(valuations[i, taken] > 0)
        bundle = [schedule[j] for j in taken]
        for j in desired:
            if remaining[j] > 0 and j not in taken:
                value = students[i].marginal_contribution(bundle, schedule[j])
                if valued:
                    value *= valuations[i, j]
                assert value <= 0


def test_each_iteration(course_instance):
    """Each iteration gives every student at most one section, and the matching is
    stable: a student who did not get a section they rank higher than what they got
    (or did not get anything) only lost it because it is full of students the section
    ranks ahead of them"""
    num_students = 30
    students, schedule, valuations = course_instance(num_students, capacity_scale=0.02)
    required = valuations == 7
    X = initialize_allocation_matrix(schedule, students)
    desired = [student.get_desired_items_indexes(schedule) for student in students]

    def priority(i, j):
        return i - num_students * required[i, j]

    while True:
        before = X.copy()
        X, assigned = deferred_acceptance(
            students, schedule, X, desired, valuations, required
        )
        new = X[:, :num_students] - before[:, :num_students]
        assert assigned == new.sum()
        assert np.all(new.sum(axis=0) <= 1)
        if assigned == 0:
            break

        for i, student in enumerate(students):
            bundle = [schedule[j] for j in np.nonzero(before[:, i])[0]]
            ranking = sorted(
                (
                    j
                    for j in desired[i]
                    if before[j, num_students] > 0
                    and student.marginal_contribution(bundle, schedule[j])
                    * valuations[i, j]
                    > 0
                ),
                key=lambda j: (-valuations[i, j], j),
            )
            got = np.nonzero(new[:, i])[0]
            better = ranking[: ranking.index(got[0])] if len(got) else ranking
            for j in better:
                assert X[j, num_students] == 0
                holders = np.nonzero(new[j])[0]
                assert all(priority(h, j) < priority(i, j) for h in holders)
