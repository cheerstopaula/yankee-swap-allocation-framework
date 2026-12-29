import numpy as np
import scipy

from fair.agent import BaseAgent
from fair.item import ScheduleItem


class IntegerLinearProgram:
    def __init__(self, agents: list[BaseAgent]):
        """
        Args:
            agents (list[BaseAgent]): Agents whose constraints define the program
        """
        self.agents = agents
        self.A = None
        self.b = None
        self.c = None
        self.bounds = None
        self.constraint = None
        # variables beyond the allocation, added by add_variables
        self.extra_lb = np.zeros(0)
        self.extra_ub = np.zeros(0)
        self.extra_integrality = np.zeros(0)

    def compile(self):
        """Create a single (block) constraint matrix for all agents

        Resulting block matrix A acts on an allocation vector that results from
        concatenating all allocation indicator vectors across all agents.

        Returns:
            IntegerLinearProgram: compiled IntegerLinearProgram
        """
        A_blocks = []
        bs = []
        for i, agent in enumerate(self.agents):
            valuation = agent.valuation.compile()
            A_block = [None] * len(self.agents)
            A_block[i] = valuation.constraints[0].to_sparse().A
            A_blocks.append(A_block)
            bs.append(valuation.constraints[0].to_sparse().b)

        self.A = scipy.sparse.bmat(A_blocks, format="csr")
        self.b = scipy.sparse.vstack(bs)

        return self

    def add_constraint(self, Ap, bp):
        """Augment constraints beyond those supplied by the agent

        Args:
            Ap (np.ndarray | scipy.sparse.matrix): Constraint matrix
            bp (np.ndarray | scipy.sparse.matrix): Limit vector

        Raises:
            AttributeError: Constraints cannot be formulated until the ILP is compiled
            AttributeError: Shapes of Ap and bp must be compatible
            AttributeError: Shapes of self.A and Ap must be compatible

        Returns:
            IntegerLinearProgram: ILP with augmented constraints
        """
        if self.A is None or self.b is None:
            raise AttributeError("IntegerLinearProgram must be compiled first")

        if Ap.shape[0] != bp.shape[0]:
            raise AttributeError("rows in Ap must match rows in bp")

        if Ap.shape[1] != self.A.shape[1]:
            raise AttributeError("columns in Ap must match columns in A")

        self.A = scipy.sparse.vstack([self.A, scipy.sparse.csr_matrix(Ap)])
        self.b = scipy.sparse.vstack([self.b, scipy.sparse.csr_matrix(bp)])

        return self

    def add_variables(self, count: int, lb=0, ub=1, integral=True):
        """Add variables beyond the allocation, such as indicators

        They are appended after the allocation variables, as columns of zeros in the
        constraints, so that add_constraint can then use them.

        Args:
            count (int): Number of variables to add
            lb (float, optional): Lower bound of the new variables. Defaults to 0.
            ub (float, optional): Upper bound of the new variables. Defaults to 1.
            integral (bool, optional): Whether the new variables are integers.
                Defaults to True.

        Raises:
            AttributeError: Variables cannot be added until the ILP is compiled

        Returns:
            np.ndarray: Indices of the new variables
        """
        if self.A is None or self.b is None:
            raise AttributeError("IntegerLinearProgram must be compiled first")

        start = self.A.shape[1]
        self.A = scipy.sparse.hstack(
            [self.A, scipy.sparse.csr_matrix((self.A.shape[0], count))], format="csr"
        )
        self.extra_lb = np.concatenate([self.extra_lb, np.full(count, lb)])
        self.extra_ub = np.concatenate([self.extra_ub, np.full(count, ub)])
        self.extra_integrality = np.concatenate(
            [self.extra_integrality, np.full(count, int(integral))]
        )

        return np.arange(start, start + count)

    def formulate(self, c):
        """Put previously compiled constraints into scipy optimization format, with
        objective c (to minimize) over all variables

        Raises:
            AttributeError: ILP cannot be formulated until it is compiled

        Returns:
            IntegerLinearProgram: self
        """
        if self.A is None or self.b is None:
            raise AttributeError("IntegerLinearProgram must be compiled first")

        n, m = self.A.shape
        num_allocation = m - len(self.extra_lb)
        self.c = c
        self.bounds = scipy.optimize.Bounds(
            np.concatenate([np.zeros(num_allocation), self.extra_lb]),
            np.concatenate([np.ones(num_allocation), self.extra_ub]),
        )
        self.constraint = scipy.optimize.LinearConstraint(
            self.A, ub=self.b.toarray().reshape((n,))
        )

        return self

    def formulateUSW(self, valuations=None):
        """Put previously compiled constraints into scipy optimization format, with
        utilitarian welfare as the objective

        Raises:
            AttributeError: ILP cannot be formulated until it is compiled

        Returns:
            IntegerLinearProgram: self
        """
        if self.A is None or self.b is None:
            raise AttributeError("IntegerLinearProgram must be compiled first")

        num_allocation = self.A.shape[1] - len(self.extra_lb)
        if valuations is None:
            c = -np.ones((num_allocation,))
        else:
            c = -valuations
        # no weight on variables beyond the allocation
        return self.formulate(np.concatenate([c, np.zeros(len(self.extra_lb))]))

    def solve(self, time_limit: float = None):
        """Solve using scipy.optimize.milp (Mixed Integer Linear Programming)

        With a time limit, the best solution found in time is returned, and
        self.mip_gap holds the solver's relative gap to the optimum (0 when optimal).

        Args:
            time_limit (float, optional): Time limit in seconds. Defaults to None (no
                limit).

        Raises:
            ValueError: Thrown if no optimal solutuion was found (or, with a time
                limit, no solution at all)

        Returns:
            np.ndarray: optimal allocation, followed by any added variables
        """
        num_allocation = self.A.shape[1] - len(self.extra_lb)
        options = {} if time_limit is None else {"time_limit": time_limit}
        res = scipy.optimize.milp(
            c=self.c,
            integrality=np.concatenate(
                [np.ones(num_allocation), self.extra_integrality]
            ),
            bounds=self.bounds,
            constraints=self.constraint,
            options=options,
        )

        if not res.success and (time_limit is None or res.x is None):
            raise ValueError("no optimal solution found")
        self.mip_gap = res.mip_gap

        return res.x

    def convert_allocation(self, X: type[np.ndarray | scipy.sparse.sparray]):
        """Convert an allocation matrix to a form that can be tested against constraints

        Args:
            X (type[np.ndarray  |  scipy.sparse.sparray]): Allocation matrix

        Raises:
            IndexError: There must exist at least one column in X for each agent

        Returns:
            scipy.sparse.csr_matrix: stacked allocation vector
        """
        if X.shape[1] < len(self.agents):
            raise IndexError(
                f"columns in allocation matrix: {X.shape[1]} cannot be less than agents: {len(self.agents)}"
            )

        return scipy.sparse.vstack(
            [scipy.sparse.csr_matrix(X[:, i]).T for i in range(len(self.agents))]
        )


class StudentAllocationProgram(IntegerLinearProgram):
    """An Integer Linear Program for allocating courses to students"""

    def __init__(self, students: list[BaseAgent], schedule: list[ScheduleItem]):
        """
        Args:
            students (list[BaseAgent]): Students whose constraints define the program
            schedule (list[ScheduleItem]): Items from which student preferences are constructed
        """
        self.schedule = schedule
        super().__init__(students)

    def compile(self):
        """Create a single (block) constraint matrix for all students

        Resulting block matrix A acts on an allocation vector that results from
        concatenating all allocation indicator vectors across all students. Beyond
        student linear constraints, also add capacity constraints for all courses
        in schedule.

        Returns:
            StudentAllocationProgram: compiled StudentAllocationProgram
        """
        super().compile()

        columns = self.A.shape[1]
        A = scipy.sparse.lil_matrix((len(self.schedule), columns), dtype=np.int64)
        b = scipy.sparse.lil_matrix((len(self.schedule), 1), dtype=np.int64)
        extents = [
            student.valuation.compile().constraints[0].extent for student in self.agents
        ]
        for row, item in enumerate(self.schedule):
            block_offset = 0
            for i in range(len(self.agents)):
                block_idx = block_offset + item.index
                A[row, block_idx] = 1
                block_offset += extents[i]
            b[row, 0] = item.capacity

        self.add_constraint(A.tocsr(), b.tocsr())

        return self


def student_constraints(agents: list[BaseAgent]):
    """Linear constraints A x <= b defining each student's feasible bundles

    Args:
        agents (list[BaseAgent]): Students, as passed to the allocation mechanisms

    Returns:
        list[tuple[scipy.sparse.csr_matrix, np.ndarray]]: One (A, b) pair per student,
        where x is the indicator vector of a bundle over all items
    """
    constraints = []
    for agent in agents:
        constraint = agent.student.valuation.compile().constraints[0].to_sparse()
        b = constraint.b
        b = b.toarray() if scipy.sparse.issparse(b) else np.asarray(b)
        constraints.append((scipy.sparse.csr_matrix(constraint.A), b.ravel()))

    return constraints


class StudentProblem:
    """One student's demand problem, restricted to the items they value

    Only items with positive value (and, optionally, available seats) can be part of an
    optimal bundle, so the problem keeps those columns and the constraint rows that
    involve them. Values are assumed to be integers, as with ratings.

    Args:
        utility (np.ndarray): Value of each item to the student
        A (scipy.sparse.csr_matrix): Student's constraint matrix over all items
        b (np.ndarray): Student's constraint limits
        available (np.ndarray, optional): Boolean mask of items that can be bought.
            Defaults to None (all items).
        capacities (np.ndarray, optional): Seats per item, used to break remaining ties
            in favor of larger items. Defaults to None (no such tie-breaking).
    """

    def __init__(self, utility, A, b, available=None, capacities=None):
        utility = np.asarray(utility, dtype=float)
        keep = utility > 0
        if available is not None:
            keep &= np.asarray(available, dtype=bool)
        self.num_items = len(utility)
        self.items = np.nonzero(keep)[0]
        self.utility = utility[self.items]
        A = scipy.sparse.csc_matrix(A)[:, self.items].tocsr()
        rows = A.getnnz(axis=1) > 0
        self.A = A[rows]
        self.b = np.asarray(b, dtype=float)[rows]
        self.capacities = (
            np.zeros(len(self.items))
            if capacities is None
            else np.asarray(capacities, dtype=float)[self.items]
        )

    def _solve(self, c, extra):
        if len(self.items) == 0:
            return np.zeros(0, dtype=int)
        res = scipy.optimize.milp(
            c=c,
            integrality=np.ones(len(self.items)),
            bounds=scipy.optimize.Bounds(0, 1),
            constraints=[scipy.optimize.LinearConstraint(self.A, ub=self.b), extra],
            # exact optima: the default relative gap can miss the cheapest best bundle
            options={"mip_rel_gap": 0},
        )
        if res.x is None:
            return None
        return np.round(res.x).astype(int)

    def full(self, x):
        """Indicator vector over all items for a bundle of the restricted items"""
        bundle = np.zeros(self.num_items, dtype=int)
        bundle[self.items] = x
        return bundle

    def demand(self, prices, budget):
        """Best affordable bundle; among best bundles, the cheapest; then the largest

        Ties in value are broken by price, then by total capacity of the bundle. The
        capacity term cannot outweigh a price difference of 0.001 or more, which holds
        when prices move in steps of at least 0.001, as in aceei.

        Args:
            prices (np.ndarray): Price of each item (all items)
            budget (float): Budget

        Raises:
            ValueError: Thrown if no optimal bundle was found

        Returns:
            np.ndarray: Indicator vector of the demanded bundle over all items
        """
        p = np.asarray(prices, dtype=float)[self.items]
        # a price term smaller than any value difference of 1 picks the cheapest best
        # bundle, and a capacity term smaller than any price difference of 0.001 then
        # picks the largest
        price_weight = 1.0 / (1.0 + p.sum())
        capacity_weight = price_weight * 1e-3 / (1.0 + self.capacities.sum())
        c = -self.utility + price_weight * p - capacity_weight * self.capacities
        x = self._solve(
            c, scipy.optimize.LinearConstraint(p.reshape(1, -1), ub=budget + 1e-9)
        )
        if x is not None and p @ x > budget + 1e-9:
            # HiGHS tolerates constraint violations of about 1e-6; resolve with a margin
            x = self._solve(
                c, scipy.optimize.LinearConstraint(p.reshape(1, -1), ub=budget - 1e-6)
            )
        if x is None:
            raise ValueError("no optimal bundle found")
        return self.full(x)

    def next_improvement(self, prices, value):
        """Cheapest bundle worth at least value + 1, or None if there is none

        Its price is the smallest budget at which the student's demand improves on a
        bundle of the given value.

        Args:
            prices (np.ndarray): Price of each item (all items)
            value (float): Value of the current bundle

        Returns:
            np.ndarray | None: Indicator vector over all items, or None
        """
        p = np.asarray(prices, dtype=float)[self.items]
        x = self._solve(
            p,
            scipy.optimize.LinearConstraint(self.utility.reshape(1, -1), lb=value + 1),
        )
        return None if x is None else self.full(x)

    def max_bundle_size(self):
        """Largest number of the restricted items in a feasible bundle

        Returns:
            int: Size of the largest bundle that satisfies the student's constraints
        """
        if len(self.items) == 0:
            return 0
        res = scipy.optimize.milp(
            c=-np.ones(len(self.items)),
            integrality=np.ones(len(self.items)),
            bounds=scipy.optimize.Bounds(0, 1),
            constraints=[scipy.optimize.LinearConstraint(self.A, ub=self.b)],
            options={"mip_rel_gap": 0},
        )
        return int(round(-res.fun))

    def best_within(self, bundle):
        """Value of the student's best feasible subset of a bundle

        This is the student's value for another student's bundle when checking envy, as
        in fair.fairness_metrics.EF_violations_responses.

        Args:
            bundle (np.ndarray): Indicator vector over all items

        Returns:
            float: Value of the best subset that satisfies the student's constraints
        """
        idx = np.nonzero(np.asarray(bundle)[self.items] > 0)[0]
        if len(idx) == 0:
            return 0.0
        if len(idx) <= 16:
            subsets = (np.arange(2 ** len(idx))[:, None] >> np.arange(len(idx))) & 1
            A = self.A[:, idx].toarray()
            feasible = np.all(subsets @ A.T <= self.b + 1e-9, axis=1)
            return float((subsets[feasible] @ self.utility[idx]).max())

        res = scipy.optimize.milp(
            c=-self.utility,
            integrality=np.ones(len(self.items)),
            bounds=scipy.optimize.Bounds(0, np.isin(np.arange(len(self.items)), idx)),
            constraints=[scipy.optimize.LinearConstraint(self.A, ub=self.b)],
            options={"mip_rel_gap": 0},
        )
        return float(self.utility @ np.round(res.x))
