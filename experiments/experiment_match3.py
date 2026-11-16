import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class Match3Answer(BaseModel):
    match3_pair_exists: bool


class Match3Problem(BaseProblem):
    """Determine whether two list elements Y, Z at distinct positions satisfy X + Y + Z = 0.

    For integer pairs, both components must sum to zero using the same two
    elements.
    """

    name = "Match3"
    response_format = Match3Answer
    data_types = (DataType.INTEGER, DataType.INTEGER_TUPLE)

    def _task(self, data_type: str) -> str:
        if data_type == "integer":
            match = "A match satisfies X + Y + Z = 0."
        else:
            match = (
                "A match satisfies X[0] + Y[0] + Z[0] = 0 AND X[1] + Y[1] + Z[1] = 0. Both equations must use "
                "the same two list positions; matching the two components with different pairs of positions "
                "does not count."
            )
        return (
            f"Consider the given list and a target X. The list elements and X are {self.element_names[data_type]}. "
            "Determine whether there exist two elements Y and Z in the list at distinct positions that sum to "
            f"zero with X.\n{match}"
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if such a pair of list elements exists, `false` otherwise."

    @staticmethod
    def _has_pair(lst: list, x) -> bool:
        if isinstance(x, tuple):
            return any(
                lst[i][0] + lst[j][0] + x[0] == 0 and lst[i][1] + lst[j][1] + x[1] == 0
                for i in range(len(lst)) for j in range(i + 1, len(lst))
            )
        return any(lst[i] + lst[j] + x == 0 for i in range(len(lst)) for j in range(i + 1, len(lst)))

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        if data_type == "integer":
            positive, negative, x = self._integer_lists(n)
            x_pos = x_neg = x
        else:
            positive, x_pos = self._tuples_with_pair(n)
            negative, x_neg = self._tuples_without_pair(n)
        assert self._has_pair(positive, x_pos) and not self._has_pair(negative, x_neg)
        return f"List: {positive}\nX: {x_pos}", f"List: {negative}\nX: {x_neg}"

    # --- Integers ----------------------------------------------------------------

    @staticmethod
    def _extend_without_pair(lst: list[int], target: int, allowed: set, count: int, fresh: bool = False) -> None:
        """Append ``count`` values so no two list values sum to ``target``.

        Each added value removes its counterpart ``target - val`` from ``allowed``,
        so later values can never complete a pair with it. With ``fresh``, only
        values not already in ``lst`` are drawn.
        """
        for _ in range(count):
            choices = allowed - set(lst) if fresh else allowed
            val = random.choice(sorted(choices))
            lst.append(val)
            allowed.discard(target - val)

    def _integer_lists(self, n: int) -> tuple[list[int], list[int], int]:
        """Return (positive, negative, x) sharing x and n - 2 list values.

        Both lists start from the same n - 2 values with no matching pair, then
        add two values that do not already occur. The positive adds a pair
        (a, b) with a + b + x == 0, so it has exactly one matching pair; the
        negative adds two values that match nothing.
        """
        for _ in range(1000):
            x = random.randint(-n, n)
            target = -x  # a pair (a, b) matches iff a + b == target
            allowed = set(range(-n, n + 1))
            base: list[int] = []
            self._extend_without_pair(base, target, allowed, n - 2)
            present = set(base)
            candidates = [
                a for a in range(max(-n, target - n), min(n, target + n) + 1)
                if a not in present and target - a not in present
            ]
            if not candidates:
                continue
            a = random.choice(candidates)
            positive = base + [a, target - a]
            negative = base.copy()
            self._extend_without_pair(negative, target, allowed, 2, fresh=True)
            random.shuffle(positive)
            random.shuffle(negative)
            return positive, negative, x
        raise RuntimeError(f"Could not generate a Match3 integer pair for n={n}")

    @staticmethod
    def _with_injected_pair(n: int) -> tuple[list[int], int]:
        """Return (values in [-n, n], x) with one pair summing to -x injected at random positions."""
        x = random.randint(-n, n)
        lst = [random.randint(-n, n) for _ in range(n)]
        i, j = random.sample(range(n), 2)
        a = random.randint(max(-n, -n - x), min(n, n - x))
        lst[i], lst[j] = a, -(a + x)
        random.shuffle(lst)
        return lst, x

    # --- Integer pairs -----------------------------------------------------------

    def _tuples_with_pair(self, n: int) -> tuple[list[tuple[int, int]], tuple[int, int]]:
        x = (random.randint(-n, n), random.randint(-n, n))
        lst = [(random.randint(-n, n), random.randint(-n, n)) for _ in range(n)]
        i, j = random.sample(range(n), 2)
        a = (
            random.randint(max(-n, -n - x[0]), min(n, n - x[0])),
            random.randint(max(-n, -n - x[1]), min(n, n - x[1])),
        )
        lst[i], lst[j] = a, (-a[0] - x[0], -a[1] - x[1])
        random.shuffle(lst)
        return lst, x

    def _tuples_without_pair(self, n: int) -> tuple[list[tuple[int, int]], tuple[int, int]]:
        """Each component has a matching pair, but never at the same two positions."""
        for _ in range(1000):
            first, x0 = self._with_injected_pair(n)
            second, x1 = self._with_injected_pair(n)
            lst, x = list(zip(first, second)), (x0, x1)
            if not self._has_pair(lst, x):
                return lst, x
        raise RuntimeError(f"Could not generate a Match3 tuple negative for n={n}")
