import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class Match2Answer(BaseModel):
    match2_pair_exists: bool


class Match2Problem(BaseProblem):
    """Determine whether some list element y satisfies X + y = 0.

    For integer pairs both components must sum to zero with the same element;
    negatives are full of elements that match only one component.
    """

    name = "Match2"
    response_format = Match2Answer
    data_types = (DataType.INTEGER, DataType.INTEGER_TUPLE)

    def _task(self, data_type: str) -> str:
        if data_type == "integer":
            match = "A match is an element y such that X + y = 0."
        else:
            match = (
                "A match is a single element y whose two components each sum to zero with the corresponding "
                "component of X: X[0] + y[0] = 0 AND X[1] + y[1] = 0. Matching components from different list "
                "elements does not count."
            )
        return f"You are given a list and a target X. The list elements and X are {self.element_names[data_type]}.\n{match}"

    def _field_description(self, data_type: str) -> str:
        return "`true` if at least one matching element exists, `false` otherwise."

    @staticmethod
    def _format(lst: list, x: object) -> str:
        return f"List: {lst}\nX: {x}"

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        if data_type == "integer":
            return self._integer_pair(n)
        positive = self._integer_tuple(n, with_match=True)
        negative = self._integer_tuple(n, with_match=False)
        return positive, negative

    def _integer_pair(self, n: int) -> tuple[str, str]:
        # False: values from [-n, n] except -x.
        x = random.randint(-n, n)
        lst = random.choices([y for y in range(-n, n + 1) if y != -x], k=n)
        random.shuffle(lst)
        negative = self._format(lst, x)

        # True: a random list, with x chosen to match one of its elements.
        lst = [random.randint(-n, n) for _ in range(n)]
        x = -lst[random.randint(0, n - 1)]
        random.shuffle(lst)
        positive = self._format(lst, x)
        return positive, negative

    def _integer_tuple(self, n: int, with_match: bool) -> str:
        """Alternate tuples matching only X's first or only its second component, plus the full match if wanted."""
        x = (random.randint(-n, n), random.randint(-n, n))
        t0, t1 = -x[0], -x[1]
        lst = []
        for k in range(n - with_match):
            other = random.randint(-n, n)
            while other == (t1 if k % 2 == 0 else t0):
                other = random.randint(-n, n)
            lst.append((t0, other) if k % 2 == 0 else (other, t1))
        if with_match:
            lst.append((t0, t1))
        random.shuffle(lst)
        assert ((t0, t1) in lst) == with_match
        return self._format(lst, x)
