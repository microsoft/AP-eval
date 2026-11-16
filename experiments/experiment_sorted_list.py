import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class SortedListAnswer(BaseModel):
    is_sorted: bool


class SortedListProblem(BaseProblem):
    """Determine whether a list is in non-decreasing order."""

    name = "SortedList"
    response_format = SortedListAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return (
            f"You are given a list of {self.element_names[data_type]}. Determine if the list is sorted in "
            "non-decreasing order from left to right, i.e., every element is less than or equal to the element "
            f"that follows it. {self.ordering_instructions[data_type]}"
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if the list is in non-decreasing order, `false` otherwise."

    @staticmethod
    def _is_sorted(lst: list) -> bool:
        return all(a <= b for a, b in zip(lst, lst[1:]))

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        positive = f"List: {sorted(self.random_list(data_type, n, n))}"

        # False: a sorted list with two random positions swapped (redrawn if the swap changes nothing).
        while True:
            lst = sorted(self.random_list(data_type, n, n))
            i, j = random.sample(range(n), 2)
            lst[i], lst[j] = lst[j], lst[i]

            if not self._is_sorted(lst):
                negative = f"List: {lst}"
                return positive, negative
