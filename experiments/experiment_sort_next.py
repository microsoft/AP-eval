import random
from collections import Counter

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class SortNextAnswer(BaseModel):
    next_element: str


class SortNextProblem(BaseProblem):
    """Given an unsorted list and a sorted prefix of it, find the next item in sorted order."""

    name = "SortNext"
    response_format = SortNextAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return (
            "You are given an unsorted list and the sorted prefix of that list (the smallest items, in "
            "ascending order). Find the item from the unsorted list that should appear next to continue the "
            "sorted prefix, i.e., in Python syntax, sorted(list)[len(sorted_prefix)]. Repeated elements count "
            f"separately.\n{self.ordering_instructions[data_type]}"
        )

    def _field_description(self, data_type: str) -> str:
        return "The next item, expressed as a single string."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        return self._element_answer_count(n, data_type)

    def _pool(self, n: int, data_type: str) -> list:
        """Return n // 4 + 1 distinct values, so each occurs about four times in a list of n."""
        count = n // 4 + 1
        values: set = set()
        for _ in range(1000 * count):
            values.add(self.random_element(data_type, n))
            if len(values) == count:
                return sorted(values)
        raise RuntimeError(f"Could not generate a SortNext {data_type} pool for n={n}")

    def generate_example(self, n: int, data_type: str) -> tuple[str, object]:
        # Values repeat, so the answer may be another copy of the prefix's last
        # item or the next larger value. Pick each case with equal probability
        # so neither guess beats chance.
        while True:
            full = sorted(random.choices(self._pool(n, data_type), k=n))
            repeats = [k for k in range(1, n) if full[k] == full[k - 1]]
            new_values = [k for k in range(1, n) if full[k] != full[k - 1]]
            if repeats and new_values:
                break
        index = random.choice(repeats if random.random() < 0.5 else new_values)
        prefix = full[:index]
        unsorted = full[:]
        random.shuffle(unsorted)
        assert full[index] == min((Counter(unsorted) - Counter(prefix)).elements())
        return f"Unsorted list: {unsorted}\nSorted prefix: {prefix}", full[index]
