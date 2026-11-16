import random
from collections import Counter

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class AllDuplicatesAnswer(BaseModel):
    all_duplicates: bool


class AllDuplicatesProblem(BaseProblem):
    """Determine whether every element of a list occurs more than once."""

    name = "AllDuplicates"
    response_format = AllDuplicatesAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return "Consider the given list of elements. Determine if every element in the list appears more than once."

    def _field_description(self, data_type: str) -> str:
        return "`true` if every element in the list appears more than once, `false` otherwise."

    @staticmethod
    def _all_duplicated(lst: list) -> bool:
        return all(count > 1 for count in Counter(lst).values())

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        # True: each of n // 2 distinct values twice, plus a third copy of one if n is odd.
        lst = self.distinct_elements(data_type, n // 2, n) * 2
        while len(lst) < n:
            lst.append(lst[random.randint(0, len(lst) - 1)])
        random.shuffle(lst)
        assert self._all_duplicated(lst)
        positive = f"List: {lst}"

        # False: drop one copy and add a new value, leaving two values that occur once.
        lst.pop(random.randint(0, len(lst) - 1))
        while (value := self.random_element(data_type, n)) in lst:
            pass
        lst.append(value)
        random.shuffle(lst)
        assert not self._all_duplicated(lst)
        negative = f"List: {lst}"
        
        return positive, negative
