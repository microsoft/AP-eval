import random
from collections import Counter

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class FindUniqueAnswer(BaseModel):
    unique: str


class FindUniqueProblem(BaseProblem):
    """Find the only element of a list that occurs once; every other value occurs at least twice."""

    name = "FindUnique"
    response_format = FindUniqueAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a list of items in which exactly one element occurs only once, and every other "
            "element occurs two or more times. Find the element that occurs exactly once."
        )

    def _field_description(self, data_type: str) -> str:
        return "The element that appears exactly once, expressed as a single string."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        return self._element_answer_count(n, data_type)

    def generate_example(self, n: int, data_type: str) -> tuple[str, object]:
        pool = self.distinct_elements(data_type, n, n)
        unique = pool[0]
        lst = [unique]
        # Fill with pairs of other values; an odd leftover gives the last pair a third copy.
        available = list(range(1, n))
        while len(lst) < n:
            if n - len(lst) == 1:
                lst.append(lst[-1])
            else:
                index = random.choice(available)
                available.remove(index)
                lst.extend([pool[index], pool[index]])
        random.shuffle(lst)
        assert [value for value, count in Counter(lst).items() if count == 1] == [unique]
        return f"List: {lst}", unique
