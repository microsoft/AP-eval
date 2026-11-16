import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class AllUniqueAnswer(BaseModel):
    all_unique: bool


class AllUniqueProblem(BaseProblem):
    """Determine whether every element of a list occurs exactly once."""

    name = "AllUnique"
    response_format = AllUniqueAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return "Consider the given list of elements. Determine if every element in the list appears exactly once."

    def _field_description(self, data_type: str) -> str:
        return "`true` if every element in the list appears exactly once, `false` otherwise."

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        # True: all elements are distinct.
        lst = self.distinct_elements(data_type, n, n)
        random.shuffle(lst)
        positive = f"List: {lst}"

        # False: a single duplicated value.
        lst[0] = lst[1]
        random.shuffle(lst)
        assert len(set(lst)) == n - 1
        negative = f"List: {lst}"

        return positive, negative
