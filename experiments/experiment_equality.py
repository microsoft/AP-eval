import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class EqualityAnswer(BaseModel):
    is_equal: bool


class EqualityProblem(BaseProblem):
    """Determine whether two lists are identical."""

    name = "Equality"
    response_format = EqualityAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return "Consider the two given lists. Determine if the two lists are exactly the same (same elements in the same order)."

    def _field_description(self, data_type: str) -> str:
        return "`true` if the two lists are exactly the same, `false` otherwise."

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        # True: the lists are identical.
        lst1 = self.random_list(data_type, n, n)
        lst2 = lst1.copy()
        positive = f"List 1: {lst1}\nList 2: {lst2}"

        # False: the lists differ in exactly one position.
        # Ensure that the differing element is actually different from the original.
        index = random.randint(0, n - 1)
        while lst2[index] == lst1[index]:
            lst2[index] = self.random_element(data_type, n)
        negative = f"List 1: {lst1}\nList 2: {lst2}"

        return positive, negative
