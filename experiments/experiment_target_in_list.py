import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class TargetInListAnswer(BaseModel):
    target_is_in_list: bool


class TargetInListProblem(BaseProblem):
    """Determine whether a target occurs in a list.

    When present, the target occurs exactly once, in the middle third of the list.
    """

    name = "TargetInList"
    response_format = TargetInListAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return "Consider the given list of elements and a target element. Determine if the target element is in the list."

    def _field_description(self, data_type: str) -> str:
        return "`true` if the target element is in the list, `false` otherwise."

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        lst = self.random_list(data_type, n, n)
        target = self.random_element(data_type, n)
        for position in range(n):
            while lst[position] == target:
                lst[position] = self.random_element(data_type, n)
        lst[random.randint(n // 3, 2 * n // 3)] = target
        positive = f"List: {lst}\nTarget: {target!r}"

        # False: remove the target and add another value.
        lst.remove(target)
        while (value := self.random_element(data_type, n)) == target:
            pass
        lst.append(value)
        random.shuffle(lst)
        negative = f"List: {lst}\nTarget: {target!r}"

        return positive, negative
