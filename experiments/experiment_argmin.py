from utils import DataType

from .experiment_base import BaseModel, BaseProblem
from .experiment_min import MinProblem


class ArgMinAnswer(BaseModel):
    index: int


class ArgMinProblem(BaseProblem):
    """Find the index of a list's minimum; ties go to the leftmost occurrence."""

    name = "ArgMin"
    response_format = ArgMinAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a list of integers, indexed starting at 0. Find the index (position) of the "
            "minimum value in the list. If the minimum value appears more than once, return the index of "
            "its first (leftmost) occurrence."
        )

    def _field_description(self, data_type: str) -> str:
        return "The 0-based index of the first occurrence of the minimum value in the list."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        return n

    def random_int(self, n: int) -> int:
        return MinProblem.random_int(self, n)  # the same positive values as Min

    def generate_example(self, n: int, data_type: str) -> tuple[str, int]:
        lst = self.random_list(data_type, n, n)
        return f"List: {lst}", lst.index(min(lst))
