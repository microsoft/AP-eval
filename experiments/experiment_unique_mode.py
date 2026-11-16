import random
from collections import Counter

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class UniqueModeAnswer(BaseModel):
    has_unique_mode: bool


class UniqueModeProblem(BaseProblem):
    """Determine whether a list has a single most frequent value."""

    name = "UniqueMode"
    response_format = UniqueModeAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a list of integers. Determine if there exists a unique mode, i.e., exactly one "
            "integer that occurs more frequently than all others."
        )

    def _field_description(self, data_type: str) -> str:
        return (
            "`true` if there is exactly one element with the strictly highest frequency, `false` otherwise "
            "(e.g., if two or more elements are tied for the highest frequency)."
        )

    @staticmethod
    def _has_unique_mode(lst: list[int]) -> bool:
        counts = sorted(Counter(lst).values(), reverse=True)
        return len(counts) == 1 or counts[0] > counts[1]

    def _random_list(self, n: int, unique_mode: bool) -> list[int]:
        """Rejection-sample uniform values in [0, n // 2] until the list has (or lacks) a unique mode."""
        while True:
            lst = [random.randint(0, n // 2) for _ in range(n)]
            if self._has_unique_mode(lst) == unique_mode:
                return lst

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        positive = self._random_list(n, True)
        negative = self._random_list(n, False)
        return f"List: {positive}", f"List: {negative}"
