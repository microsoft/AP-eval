from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class LargestDiffAnswer(BaseModel):
    largest_diff: int


class LargestDiffProblem(BaseProblem):
    """Find the largest list[j] - list[i] with j > i, or 0 if the list never increases."""

    name = "LargestDiff"
    response_format = LargestDiffAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a list of integers. Find the maximum difference between two elements such that the "
            "smaller element appears before the larger element in the list. Specifically, find the maximum value "
            "of list[j] - list[i] where j > i. If no such positive difference exists (e.g., the list is "
            "non-increasing), return 0."
        )

    def _field_description(self, data_type: str) -> str:
        return "The maximum positive difference list[j] - list[i] where j > i, or 0 if none exists."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        low, high = self.int_range(n)
        return high - low + 1

    @staticmethod
    def _largest_diff(lst: list[int]) -> int:
        smallest, best = lst[0], 0
        for value in lst[1:]:
            best = max(best, value - smallest)
            smallest = min(smallest, value)
        return best

    def generate_example(self, n: int, data_type: str) -> tuple[str, int]:
        lst = self.random_list(data_type, n, n)
        return f"List: {lst}", self._largest_diff(lst)
