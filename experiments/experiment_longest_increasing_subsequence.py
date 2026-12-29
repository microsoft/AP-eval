import bisect

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class LongestIncreasingSubsequenceAnswer(BaseModel):
    longest_strictly_increasing_subsequence_length: int


class LongestIncreasingSubsequenceProblem(BaseProblem):
    """Find the length of the longest strictly increasing subsequence of a list."""

    name = "LongestIncreasingSubsequence"
    response_format = LongestIncreasingSubsequenceAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a list of integers. Find the length of the longest subsequence such that every "
            "element is strictly greater than the previous one. A subsequence is formed by selecting elements "
            "from the list in order without changing their relative positions."
        )

    def _field_description(self, data_type: str) -> str:
        return "The length of the longest strictly increasing subsequence."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        low, high = self.int_range(n)
        return min(n, high - low + 1)

    @staticmethod
    def _lis_length(lst: list[int]) -> int:
        """Patience sorting, O(n log n)."""
        tails: list[int] = []
        for value in lst:
            position = bisect.bisect_left(tails, value)
            if position == len(tails):
                tails.append(value)
            else:
                tails[position] = value
        return len(tails)

    def generate_example(self, n: int, data_type: str) -> tuple[str, int]:
        lst = self.random_list(data_type, n, n)
        return f"List: {lst}", self._lis_length(lst)
