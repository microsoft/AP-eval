import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class MinAnswer(BaseModel):
    min: int


class MinProblem(BaseProblem):
    """Find the minimum of a list of positive integers."""

    name = "Min"
    response_format = MinAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return "You are given a list of integers. Find the minimum value in the list."

    def _field_description(self, data_type: str) -> str:
        return "The minimum value in the list."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        # Upper bound on distinct candidates within an input.
        return n

    def random_int(self, n: int) -> int:
        """Positive integers from a Gaussian with mean 5n and sd n.

        Unlike a uniform range, this has no fixed bound for the minimum to sit
        on, so the minimum varies between examples. Values below 1 (about five
        standard deviations below the mean) are redrawn.
        """
        while (value := round(random.gauss(5 * n, n))) < 1:
            pass
        return value

    def generate_example(self, n: int, data_type: str) -> tuple[str, int]:
        lst = self.random_list(data_type, n, n)
        return f"List: {lst}", min(lst)
