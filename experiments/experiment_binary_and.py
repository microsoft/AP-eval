import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class BinaryAndAnswer(BaseModel):
    is_one: bool


class BinaryAndProblem(BaseProblem):
    """Determine whether the AND of a list of bits is 1."""

    name = "BinaryAnd"
    response_format = BinaryAndAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return "Consider the given list of binary values (0s and 1s). Does the AND of all elements evaluate to 1?"

    def _field_description(self, data_type: str) -> str:
        return "`true` if AND of all elements is 1, `false` otherwise."

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        # The hardest cases: all ones, and all ones except a single zero.
        bits = [1] * n
        positive = f"List: {bits}"
        bits[random.randint(0, n - 1)] = 0
        negative = f"List: {bits}"
        
        return positive, negative
