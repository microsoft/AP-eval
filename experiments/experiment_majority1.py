import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class Majority1Answer(BaseModel):
    majority_1s: bool


class Majority1Problem(BaseProblem):
    """Determine whether a list of bits has a strict majority of 1s."""

    name = "Majority1"
    response_format = Majority1Answer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return "Consider the given list of 1s and 0s. Does it have a strict majority of 1s?"

    def _field_description(self, data_type: str) -> str:
        return "`true` if the list has strictly more 1s than 0s, `false` otherwise."

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        # The smallest possible majority of 1s, then of 0s.
        majority = n // 2 + 1
        examples = []
        for bit in (1, 0):
            bits = [bit] * majority + [1 - bit] * (n - majority)
            random.shuffle(bits)
            examples.append(f"List: {bits}")
        return tuple(examples)
