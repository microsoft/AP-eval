import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class ParityAnswer(BaseModel):
    has_even_parity: bool


class ParityProblem(BaseProblem):
    """Determine whether a list of bits has an even number of 1s."""

    name = "Parity"
    response_format = ParityAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return "Consider the given list of 1s and 0s. Determine if the list has an even number of 1s."

    def _field_description(self, data_type: str) -> str:
        return "`true` if the list has an even number of 1s, `false` otherwise."

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        # About half the bits are 1 in both cases: n // 2 or n // 2 + 1, whichever has the needed parity.
        examples = []
        for parity in (0, 1):
            ones = n // 2 if (n // 2) % 2 == parity else n // 2 + 1
            bits = [1] * ones + [0] * (n - ones)
            random.shuffle(bits)
            examples.append(f"List: {bits}")
        return tuple(examples)
