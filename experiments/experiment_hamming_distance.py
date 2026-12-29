import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class HammingDistanceAnswer(BaseModel):
    hamming_distance: int


class HammingDistanceProblem(BaseProblem):
    """Count the positions where two random bit lists differ."""

    name = "HammingDistance"
    response_format = HammingDistanceAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given two equal-length lists, each consisting of binary entries (0 or 1). Compute the "
            "Hamming distance, i.e., the number of positions in which the corresponding elements are not equal."
        )

    def _field_description(self, data_type: str) -> str:
        return "The number of positions where the two lists differ."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        return n + 1

    def generate_example(self, n: int, data_type: str) -> tuple[str, int]:
        lst1 = [random.randint(0, 1) for _ in range(n)]
        lst2 = [random.randint(0, 1) for _ in range(n)]
        return f"List 1: {lst1}\nList 2: {lst2}", sum(a != b for a, b in zip(lst1, lst2))
