import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class IndexAnswer(BaseModel):
    element: str


class IndexProblem(BaseProblem):
    """Return the element at a given zero-based list index."""

    name = "Index"
    response_format = IndexAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return (
            f"You are given a list of {self.element_names[data_type]} and a zero-based index. Return the element at "
            "that index. Index 0 refers to the first element, index 1 to the second element, and so on."
        )

    def _field_description(self, data_type: str) -> str:
        return "The element at the given zero-based index, expressed as a single string."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        return self._element_answer_count(n, data_type)

    def generate_example(self, n: int, data_type: str) -> tuple[str, object]:
        lst = self.random_list(data_type, n, n)
        index = random.randrange(n)
        return f"List: {lst}\nIndex: {index}", lst[index]
