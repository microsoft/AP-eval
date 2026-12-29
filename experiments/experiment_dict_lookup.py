import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class DictLookupAnswer(BaseModel):
    value: str


class DictLookupProblem(BaseProblem):
    """Return the value stored under a key in a dictionary of n entries."""

    name = "DictLookup"
    response_format = DictLookupAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a dictionary and a key. Return the value associated with that key. "
            "The key is guaranteed to be present in the dictionary."
        )

    def _field_description(self, data_type: str) -> str:
        return "The value associated with the given key, expressed as a single string."

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        return self._element_answer_count(n, data_type)

    def generate_example(self, n: int, data_type: str) -> tuple[str, object]:
        # Keys and values share one distribution, so values also look like keys.
        dictionary: dict = {}
        for _ in range(1000 * n):
            key = self.random_element(data_type, n)
            if key not in dictionary:
                dictionary[key] = self.random_element(data_type, n)
                if len(dictionary) == n:
                    break
        else:
            raise RuntimeError(f"Could not generate {n} distinct DictLookup keys")
        
        key = random.choice(list(dictionary))
        return f"Dictionary: {dictionary}\nKey: {key!r}", dictionary[key]
