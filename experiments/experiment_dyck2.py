import random

from utils import DataType

from .experiment_base import BaseModel
from .experiment_dyck1 import DyckProblem


class Dyck2Answer(BaseModel):
    is_balanced: bool


class Dyck2Problem(DyckProblem):
    """Determine whether a string of round and square brackets is well matched and nested."""

    name = "Dyck2"
    response_format = Dyck2Answer
    data_types = (DataType.STRING,)
    pairs = {"(": ")", "[": "]"}

    def _task(self, data_type: str) -> str:
        return (
            "You are given a string of space-separated symbols containing two types of parentheses: round "
            "parentheses ( ) and square brackets [ ]. Determine whether every opening parenthesis or bracket "
            "has a matching closing symbol of the same type in the correct nesting order (i.e., is the string "
            "in the Dyck-2 language)."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if the entire sequence of parenthesis and bracket items is well matched and correctly nested, `false` otherwise."

    def _random_balanced(self, n: int) -> str:
        """Give each pair of a random Dyck-1 string a random bracket type."""
        out, stack = [], []
        for symbol in self._random_dyck1(n):
            if symbol == "(":
                kind = random.randrange(2)
                out.append("(["[kind])
                stack.append(")]"[kind])
            else:
                out.append(stack.pop())
        return "".join(out)

    def _replacement(self, symbol: str) -> str:
        return random.choice([other for other in "()[]" if other != symbol])
