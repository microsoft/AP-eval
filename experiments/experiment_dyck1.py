import random
from typing import ClassVar

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class Dyck1Answer(BaseModel):
    is_balanced: bool


class DyckProblem(BaseProblem):
    """Determine whether a bracket string is well matched.

    ``n`` is the number of bracket pairs, so strings have 2n symbols. Negatives
    corrupt a random well-matched string by swapping two symbols or replacing
    one; the first and last symbols are never changed.
    """

    pairs: ClassVar[dict[str, str]]  # opening symbol -> closing symbol

    def _is_balanced(self, s: str) -> bool:
        closers = set(self.pairs.values())
        stack = []
        for symbol in s:
            if symbol in self.pairs:
                stack.append(self.pairs[symbol])
            elif symbol not in closers or not stack or stack.pop() != symbol:
                return False
        return not stack

    @staticmethod
    def _random_dyck1(n: int) -> str:
        """Uniform random well-matched string of n "(" ")" pairs (cycle lemma)."""
        steps = [1] * n + [-1] * (n + 1)
        random.shuffle(steps)
        balance = minimum = cut = 0
        for i, step in enumerate(steps, start=1):
            balance += step
            if balance < minimum:
                minimum, cut = balance, i
        steps = steps[cut:] + steps[:cut]
        return "".join("(" if step == 1 else ")" for step in steps[:-1])

    def _random_balanced(self, n: int) -> str:
        raise NotImplementedError

    def _replacement(self, symbol: str) -> str:
        """Return a different symbol to put in place of ``symbol``."""
        raise NotImplementedError

    def _swap(self, s: str) -> str:
        while self._is_balanced(s):
            i, j = random.sample(range(1, len(s) - 1), 2)
            chars = list(s)
            chars[i], chars[j] = chars[j], chars[i]
            s = "".join(chars)
        return s

    def _flip(self, s: str) -> str:
        i = random.randrange(1, len(s) - 1)
        return s[:i] + self._replacement(s[i]) + s[i + 1:]

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        balanced = self._random_balanced(n)
        corrupt = random.choice((self._swap, self._flip))
        unbalanced = corrupt(self._random_balanced(n))
        assert self._is_balanced(balanced) and not self._is_balanced(unbalanced)
        return f"String: {' '.join(balanced)}", f"String: {' '.join(unbalanced)}"


class Dyck1Problem(DyckProblem):
    """Determine whether a string of round parentheses is well matched."""

    name = "Dyck1"
    response_format = Dyck1Answer
    data_types = (DataType.STRING,)
    pairs = {"(": ")"}

    def _task(self, data_type: str) -> str:
        return (
            "You are given a string of space-separated opening and closing parentheses. Determine whether "
            "every opening parenthesis has a matching closing parenthesis in the correct order (i.e., is "
            "the string in the Dyck-1 language)."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if the entire sequence of parenthesis items is well matched, `false` otherwise."

    def _random_balanced(self, n: int) -> str:
        return self._random_dyck1(n)

    def _replacement(self, symbol: str) -> str:
        return ")" if symbol == "(" else "("
