import itertools
import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem

IDENTITY = (1, 2, 3, 4, 5)
PERMUTATIONS = list(itertools.permutations(IDENTITY))


class S5WordAnswer(BaseModel):
    is_identity: bool


class S5WordProblem(BaseProblem):
    """Determine whether applying a sequence of permutations of 1..5 in order returns every number to itself.

    n is the number of permutations, each in one-line notation. True examples
    are uniformly random sequences whose composition is the identity. Each
    trial's False example replaces one permutation with a different one of the
    same parity, so the two differ in one permutation and the False composition
    is a non-identity even permutation: the parities of the individual
    permutations reveal nothing about the answer.
    """

    name = "S5Word"
    response_format = S5WordAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a sequence of permutations of the numbers 1 to 5. Each permutation is written in "
            "one-line notation: [a, b, c, d, e] maps 1 to a, 2 to b, 3 to c, 4 to d, and 5 to e. For example, "
            "[2, 3, 1, 5, 4] maps 1 to 2, 2 to 3, 3 to 1, 4 to 5, and 5 to 4. Apply the permutations in order from "
            "first to last: map each number by the first permutation, map the result by the second permutation, "
            "and so on. Determine whether the combined result maps every number back to itself, i.e., whether the "
            "composition is the identity permutation."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if the composition maps every number to itself, `false` otherwise."

    @staticmethod
    def _compose(perms: list[tuple[int, ...]]) -> tuple[int, ...]:
        """Return where each of 1..5 ends up after applying ``perms`` first to last."""
        images = IDENTITY
        for perm in perms:
            images = tuple(perm[x - 1] for x in images)
        return images

    @staticmethod
    def _is_even(perm: tuple[int, ...]) -> bool:
        return sum(perm[i] > perm[j] for i in range(5) for j in range(i + 1, 5)) % 2 == 0

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        perms = [random.choice(PERMUTATIONS) for _ in range(n - 1)]
        # The last permutation sends each number back from wherever the others took it.
        images = self._compose(perms)
        last = [0] * 5
        for x, image in zip(IDENTITY, images):
            last[image - 1] = x
        perms.append(tuple(last))

        index = random.randrange(n)
        parity = self._is_even(perms[index])
        changed = perms.copy()
        changed[index] = random.choice([p for p in PERMUTATIONS if p != perms[index] and self._is_even(p) == parity])
        assert self._compose(perms) == IDENTITY and self._compose(changed) != IDENTITY
        return tuple(f"Permutations: {[list(p) for p in word]}" for word in (perms, changed))
