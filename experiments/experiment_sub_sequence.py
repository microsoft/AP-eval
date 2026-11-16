import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class SubSequenceAnswer(BaseModel):
    is_subsequence: bool


class SubSequenceProblem(BaseProblem):
    """Determine whether list A occurs in list B in order (not necessarily contiguously).

    Each trial's negative is its positive with one adjacent pair of distinct
    elements of A swapped, so the two share B and the same elements, and only
    their order differs.
    """

    name = "SubSequence"
    response_format = SubSequenceAnswer
    data_types = (DataType.INTEGER, DataType.STRING)

    def _task(self, data_type: str) -> str:
        return (
            "Consider the two lists A and B. Determine if all elements of A can be found in B in the same "
            "relative order (not necessarily consecutively). Repeated elements in A require separate matching "
            "positions in B."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if elements of A appear in B in the same relative order, `false` otherwise."

    @staticmethod
    def _is_subsequence(sub: list, seq: list) -> bool:
        remaining = iter(seq)
        return all(x in remaining for x in sub)

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        for _ in range(1000):
            seq = self.random_list(data_type, n, n)
            indices = sorted(random.sample(range(n), random.randint(2, n)))
            sub = [seq[i] for i in indices]
            swappable = [k for k in range(len(sub) - 1) if sub[k] != sub[k + 1]]
            if not swappable:
                continue
            k = random.choice(swappable)
            non_sub = sub.copy()
            non_sub[k], non_sub[k + 1] = non_sub[k + 1], non_sub[k]
            if not self._is_subsequence(non_sub, seq):
                return f"List A: {sub}\nList B: {seq}", f"List A: {non_sub}\nList B: {seq}"
        raise RuntimeError(f"Could not generate a SubSequence {data_type} pair for n={n}")
