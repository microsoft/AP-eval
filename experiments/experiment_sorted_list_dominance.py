import random
from typing import ClassVar

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class SortedListDominanceAnswer(BaseModel):
    dominates: bool


class SortedListDominanceProblem(BaseProblem):
    """Determine whether one sorted list is strictly greater than the other at every position.

    Lists interleave 2n distinct sorted values, so one dominates the other at
    every position. Negatives break this at a single position, by swapping the
    two values there or making them equal. Integer pairs compare
    lexicographically, as Python tuples do.
    """

    name = "SortedListDominance"
    response_format = SortedListDominanceAnswer
    data_types = (DataType.INTEGER, DataType.INTEGER_TUPLE)
    shuffle_lists: ClassVar[bool] = False

    def _task(self, data_type: str) -> str:
        return (
            f"You are given two sorted lists of equal length, List 1 and List 2, containing {self.element_names[data_type]}. "
            f"{self.ordering_instructions[data_type]} Your task: decide whether one list \"dominates\" the other by "
            "comparing elements at the same positions in the given lists; do not rearrange or re-pair elements.\n"
            "Definition of dominance (must hold at EVERY position):\n"
            "List 1 dominates List 2 if List1[i] > List2[i] at every position; List 2 dominates List 1 if "
            "List2[i] > List1[i] at every position. The direction must be the same throughout the lists. Equal "
            "elements fail the strict comparison."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if either List 1 dominates List 2 or List 2 dominates List 1, `false` otherwise."

    @staticmethod
    def _dominates(a: list, b: list) -> bool:
        return all(x < y for x, y in zip(a, b)) or all(x > y for x, y in zip(a, b))

    @staticmethod
    def _interleaved(n: int, dominates: bool, data_type: str) -> tuple[list, list]:
        if data_type == "integer":
            values = sorted(random.sample(range(4 * n), 2 * n))
        else:
            pool: set[tuple[int, int]] = set()
            for _ in range(1000 * n):
                pool.add((random.randint(0, max(2, n // 4)), random.randint(0, n)))
                if len(pool) == 2 * n:
                    break
            else:
                raise RuntimeError(f"Could not generate {2 * n} distinct dominance tuples")
            values = sorted(pool)
        low, high = values[0::2], values[1::2]
        if not dominates:
            rank = random.randrange(n)
            if random.random() < 0.5:
                low[rank], high[rank] = high[rank], low[rank]
            else:
                high[rank] = low[rank]
        return low, high

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        examples = []
        for dominates in (True, False):
            lst1, lst2 = self._interleaved(n, dominates, data_type)
            assert self._dominates(lst1, lst2) == dominates
            if random.random() < 0.5:
                lst1, lst2 = lst2, lst1
            if self.shuffle_lists:
                random.shuffle(lst1)
                random.shuffle(lst2)
            examples.append(f"List 1: {lst1}\nList 2: {lst2}")
        return tuple(examples)
