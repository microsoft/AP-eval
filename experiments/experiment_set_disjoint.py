import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class SetDisjointAnswer(BaseModel):
    are_disjoint: bool


class SetDisjointProblem(BaseProblem):
    """Determine whether two lists share no element.

    Both lists are drawn from one pool of distinct values; the non-disjoint
    case shares exactly one value.
    """

    name = "SetDisjoint"
    response_format = SetDisjointAnswer
    data_types = (DataType.INTEGER, DataType.STRING, DataType.INTEGER_TUPLE, DataType.STRING_TUPLE)

    def _task(self, data_type: str) -> str:
        pair_rule = (
            " Two pairs are the same value only if both components match in the same order; matching only "
            "one component does not count."
            if data_type.endswith("_tuple") else ""
        )
        return (
            f"You are given two lists of {self.element_names[data_type]}, List 1 and List 2. Determine whether the "
            f"lists are disjoint, i.e., no value appears in both lists.{pair_rule}"
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if List 1 and List 2 have no element in common, `false` otherwise."

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        universe = self.distinct_elements(data_type, 4 * n, 2 * n)
        random.shuffle(universe)
        lst1, pool = universe[:n], universe[n:]  # pool holds values not in lst1

        # True: List 2 comes entirely from the pool.
        positive = f"List 1: {lst1}\nList 2: {pool[:n]}"

        # False: List 2 shares exactly one value with List 1.
        lst2 = [random.choice(lst1)] + pool[:n - 1]
        random.shuffle(lst2)
        negative = f"List 1: {lst1}\nList 2: {lst2}"
        
        return positive, negative
