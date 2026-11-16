from utils import DataType

from .experiment_base import BaseModel
from .experiment_sorted_list_dominance import SortedListDominanceProblem


class UnsortedListDominanceAnswer(BaseModel):
    dominates: bool


class UnsortedListDominanceProblem(SortedListDominanceProblem):
    """SortedListDominance with both lists shuffled: compare them after sorting."""

    name = "UnsortedListDominance"
    response_format = UnsortedListDominanceAnswer
    data_types = (DataType.INTEGER, DataType.INTEGER_TUPLE)
    shuffle_lists = True

    def _task(self, data_type: str) -> str:
        return (
            f"You are given two unsorted lists of equal length, List 1 and List 2, containing {self.element_names[data_type]}. "
            f"Sort both lists in ascending order. {self.ordering_instructions[data_type]}\n"
            "Definition of dominance (must hold at EVERY aligned position after sorting):\n"
            "List 1 dominates List 2 if List1[i] > List2[i] at every position; List 2 dominates List 1 if "
            "List2[i] > List1[i] at every position. The direction must be the same throughout the lists. Equal "
            "elements fail the strict comparison. Compare aligned sorted positions, not an arbitrary alternative pairing."
        )

    @staticmethod
    def _dominates(a: list, b: list) -> bool:
        return SortedListDominanceProblem._dominates(sorted(a), sorted(b))
