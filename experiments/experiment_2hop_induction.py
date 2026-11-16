from utils import DataType

from .experiment_1hop_induction import HopInductionProblem
from .experiment_base import BaseModel


class TwoHopInductionAnswer(BaseModel):
    twohop: str


class TwoHopInductionProblem(HopInductionProblem):
    """Apply the one-hop induction lookup twice, starting from the list's final item."""

    name = "TwoHopInduction"
    response_format = TwoHopInductionAnswer
    data_types = (DataType.INTEGER,)
    hops = 2

    def _task(self, data_type: str) -> str:
        return (
            "You are given a sequence of items. Starting at the final item, perform the following lookup twice:\n"
            "1. Treat the item at the current position as the target.\n"
            "2. Find the target's rightmost occurrence strictly before the current position.\n"
            "3. Move to the item immediately following that earlier occurrence.\n"
            "\n"
            "After two successful lookups, return the item at the resulting position. If either lookup "
            "has no earlier occurrence, return the string None."
        )

    def _field_description(self, data_type: str) -> str:
        return (
            "The item reached after two lookups, expressed as a single string. "
            "Use the literal string None if either lookup cannot be completed."
        )
