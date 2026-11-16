import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class BinaryAdditionAnswer(BaseModel):
    is_sum: bool


class BinaryAdditionProblem(BaseProblem):
    """Determine whether three n-bit integers satisfy x + y = z."""

    name = "BinaryAddition"
    response_format = BinaryAdditionAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given three n-bit binary integers, x, y, and z, represented as lists of bits in "
            "most-significant-bit-first order. Determine whether x + y = z using ordinary integer addition. "
            "Leading zeros are allowed."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if x + y equals z, `false` otherwise."

    @staticmethod
    def _value(bits: list[int]) -> int:
        return int("".join(map(str, bits)), 2)

    @staticmethod
    def _format(bits: dict[str, list[int]]) -> str:
        return "\n".join(f"{name}: {value}" for name, value in bits.items())

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        x = random.randint(0, (1 << n) - 1)
        y = random.randint(0, (1 << n) - 1 - x)  # so z = x + y still fits in n bits

        # True: x + y = z as constructed.
        bits = {name: [int(bit) for bit in f"{value:0{n}b}"] for name, value in (("x", x), ("y", y), ("z", x + y))}
        positive = self._format(bits)

        # False: flip one random bit of x, y, or z.
        bits[random.choice("xyz")][random.randrange(n)] ^= 1
        assert self._value(bits["x"]) + self._value(bits["y"]) != self._value(bits["z"])
        negative = self._format(bits)

        return positive, negative
