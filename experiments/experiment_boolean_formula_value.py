import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem

# A formula is a constant 0 or 1, ("NOT", formula), or (operator, left, right)
# with operator "AND" or "OR".
Formula = int | tuple

NOT_PROBABILITY = 0.25


class BooleanFormulaValueAnswer(BaseModel):
    evaluates_to_true: bool


class BooleanFormulaValueProblem(BaseProblem):
    """Determine whether a Boolean formula over the constants 0 and 1 with AND, OR, and NOT evaluates to 1.

    n is the number of constants. The tree shape comes from recursively
    splitting the constants at a uniformly random point, so depth grows roughly
    with log n, and each subformula is negated with probability 1/4. Each
    trial's False example is its True example with one constant flipped, chosen
    among the constants whose flip changes the result, so the two differ in a
    single symbol.
    """

    name = "BooleanFormulaValue"
    response_format = BooleanFormulaValueAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a Boolean formula built from the constants 1 (true) and 0 (false) and the operators "
            "AND, OR, and NOT. Every AND and OR operation is enclosed in parentheses, and NOT applies to the "
            "constant or parenthesized expression immediately after it. Determine whether the formula evaluates to 1."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if the formula evaluates to 1, `false` otherwise."

    @classmethod
    def _random_formula(cls, n: int) -> Formula:
        if n == 1:
            formula = random.randint(0, 1)
        else:
            k = random.randint(1, n - 1)
            formula = (random.choice(("AND", "OR")), cls._random_formula(k), cls._random_formula(n - k))
        return ("NOT", formula) if random.random() < NOT_PROBABILITY else formula

    @classmethod
    def _value(cls, formula: Formula) -> int:
        if isinstance(formula, int):
            return formula
        if formula[0] == "NOT":
            return 1 - cls._value(formula[1])
        left, right = cls._value(formula[1]), cls._value(formula[2])
        return left & right if formula[0] == "AND" else left | right

    @classmethod
    def _critical_constants(cls, formula: Formula, path: tuple = ()):
        """Yield the paths of constants whose flip changes the formula's value."""
        if isinstance(formula, int):
            yield path
        elif formula[0] == "NOT":
            yield from cls._critical_constants(formula[1], path + (1,))
        else:
            # A child matters only if the other child doesn't already decide the result.
            neutral = 1 if formula[0] == "AND" else 0
            for child, other in ((1, 2), (2, 1)):
                if cls._value(formula[other]) == neutral:
                    yield from cls._critical_constants(formula[child], path + (child,))

    @classmethod
    def _flip(cls, formula: Formula, path: tuple) -> Formula:
        if not path:
            return 1 - formula
        i = path[0]
        return formula[:i] + (cls._flip(formula[i], path[1:]),) + formula[i + 1:]

    @classmethod
    def _format(cls, formula: Formula) -> str:
        if isinstance(formula, int):
            return str(formula)
        if formula[0] == "NOT":
            return f"NOT {cls._format(formula[1])}"
        return f"({cls._format(formula[1])} {formula[0]} {cls._format(formula[2])})"

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        while True:
            formula = self._random_formula(n)
            critical = list(self._critical_constants(formula))
            if critical:  # some formulas have no single constant that changes the result
                break
        flipped = self._flip(formula, random.choice(critical))
        assert self._value(formula) != self._value(flipped)
        true_formula, false_formula = (formula, flipped) if self._value(formula) else (flipped, formula)
        return f"Formula: {self._format(true_formula)}", f"Formula: {self._format(false_formula)}"
