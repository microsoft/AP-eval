"""Base class shared by all benchmark problems.

``BaseProblem`` supplies defaults that keep problems consistent: the prompt
layout, wording shared across datatypes, random element generation, and the
loop that builds a group of examples. Each default is a class attribute or
method, so a problem can override any of them in its own file.
"""

import json
import random
import string
from abc import ABC, abstractmethod
from typing import Any, ClassVar, Literal

import pandas as pd
from pydantic import BaseModel

from utils import DATA_COLUMNS, DataType

Element = int | str | tuple[int, int] | tuple[str, str]
AnswerCount = int | Literal["unbounded"]


def _escape_braces(text: str) -> str:
    """Escape braces so the prompt's later ``.format(data=...)`` leaves them as written."""
    return text.replace("{", "{{").replace("}", "}}")


class BaseProblem(ABC):
    """A benchmark problem: its prompt, answer schema, and example generator.

    Subclasses set ``name``, ``response_format``, and ``data_types``, describe
    the prompt with ``_task`` and ``_field_description``, and implement one
    generator:

    * ``generate_example`` for problems with a computed answer, or
    * ``generate_pair`` for Boolean problems, which produce one True and one
      False example per trial so both labels are equally common.

    Defaults a subclass may override:

    * ``prompt_template`` and the wording dictionaries below.
    * ``int_range``, ``random_int``, and ``random_string``: integers are drawn
      from [0, 2n] and strings have 1–5 lowercase letters. ``random_element``,
      ``random_list``, and ``distinct_elements`` build on these, so overriding
      one changes every list built from it.
    * ``generate`` (the whole group of examples) and ``get_prompt``.
    """

    name: ClassVar[str]
    response_format: ClassVar[type[BaseModel]]
    data_types: ClassVar[tuple[DataType, ...]]

    prompt_template: ClassVar[str] = """<|instruction|>
{task}
Fill in the field as follows:
{field}: {description}
<|end instruction|>

<|data|>
{{data}}
<|end data|>
"""

    element_names: ClassVar[dict[str, str]] = {
        "integer": "integers",
        "string": "lowercase strings",
        "integer_tuple": "pairs of integers written as (a, b)",
        "string_tuple": "pairs of lowercase strings written as ('a', 'b')",
    }

    ordering_instructions: ClassVar[dict[str, str]] = {
        "integer": "Compare integers numerically.",
        "string": "Compare strings lexicographically (dictionary order).",
        "integer_tuple": (
            "Compare pairs lexicographically: first compare their first items numerically, "
            "and when those are equal, compare their second items numerically."
        ),
        "string_tuple": (
            "Compare pairs lexicographically: first compare their first items in dictionary "
            "order, and when those are equal, compare their second items in dictionary order."
        ),
    }

    answer_examples: ClassVar[dict[str, str]] = {
        "integer": "7",
        "string": "apple",
        "integer_tuple": "(3, 7)",
        "string_tuple": "('apple', 'pear')",
    }

    # --- Prompt ------------------------------------------------------------------

    @abstractmethod
    def _task(self, data_type: str) -> str:
        """Describe the task: everything in the instructions before the answer field."""

    @abstractmethod
    def _field_description(self, data_type: str) -> str:
        """Describe what the answer field should contain."""

    def _answer_format(self, data_type: str) -> str:
        """Show how to write a text answer as a complete JSON answer.

        Showing the whole JSON object (rather than a quoted value) leaves no doubt
        about which quotes belong to the answer.
        """
        pair_note = "Write a pair as a tuple, keeping its order. " if data_type.endswith("_tuple") else ""
        return f"{pair_note}For example: {json.dumps({self.answer_field: self.answer_examples[data_type]})}"

    @property
    def answer_field(self) -> str:
        (field,) = self.response_format.model_fields
        return field

    @property
    def is_boolean(self) -> bool:
        return self.response_format.model_fields[self.answer_field].annotation is bool

    def possible_answer_count(self, n: int, data_type: DataType | str) -> AnswerCount:
        """Count distinct output values across generated inputs of this size/type.

        Accept benchmark sizes (integers >= 5) and supported datatypes.
        Return "unbounded" for an output domain with no finite bound.
        """
        if not isinstance(n, int) or isinstance(n, bool) or n < 5:
            raise ValueError("n must be an integer >= 5")
        dtype = DataType(data_type)
        if dtype not in self.data_types:
            raise ValueError(f"Unsupported {self.name} datatype: {dtype.value}")
        return self._possible_answer_count(n, dtype.value)

    def _possible_answer_count(self, n: int, data_type: str) -> AnswerCount:
        if self.is_boolean:
            return 2
        raise NotImplementedError(f"{self.name} must define its possible answer count")

    def _element_answer_count(self, n: int, data_type: str) -> int:
        """Size of the default random-element domain, including tuple products."""
        if data_type in ("integer", "integer_tuple"):
            low, high = self.int_range(n)
            count = high - low + 1
        elif data_type in ("string", "string_tuple"):
            count = sum(len(string.ascii_lowercase) ** length for length in range(1, 6))
        else:
            raise ValueError(f"Unsupported datatype: {data_type}")
        return count ** 2 if data_type.endswith("_tuple") else count

    def get_prompt(self, data_type: DataType | str) -> str:
        """Return the prompt template for a datatype; fill it with ``.format(data=...)``.

        Text answer fields hold an element of the input, so their description
        ends with an example answer in that datatype's format.
        """
        dtype = DataType(data_type)
        if dtype not in self.data_types:
            raise ValueError(f"Unsupported {self.name} datatype: {dtype.value}")
        description = self._field_description(dtype.value)
        if self.response_format.model_fields[self.answer_field].annotation is str:
            description += " " + self._answer_format(dtype.value)
        return self.prompt_template.format(
            task=_escape_braces(self._task(dtype.value)),
            field=self.answer_field,
            description=_escape_braces(description),
        )

    # --- Random elements ---------------------------------------------------------

    def int_range(self, n: int) -> tuple[int, int]:
        """Inclusive range of random integers, used by ``random_int`` and ``distinct_elements``."""
        return 0, 2 * n

    def random_int(self, n: int) -> int:
        return random.randint(*self.int_range(n))

    def random_string(self) -> str:
        return "".join(random.choices(string.ascii_lowercase, k=random.randint(1, 5)))

    def random_element(self, data_type: str, n: int) -> Element:
        if data_type == "integer":
            return self.random_int(n)
        if data_type == "string":
            return self.random_string()
        if data_type == "integer_tuple":
            return (self.random_int(n), self.random_int(n))
        if data_type == "string_tuple":
            return (self.random_string(), self.random_string())
        raise ValueError(f"Unsupported datatype: {data_type}")

    def random_list(self, data_type: str, count: int, n: int) -> list[Element]:
        return [self.random_element(data_type, n) for _ in range(count)]

    def distinct_elements(self, data_type: str, count: int, n: int) -> list[Element]:
        """Return ``count`` distinct random elements in draw order.

        Distinct integers are sampled without replacement from ``int_range``.
        """
        if data_type == "integer":
            low, high = self.int_range(n)
            return random.sample(range(low, high + 1), count)
        # A dict keeps draw order; set order would depend on PYTHONHASHSEED for strings.
        values: dict[Element, None] = {}
        while len(values) < count:
            values[self.random_element(data_type, n)] = None
        return list(values)

    # --- Data generation ---------------------------------------------------------

    def generate_example(self, n: int, data_type: str) -> tuple[str, Any]:
        """Return (data, expected answer) for one example."""
        raise NotImplementedError

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        """Return (data whose answer is True, data whose answer is False)."""
        raise NotImplementedError

    def generate(self, data_type: str, n: int, examples: int) -> pd.DataFrame:
        """Return the examples for one (datatype, n) group.

        Boolean problems produce ``examples // 2`` trials of one True and one
        False example; other problems produce ``examples`` trials of one example.
        """
        rows = []
        if self.is_boolean:
            for trial in range(examples // 2):
                for data, expected in zip(self.generate_pair(n, data_type), (True, False)):
                    rows.append((data, data_type, expected, n, trial))
        else:
            for trial in range(examples):
                data, expected = self.generate_example(n, data_type)
                rows.append((data, data_type, expected, n, trial))
        return pd.DataFrame(rows, columns=list(DATA_COLUMNS))
