import random
from typing import ClassVar

import pandas as pd

from utils import DATA_COLUMNS, DataType

from .experiment_base import BaseModel, BaseProblem


class OneHopInductionAnswer(BaseModel):
    onehop: str


class HopInductionProblem(BaseProblem):
    """Follow ``hops`` induction lookups back from the final item of a list.

    Each lookup finds the rightmost earlier occurrence of the current item and
    moves to the item right after it. The answer is the item reached, or None
    if some lookup has no earlier occurrence.

    Lists are built by planting each lookup's occurrence, rather than sampled
    i.i.d., so that difficulty grows with n:

    * Filler items come from a fixed alphabet of ``alphabet_size`` integers, so
      the number of decoys (earlier, non-rightmost occurrences of a lookup's
      target) grows with n while the nearest decoy stays about
      ``alphabet_size`` items away.
    * The deepest planted occurrence is spread evenly over the whole list
      across a group's trials, so the answer is not always near the end.
    * The item after a decoy never equals the correct next item, so following
      the wrong occurrence never gives the right answer by luck.
    * ``none_fraction`` of trials have no answer, split evenly across hops.
    """

    hops: ClassVar[int]
    alphabet_size: ClassVar[int] = 10
    none_fraction: ClassVar[float] = 0.2

    def _possible_answer_count(self, n: int, data_type: str) -> int:
        # Both successful lookup values and the "None" answer are possible.
        return self.alphabet_size + 1

    def generate(self, data_type: str, n: int, examples: int) -> pd.DataFrame:
        if n < 2 * self.hops + 1:
            raise ValueError(f"{self.name} needs n >= {2 * self.hops + 1}")
        none_trials = round(self.none_fraction * examples)
        answered = examples - none_trials
        # (failing hop or None, depth quantile of the deepest planted occurrence or None)
        specs = [(None, (i + random.random()) / answered) for i in range(answered)]
        specs += [(i % self.hops, None) for i in range(none_trials)]
        random.shuffle(specs)
        rows = []
        for trial, (failing_hop, quantile) in enumerate(specs):
            lst = self._planted_list(n, failing_hop, quantile)
            rows.append((f"List: {lst}", data_type, str(self._follow(lst)), n, trial))
        return pd.DataFrame(rows, columns=list(DATA_COLUMNS))

    def _planted_list(self, n: int, failing_hop: int | None, quantile: float | None) -> list[int]:
        """Return a list whose lookups land on planted positions.

        Hop k (0-based) looks up ``targets[k]``; when planted, its rightmost
        occurrence before the lookup's start is ``positions[k]`` and the item
        after it is ``targets[k + 1]``. If ``failing_hop`` is set, that hop's
        target is absent before its start, so the answer is None.
        """
        planted = self.hops if failing_hop is None else failing_hop
        targets = random.sample(range(self.alphabet_size), planted + 1)
        # positions[k] is hop k's planted occurrence, in decreasing order. Each sits at
        # least two items before the previous one (or the final item), so the item
        # after it is never the previous occurrence itself.
        if failing_hop is None:
            positions = [int(quantile * (n - 2 * planted))]
            for k in range(planted - 1, 0, -1):
                positions.append(random.randint(positions[-1] + 2, n - 1 - 2 * k))
            positions.reverse()
        else:
            positions = []
            for k in range(1, planted + 1):
                high = (positions[-1] if positions else n - 1) - 2
                positions.append(random.randint(2 * (planted - k), high))

        lst: list[int | None] = [None] * n
        excluded: list[set[int]] = [set() for _ in range(n)]
        start = n - 1
        lst[start] = targets[0]
        for k, position in enumerate(positions):
            lst[position], lst[position + 1] = targets[k], targets[k + 1]
            for i in range(position + 1, start):
                excluded[i].add(targets[k])
            start = position + 1
        if failing_hop is not None:
            for i in range(start):
                excluded[i].add(targets[planted])

        # Fill right to left so each item's successor is known when it is drawn.
        for i in range(n - 2, -1, -1):
            if lst[i] is not None:
                continue
            banned = set(excluded[i])
            for k, position in enumerate(positions):
                if i < position and lst[i + 1] == targets[k + 1]:
                    banned.add(targets[k])
            lst[i] = random.choice([v for v in range(self.alphabet_size) if v not in banned])
        return lst

    def _follow(self, lst: list) -> object:
        position = len(lst) - 1
        for _ in range(self.hops):
            position = self._lookup(lst, position)
            if position is None:
                return None
        return lst[position]

    @staticmethod
    def _lookup(lst: list, position: int) -> int | None:
        """Return the position after the rightmost earlier occurrence of lst[position]."""
        for i in range(position - 1, -1, -1):
            if lst[i] == lst[position]:
                return i + 1
        return None


class OneHopInductionProblem(HopInductionProblem):
    """Find the item after the rightmost earlier occurrence of the list's final item."""

    name = "OneHopInduction"
    response_format = OneHopInductionAnswer
    data_types = (DataType.INTEGER,)
    hops = 1

    def _task(self, data_type: str) -> str:
        return (
            "You are given a sequence of items. Let the final item in the sequence be the target. "
            "Find the rightmost occurrence of the target among all earlier positions, then return the "
            "item immediately following that occurrence. Do not use the final item itself as an earlier "
            "occurrence. If the target does not occur earlier in the sequence, return the string None."
        )

    def _field_description(self, data_type: str) -> str:
        return (
            "The item immediately following the target's rightmost earlier occurrence, expressed as a "
            "single string. Use the literal string None if there is no earlier occurrence."
        )
