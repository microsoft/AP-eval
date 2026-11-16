import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem

Edge = tuple[int, int]


class ForestDegreeAbove1Answer(BaseModel):
    has_node_with_degree_above_1: bool


class ForestDegreeAbove1Problem(BaseProblem):
    """Determine whether some node of a forest with n edges has degree above 1.

    Negatives are perfect matchings; positives replace two matching edges with
    a two-edge path, so both cases have n edges.
    """

    name = "ForestDegreeAbove1"
    response_format = ForestDegreeAbove1Answer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given an undirected acyclic graph (a forest) described by a list of undirected edges. "
            "Determine whether there is at least one node that has more than 1 edge connected to it "
            "(a node with degree > 1)."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if some node has degree > 1, `false` otherwise."

    @staticmethod
    def _format(edges: list[Edge]) -> str:
        edges = [(min(u, v), max(u, v)) for u, v in edges]
        random.shuffle(edges)
        return f"Edges: {edges}"

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        # False: n disjoint edges, so every node has degree 1.
        labels = random.sample(range(4 * n), 2 * n)
        negative = self._format([(labels[2 * k], labels[2 * k + 1]) for k in range(n)])

        # True: one node of degree 2 (a two-edge path) plus n - 2 disjoint edges.
        labels = random.sample(range(4 * n), 2 * n - 1)
        center, a, b, rest = labels[0], labels[1], labels[2], labels[3:]
        edges = [(center, a), (center, b)] + [(rest[2 * k], rest[2 * k + 1]) for k in range(n - 2)]
        positive = self._format(edges)
        
        return positive, negative
