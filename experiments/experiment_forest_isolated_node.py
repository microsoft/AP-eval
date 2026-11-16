import random

from utils import DataType

from .experiment_base import BaseModel, BaseProblem

Edge = tuple[int, int]


class ForestIsolatedNodeAnswer(BaseModel):
    has_isolated_node: bool


class ForestIsolatedNodeProblem(BaseProblem):
    """Determine whether a forest on n nodes has an isolated (degree-0) node.

    Both cases have n - 2 edges: either two trees covering every node, or one
    tree covering all but one node.
    """

    name = "ForestIsolatedNode"
    response_format = ForestIsolatedNodeAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given an undirected acyclic graph (a forest) described by the number of nodes "
            "(labeled 0..n-1) and a list of undirected edges. Determine whether there is at least one node "
            "that has no edges connected to it (an isolated node with degree 0)."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if some node has no edges connected to it, `false` otherwise."

    @staticmethod
    def _spanning_tree(nodes: list[int]) -> list[Edge]:
        """Return the edges of a random tree covering ``nodes``."""
        nodes = list(nodes)
        random.shuffle(nodes)
        edges = []
        for index in range(1, len(nodes)):
            u, v = nodes[index], nodes[random.randrange(index)]
            edges.append((min(u, v), max(u, v)))
        return edges

    def _format(self, n: int, edges: list[Edge]) -> str:
        random.shuffle(edges)
        assert len(edges) == n - 2
        return f"Number of nodes: {n}\nEdges: {edges}"

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        assert n >= 4
        # False: two trees, each with at least two nodes.
        nodes = list(range(n))
        random.shuffle(nodes)
        split = random.randint(2, n - 2)
        negative = self._format(n, self._spanning_tree(nodes[:split]) + self._spanning_tree(nodes[split:]))

        # True: one tree on all nodes but one.
        nodes = list(range(n))
        random.shuffle(nodes)
        positive = self._format(n, self._spanning_tree(nodes[1:]))
        
        return positive, negative
