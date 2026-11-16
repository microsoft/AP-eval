import random

import networkx as nx

from utils import DataType

from .experiment_base import BaseModel, BaseProblem


class DAGReachabilityAnswer(BaseModel):
    is_reachable: bool


class DAGReachabilityProblem(BaseProblem):
    """Determine whether a target node is reachable from a source in a DAG.

    The graph is two disjoint directed paths with n edges in total. The source
    starts the first path; the reachable and unreachable targets are both n // 2
    steps along their paths, so only connectivity distinguishes them.
    """

    name = "DAGReachability"
    response_format = DAGReachabilityAnswer
    data_types = (DataType.INTEGER,)

    def _task(self, data_type: str) -> str:
        return (
            "You are given a directed acyclic graph (DAG) as a list of edges and two nodes: a source and a "
            "target. Each pair (u, v) denotes a directed edge from u to v. Determine if there exists a path "
            "from the source node to the target node."
        )

    def _field_description(self, data_type: str) -> str:
        return "`true` if there is a path from the source to the target, `false` otherwise."

    @staticmethod
    def _two_paths(m: int, distance: int) -> tuple[list[tuple[int, int]], int, int, int]:
        """Return (edges, source, reachable target, unreachable target) with randomly relabeled nodes."""
        split = (m + 1) // 2 + 1
        paths = [range(split), range(split, m + 2)]
        graph = nx.compose_all(nx.path_graph(path, create_using=nx.DiGraph) for path in paths)
        labels = list(graph)
        random.shuffle(labels)
        relabeling = dict(zip(graph, labels))
        graph = nx.relabel_nodes(graph, relabeling)
        edges = list(graph.edges())
        random.shuffle(edges)
        source = relabeling[paths[0][0]]
        
        reachable = relabeling[paths[0][distance]]
        unreachable = relabeling[paths[1][distance]]
        return edges, source, reachable, unreachable

    def generate_pair(self, n: int, data_type: str) -> tuple[str, str]:
        edges, source, reachable, unreachable = self._two_paths(n, n // 2)
        graph = nx.DiGraph(edges)
        assert nx.has_path(graph, source, reachable) and not nx.has_path(graph, source, unreachable)
        return tuple(f"Edges: {edges}\nSource: {source}\nTarget: {target}" for target in (reachable, unreachable))
