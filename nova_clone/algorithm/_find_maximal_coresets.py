"""
This module implements finding of coresets int the intBC graph.

A "coreset" is a set of intBCs which exist in one and only one clone. Thus,
coresets are signatures left by the clones in the intBC graph. To find
these signatures, we use the following characterization of coresets:

Suppose intbc_1, ..., intbc_k are intBCs all of which co-occurr in _some_
clone. Then, if k is large enough (typically k>=2), then they must co-occurr
in the *same* clone, i.e. {intbc_1, ..., intbc_k} is a coreset. This is because
homoplasy only cause clones to share at most one intBC (with high probability).
Moreover, one can show that if A and B are two coresets that intersect in at
least a certain number of intBCs (typically k >= 2), then they represent the
same clone and their union is a coreset for that clone.

The main function exposed by this module is `keep_reliable_edges`, and it finds
maximal coresets in the intBC graph using the above two properties.
"""

import time
from typing import Set, Tuple

from multiset import Multiset
import networkx as nx
import numpy as np

from ._types import *

from ._logging import logger


class FindMaximalCoresetsReturnType(NamedTuple):
    """
    Object returned by the `find_maximal_coresets` function.

    Attributes:
        maximal_coresets: the maximal coresets found.
        total_time: Total time taken.
    """

    maximal_coresets: List[Coreset[str]]
    total_time: float


def _graph_type_to_nx(graph: GraphType) -> nx.Graph:
    """Convert an undirected GraphType (symmetric edge_counts) to nx.Graph."""
    edge_counts, node_counts = graph
    G = nx.Graph()
    G.add_nodes_from(node_counts.keys())
    for x, neighbors in edge_counts.items():
        for y in neighbors:
            if x < y:
                G.add_edge(x, y)
    return G


def _maximum_cliques_containing_node_from_maximal_cliques(
    node: str,
    maximal_cliques_containing_node: List[Tuple[str, ...]],
) -> List[Tuple[str, ...]]:
    """
    Among maximal cliques containing ``node``, return the maximum-sized ones
    (lexicographically sorted).
    """
    if len(maximal_cliques_containing_node) == 0:
        return [tuple([node])]
    max_clique_size = max(len(clique) for clique in maximal_cliques_containing_node)
    maximum_cliques = [
        clique
        for clique in maximal_cliques_containing_node
        if len(clique) == max_clique_size
    ]
    return sorted(maximum_cliques)


def maximum_cliques_containing_node(
    graph: GraphType,
    node: str,
) -> List[Tuple[str, ...]]:
    """
    Find all maximum cliques containing the given node.

    The `graph` must be an undirected GraphType (symmetric edge_counts).
    """
    G = _graph_type_to_nx(graph)
    maximal_cliques = [
        tuple(sorted(clique))
        for clique in nx.find_cliques(G)
        if node in clique
    ]
    return _maximum_cliques_containing_node_from_maximal_cliques(
        node=node,
        maximal_cliques_containing_node=maximal_cliques,
    )


def test_maximum_cliques_containing_node():
    graph = (
        {
            "1": {"2": 10, "6": 10},
            "2": {"1": 10, "3": 10, "4": 10, "5": 10, "6": 10},
            "3": {"2": 10, "4": 10, "5": 10},
            "4": {"2": 10, "3": 10, "5": 10},
            "5": {"2": 10, "3": 10, "4": 10},
            "6": {"1": 10, "2": 10},
        },
        {
            "1": 100,
            "2": 100,
            "3": 100,
            "4": 100,
            "5": 100,
            "6": 100,
        },
    )
    cliques = maximum_cliques_containing_node(
        graph=graph,
        node="2",
    )
    assert cliques == [("2", "3", "4", "5")]
    cliques = maximum_cliques_containing_node(
        graph=graph,
        node="1",
    )
    assert cliques == [("1", "2", "6")]


def find_maximum_cliques_over_all_nodes(
    graph: GraphType,
) -> List[Set[str]]:
    """
    List of all maximum cliques per node. Repetitions excluded.

    If a node has more than one maximum clique, the lexicographically smallest
    one is chosen.
    """
    nodes = list(graph[1].keys())
    cliques_containing_node = {node: set() for node in nodes}
    maximum_clique_counts = defaultdict(int)

    # One clique enumeration over the full graph (instead of once per node).
    G = _graph_type_to_nx(graph)
    maximal_cliques = [tuple(sorted(clique)) for clique in nx.find_cliques(G)]
    maximal_cliques_by_node = {node: [] for node in nodes}
    for clique in maximal_cliques:
        for node in clique:
            maximal_cliques_by_node[node].append(clique)

    for node in nodes:
        cliques = _maximum_cliques_containing_node_from_maximal_cliques(
            node=node,
            maximal_cliques_containing_node=maximal_cliques_by_node[node],
        )
        clique = cliques[0]
        for member in clique:
            cliques_containing_node[member].add(clique)
        maximum_clique_counts[clique] += 1

    # Check that any two maximum cliques are non-included. We do this by
    # iterating over each node, and looking at cliques covering this node.
    for node, maximum_cliques_for_node in cliques_containing_node.items():
        maximum_cliques_for_node = list(maximum_cliques_for_node)
        for i, c1 in enumerate(maximum_cliques_for_node):
            for j in range(len(maximum_cliques_for_node)):
                if j == i:
                    continue
                c2 = maximum_cliques_for_node[j]
                if set(c1).issubset(c2):
                    raise Exception(f"Maximum clique {c1} is a subset of {c2}!")

    cliques = list(maximum_clique_counts.keys())
    cliques = [set(clique) for clique in cliques]
    return cliques


def test_find_maximum_cliques_over_all_nodes():
    graph = (
        {
            "1": {"2": 10, "6": 10},
            "2": {"1": 10, "3": 10, "4": 10, "5": 10, "6": 10},
            "3": {"2": 10, "4": 10, "5": 10},
            "4": {"2": 10, "3": 10, "5": 10},
            "5": {"2": 10, "3": 10, "4": 10},
            "6": {"1": 10, "2": 10},
        },
        {
            "1": 100,
            "2": 100,
            "3": 100,
            "4": 100,
            "5": 100,
            "6": 100,
        },
    )
    cliques = find_maximum_cliques_over_all_nodes(
        graph=graph,
    )
    assert {"1", "2", "6"} in cliques
    assert {"2", "3", "4", "5"} in cliques
    assert len(cliques) == 2


def merge_coresets(
    elements: List[str],
    coresets: List[Set[str]],
    min_overlap_for_merging_coresets: int = 2,
) -> List[Set[str]]:
    """
    Given a list of known coresets, return the maximal coresets.

    Maximal coresets are obtained by repeatedly merging any pair of cliques
    that intersect in at least `min_overlap_for_merging_coresets` elements.
    The top-level clone call uses 2. Recursive calls use 1, because after
    progenitor intBCs are removed there is no remaining homoplasy and the
    coresets of a connected component should be merged.
    """
    coresets_original = coresets
    coresets = sorted([tuple(sorted(list(coreset))) for coreset in coresets])
    # print(f"Computing elements ...")  # Too slow, will just require it as an
    # argument.
    coresets_containing_elements = {element: set() for element in elements}
    for coreset in coresets:
        for element in coreset:
            coresets_containing_elements[element].add(coreset)

    # print("Computing coreset_overlap_graph__edge_set ...")
    coreset_overlap_graph__edge_set = set()
    # We iterate over elements to find coresets with high intersection to merge
    for element, coresets_for_element in coresets_containing_elements.items():
        coresets_for_element_list = list(coresets_for_element)
        for i, c1 in enumerate(coresets_for_element_list):
            for j in range(i + 1, len(coresets_for_element_list)):
                c2 = coresets_for_element_list[j]
                if (
                    len(set(c1).intersection(set(c2)))
                    >= min_overlap_for_merging_coresets
                ):
                    edge = (min(c1, c2), max(c1, c2))
                    coreset_overlap_graph__edge_set.add(edge)

    # print("Creating coreset_merge_graph ...")
    # print(f"coreset_merge_graph will have
    # {len(coreset_overlap_graph__edge_set)} edges")
    coreset_merge_graph = {coreset: [] for coreset in coresets}
    for c1, c2 in coreset_overlap_graph__edge_set:
        coreset_merge_graph[c1].append(c2)
        coreset_merge_graph[c2].append(c1)

    # print("Merging cliques ...")
    visited = {coreset: False for coreset in coresets}

    coresets_to_merge = []

    def dfs(curr_coreset):
        visited[curr_coreset] = True
        coresets_to_merge.append(curr_coreset)
        for neighboring_coreset in coreset_merge_graph[curr_coreset]:
            if not visited[neighboring_coreset]:
                dfs(neighboring_coreset)

    final_coresets = []

    for coreset in coresets:
        if not visited[coreset]:
            coresets_to_merge = []
            dfs(coreset)
            final_coresets.append(tuple(sorted(list(set(sum(coresets_to_merge, ()))))))
    final_coresets = sorted(final_coresets)
    final_coresets = [set(coreset) for coreset in final_coresets]

    # Check if there is more reducing to do (if so, we do so recursively)
    if coresets_original != final_coresets:
        # print("Need to recurse!")
        return merge_coresets(
            elements=elements,
            coresets=final_coresets,
            min_overlap_for_merging_coresets=min_overlap_for_merging_coresets,
        )
    else:
        return final_coresets


def test_merge_coresets():
    coresets_test = [
        {"a", "b", "c"},
        {"b", "c", "d"},
        {"a", "d", "e"},
        {
            "a",
        },
    ]
    res = merge_coresets(
        elements=["a", "b", "c", "d", "e"],
        coresets=coresets_test,
        min_overlap_for_merging_coresets=2,
    )
    assert res == [{"a"}, {"a", "b", "c", "d", "e"}]
    coresets_test = [
        {"a", "b", "c"},
        {"b", "c", "d"},
        {"d", "e", "f"},
    ]
    res = merge_coresets(
        elements=["a", "b", "c", "d", "e", "f"],
        coresets=coresets_test,
        min_overlap_for_merging_coresets=3,
    )
    assert res == coresets_test
    res = merge_coresets(
        elements=["a", "b", "c", "d", "e", "f"],
        coresets=coresets_test,
        min_overlap_for_merging_coresets=2,
    )
    assert res == [{"a", "b", "c", "d"}, {"d", "e", "f"}]
    res = merge_coresets(
        elements=["a", "b", "c", "d", "e", "f"],
        coresets=coresets_test,
        min_overlap_for_merging_coresets=1,
    )
    assert res == [{"a", "b", "c", "d", "e", "f"}]


def duplicate_intbcs_of_small_coresets(
    maximal_coresets: List[set],
    size_of_small_coresets: int = 1,
) -> List[Multiset]:
    """
    Converts small coresets into multisets which repeat their intBCs twice,
    thereby giving their intBCs higher statistical support in all subsequent steps of the algorithm.
    """
    res = []
    for coreset in maximal_coresets:
        if len(coreset) <= size_of_small_coresets:
            res.append(Multiset(coreset) + Multiset(coreset))
        else:
            res.append(coreset)
    return res


def test_duplicate_intbcs_of_small_coresets():
    res = duplicate_intbcs_of_small_coresets([set(["a"]), set(["b", "c"])])
    assert(
        res == [Multiset(["a", "a"]), {"b", "c"}]
    )


def find_maximal_coresets(
    graph: GraphType,
    min_overlap_for_merging_coresets: int = 2,
    size_of_small_coresets: int = 1,
) -> FindMaximalCoresetsReturnType:
    f"""
    Find maximal coresets.

    Coresets are defined as follows:
    - A k-clique for any k >= 2 is a coreset.
    - An isolated node is a coreset.
    - If two coresets intersect in at least `min_overlap_for_merging_coresets`
      nodes, then their union is a coreset. The default is 2. Recursive clone
      calling passes 1.

    A maximal coreset is a coreset that is not strictly contained in any larger
    coreset, using the above closure rules.

    The cell mapping rule established that for coresets of size at most size_of_small_coresets,
    one shared intBC is enough for membership. This is implemented via a simple trick of doubling
    the multiplicity of the intBCs in coresets of size <= size_of_small_coresets. For example,
    if `size_of_small_coresets=2` then a maximal coreset ["AAA", "BBB"] is expanded to
    ["AAA", "AAA", "BBB", "BBB"] so that a cellBC containing either "AAA" or "BBB" has intersection
    2 with the coreset and thereby passes the 2-intBC rule.
    """
    st = time.time()
    logger.info("Going to find_maximal_coresets ...")

    coresets = find_maximum_cliques_over_all_nodes(graph)

    maximal_coresets = merge_coresets(
        elements=graph[0].keys(),
        coresets=coresets,
        min_overlap_for_merging_coresets=min_overlap_for_merging_coresets,
    )

    # For clones with a small number of intBCs (e.g. 1 or 2), with high probability their intBCs are not homoplastic.
    # Furthermore, dropout can cause cells in those clones to end with with a single intBC, and the cellBC should still
    # map to that clone. To do so, we just duplicate the intBCs of the small coresets, which is equivalent to giving
    # them the same assignment power as two intBCs -- exactly what we desire.
    maximal_coresets = duplicate_intbcs_of_small_coresets(
        maximal_coresets,
        size_of_small_coresets=size_of_small_coresets,
    )

    total_time = time.time() - st

    res = FindMaximalCoresetsReturnType(
        maximal_coresets=maximal_coresets,
        total_time=total_time,
    )
    logger.info(
        f"Found {len(maximal_coresets)} coresets, with average size {np.mean([len(x) for x in maximal_coresets]):.2f}"
    )
    logger.info(f"Done with find_maximal_coresets! Total time: {total_time}")

    return res


def test_find_maximal_coresets():
    graph = (
        {
            "1": {"2": 10, "6": 10},
            "2": {"1": 10, "3": 10, "4": 10, "5": 10, "6": 10},
            "3": {"2": 10, "4": 10, "5": 10},
            "4": {"2": 10, "3": 10, "5": 10},
            "5": {"2": 10, "3": 10, "4": 10},
            "6": {"1": 10, "2": 10},
        },
        {
            "1": 100,
            "2": 100,
            "3": 100,
            "4": 100,
            "5": 100,
            "6": 100,
        },
    )
    coresets = find_maximal_coresets(
        graph=graph,
        min_overlap_for_merging_coresets=2,
    ).maximal_coresets
    assert coresets == [{"1", "2", "6"}, {"2", "3", "4", "5"}]
    coresets = find_maximal_coresets(
        graph=graph,
    ).maximal_coresets
    assert coresets == [{"1", "2", "6"}, {"2", "3", "4", "5"}]
    coresets = find_maximal_coresets(
        graph=graph,
        min_overlap_for_merging_coresets=1,
    ).maximal_coresets
    assert coresets == [{"1", "2", "3", "4", "5", "6"}]
