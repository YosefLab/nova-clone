"""
This module implements filtering of edges in the intBC graph which are
unreliable, i.e. likely due to noise rather than true co-occurrence
in some clone.

The main function exposed by this module is `keep_reliable_edges`.
"""

import time

from ._types import *

from ._logging import logger


class KeepReliableEdgesReturnType(NamedTuple):
    """
    Object returned by the keep_reliable_edges function.

    Attributes:
        intbc_graph: the new graph after pruning away the unreliable edges.
        total_time: Total time taken.
    """

    intbc_graph: GraphType
    total_time: float


def keep_reliable_edges(
    intbc_graph: GraphType,
    ratio_cutoff: float,
    relative_frequency_cutoff: float = -1,
) -> KeepReliableEdgesReturnType:
    """
    Keeps only edges in the intBC graph which are reliable.

    We say that an edge in the intBC graph is "reliable" if we are very certain
    that there exists one and only one clone in which its two intBCs are
    integrations. Provided that the graph has been pruned from sequencing
    errors, reliable pairs will have a large ratio. Here the ratio is defined
    as:
    ratio(x, y) = c(x, y) / min(c_x, c_y) = max { p(x|y), p(y|x) }

    We also only care about intBCs with high relative frequency for constructing coresets.
    Indeed, the more intBCs we include, the more likely we are to include homoplastic
    intBCs, so it's preferrable to keep only the intBCs with the highest relative frequency.
    Thus, if an intBC x implies another intBC y with high probability, and that other intBC
    is much more frequency, we pop x from the intBC graph. I.e. if p(y | x) >= ratio_cutoff
    and c(x) < relative_frequency_cutoff * c(y), then we prune `x` from the intBC graph.

    Args:
        ratio_cutoff: Only edges with ratio greater than or equal to this will
            be kept.
        relative_frequency_cutoff: If an intBC x implies a neighbor y
            (p(y | x) >= ratio_cutoff) and x is much rarer than y
            (c(x) < relative_frequency_cutoff * c(y)), x is removed from the
            graph. The default -1 disables this pruning.
    """
    st = time.time()
    logger.info("Going to keep_reliable_edges ...")
    edge_counts, intbc_counts = intbc_graph
    pruned_edge_counts = {intbc: defaultdict(int) for intbc in intbc_counts}
    total_edges = 0
    number_of_pruned_edges = 0
    for intbc, counts in intbc_counts.items():
        for neighbor, co_counts in edge_counts[intbc].items():
            total_edges += 1
            ratio = co_counts / min(counts, intbc_counts[neighbor])
            if ratio >= ratio_cutoff:
                pruned_edge_counts[intbc][neighbor] = co_counts
            else:
                number_of_pruned_edges += 1

    pruned_edge_counts = {
        x: {y: z for (y, z) in d.items()} for (x, d) in pruned_edge_counts.items()
    }
    pruned_intbc_counts = {x: y for (x, y) in intbc_counts.items()}  # Same as original.

    # Drop rare intBCs that are almost always seen together with a much more
    # frequent neighbor. These inflate coresets without helping to separate clones.
    intbcs_to_prune = set()
    for intbc, neighbors in pruned_edge_counts.items():
        count = pruned_intbc_counts[intbc]
        for neighbor, co_counts in neighbors.items():
            if (
                co_counts / count >= ratio_cutoff
                and count < relative_frequency_cutoff * pruned_intbc_counts[neighbor]
            ):
                intbcs_to_prune.add(intbc)
                break
    if intbcs_to_prune:
        pruned_intbc_counts = {
            intbc: count
            for intbc, count in pruned_intbc_counts.items()
            if intbc not in intbcs_to_prune
        }
        pruned_edge_counts = {
            intbc: {
                neighbor: co_counts
                for neighbor, co_counts in neighbors.items()
                if neighbor not in intbcs_to_prune
            }
            for intbc, neighbors in pruned_edge_counts.items()
            if intbc not in intbcs_to_prune
        }

    pruned_graph = (pruned_edge_counts, pruned_intbc_counts)
    total_time = time.time() - st
    res = KeepReliableEdgesReturnType(
        intbc_graph=pruned_graph,
        total_time=total_time,
    )
    edge_counts, node_counts = pruned_graph
    num_nodes = len(node_counts)
    num_edges = sum([len(x) for x in edge_counts.values()]) // 2
    logger.info(
        f"Pruned {(100.0 * number_of_pruned_edges / (total_edges + 1e-9)):.2f}% edges from the intBC graph. Pruned IntBC graph has {num_nodes} nodes and {num_edges} edges.  Density level: {100.0 * num_edges / (num_nodes * (num_nodes - 1.0) / 2.0 + 1e-9):.2f}%"
    )
    logger.info(f"Done with keep_reliable_edges! Total time: {total_time}")
    return res


def test_keep_reliable_edges():
    graph = (
        {
            "1": {"2": 500, "3": 100, "4": 100},
            "2": {"1": 500, "3": 100, "4": 100},
            "3": {"1": 100, "2": 100, "4": 600},
            "4": {"1": 100, "2": 100, "3": 600},
        },
        {
            "1": 1000,
            "2": 1000,
            "3": 1000,
            "4": 1000,
        },
    )
    pruned_graph = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.0,
    ).intbc_graph
    assert graph == pruned_graph
    pruned_graph = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.2,
    ).intbc_graph
    assert pruned_graph == (
        {
            "1": {"2": 500},
            "2": {"1": 500},
            "3": {"4": 600},
            "4": {"3": 600},
        },
        {
            "1": 1000,
            "2": 1000,
            "3": 1000,
            "4": 1000,
        },
    )
    pruned_graph = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.55,
    ).intbc_graph
    assert pruned_graph == (
        {
            "1": {},
            "2": {},
            "3": {"4": 600},
            "4": {"3": 600},
        },
        {
            "1": 1000,
            "2": 1000,
            "3": 1000,
            "4": 1000,
        },
    )
    pruned_graph = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.65,
    ).intbc_graph
    assert pruned_graph == (
        {
            "1": {},
            "2": {},
            "3": {},
            "4": {},
        },
        {
            "1": 1000,
            "2": 1000,
            "3": 1000,
            "4": 1000,
        },
    )
    graph = (
        {
            "1": {"2": 500, "3": 100, "4": 100},
            "2": {"1": 500, "3": 100, "4": 100},
            "3": {"1": 100, "2": 100, "4": 600},
            "4": {"1": 100, "2": 100, "3": 600},
        },
        {
            "1": 1000,
            "2": 1000,
            "3": 1000,
            "4": 800,
        },
    )
    pruned_graph = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.65,
    ).intbc_graph
    assert pruned_graph == (
        {
            "1": {},
            "2": {},
            "3": {"4": 600},
            "4": {"3": 600},
        },
        {
            "1": 1000,
            "2": 1000,
            "3": 1000,
            "4": 800,
        },
    )


def test_keep_reliable_edges_relative_frequency_cutoff():
    """
    A rare intBC that almost always co-occurs with a much more frequent intBC
    is removed when relative_frequency_cutoff is set. A rare intBC that does
    not imply its neighbor is kept, and the default cutoff of -1 prunes nothing.
    """
    graph = (
        {
            "rare": {"frequent": 45, "other": 2},
            "frequent": {"rare": 45, "other": 5, "partner": 400},
            "other": {"rare": 2, "frequent": 5},
            "partner": {"frequent": 400},
            "unrelated": {"frequent": 10},
        },
        {
            "rare": 50,
            "frequent": 1000,
            "other": 40,
            "partner": 500,
            "unrelated": 50,
        },
    )

    # Default cutoff leaves every node in place. The weak edges to `other` and
    # `unrelated` are dropped by the ratio filter, but the nodes remain.
    graph_default = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.5,
    ).intbc_graph
    assert set(graph_default[1]) == {"rare", "frequent", "other", "partner", "unrelated"}
    assert graph_default[0]["rare"] == {"frequent": 45}

    # p(frequent | rare) = 45/50 = 0.9 >= 0.5, and 50 < 0.1 * 1000, so `rare`
    # is removed together with its edges. `unrelated` is equally rare, but
    # p(frequent | unrelated) = 10/50 = 0.2 < 0.5, so it stays. `partner` is
    # not much rarer than `frequent` (500 < 0.1 * 1000 is false), so it stays.
    graph_pruned = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.5,
        relative_frequency_cutoff=0.1,
    ).intbc_graph
    assert set(graph_pruned[1]) == {"frequent", "other", "partner", "unrelated"}
    assert "rare" not in graph_pruned[0]
    assert graph_pruned[0]["frequent"] == {"partner": 400}
    assert graph_pruned[1]["frequent"] == 1000

    # Same rare intBC, but not rare enough for this cutoff: 50 < 0.01 * 1000
    # is false, so it stays.
    graph_strict = keep_reliable_edges(
        intbc_graph=graph,
        ratio_cutoff=0.5,
        relative_frequency_cutoff=0.01,
    ).intbc_graph
    assert "rare" in graph_strict[1]
    assert graph_strict[0]["rare"] == {"frequent": 45}
