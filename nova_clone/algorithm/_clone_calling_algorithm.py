"""
Module for the clone calling algorithm.

The main function exposed by this module is the `clone_calling_algorithm`.
"""

import os
import time
from collections import defaultdict
from copy import deepcopy
from typing import Any, Callable, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from ._build_intbc_graph import build_intbc_graph
from ._call_clones_from_coresets import call_clones_from_coresets
from ._compute_coreset_co_assignment_matrix import compute_coreset_co_assignment_matrix
from ._find_maximal_coresets import find_maximal_coresets
from ._keep_reliable_edges import keep_reliable_edges
from ._prune_coresets import prune_coresets
from ._prune_custom_intbcs import prune_custom_intbcs
from ._prune_likely_sequencing_errors import prune_likely_sequencing_errors
from ._prune_low_cellbc_count_intbcs import prune_low_cellbc_count_intbcs
from ._prune_low_umi_count_intbcs import prune_low_umi_count_intbcs
from ._types import *
from ._utils import _cell_coreset_overlaps, _cell_intbc_sets_from_intbc_tables
from . import _pre_qc

from ._logging import logger, logging_verbosity


class CloneCallingAlgorithmReturnType(NamedTuple):
    """
    Object returned by `clone_calling_algorithm`

    Attributes:
        clone_call: The clone call
        recursive_clone_call: The recursive clone call.
        recursive_clone_call_integration_hierarchy: Describes the subclonal
            structure of each clone in a succint way, and hence allows easy
            parsing of the recursive_clone_call. E.g.:
            {
                "clone_0": ({"AAA", "BBB"},
                {
                    "clone_0": ({"CCC"},
                    None),
                    "clone_1": ({"DDD"},
                    None),
                }),
            }
        metadata: General metadata for debugging etc.
        total_time: Total time taken
    """

    clone_call: CloneCallType
    recursive_clone_call: Dict[CloneType, "CloneCallingAlgorithmReturnType"]
    recursive_clone_call_integration_hierarchy: Any = None
    total_time: Optional[float] = None
    metadata: Any = None


def _is_connected(intbc_graph: GraphType) -> bool:
    """
    Returns True if the graph is connected, False otherwise.
    """
    if len(intbc_graph[1]) == 0:
        return True
    edge_counts, node_counts = intbc_graph
    visited = {node: False for node in node_counts}

    def _dfs(node):
        visited[node] = True
        for neighbor in edge_counts[node]:
            if not visited[neighbor]:
                _dfs(neighbor)

    _dfs(next(iter(node_counts)))
    return all(visited.values())


def test__is_connected():
    intbc_graph = (
        {
            "CCC": {"AAA": 5, "BBB": 5},
            "AAA": {"CCC": 5, "BBB": 10, "DDD": 5},
            "BBB": {"CCC": 5, "AAA": 10, "DDD": 5},
            "DDD": {"AAA": 5, "BBB": 5},
        },
        {"CCC": 5, "AAA": 10, "BBB": 10, "DDD": 5},
    )
    assert _is_connected(intbc_graph)


def test__empty_is_connected():
    intbc_graph = ({}, {})
    assert _is_connected(intbc_graph)


def test__is_connected_2():
    intbc_graph = ({"CCC": {}, "DDD": {}}, {"CCC": 5, "DDD": 5})
    assert not _is_connected(intbc_graph)


def _restrict_to_connected_components_of(
    intbc_graph: GraphType,
    intbcs: Set[IntBCType],
) -> GraphType:
    """
    Restrict the graph to the union of the connected components containing any of `intbcs`.
    """
    edge_counts, node_counts = intbc_graph
    component = set()
    stack = [intbc for intbc in intbcs if intbc in node_counts]
    while stack:
        node = stack.pop()
        if node not in component:
            component.add(node)
            stack.extend(edge_counts[node])
    new_edge_counts = {
        node: {
            neighbor: count
            for neighbor, count in neighbors.items()
            if neighbor in component
        }
        for node, neighbors in edge_counts.items()
        if node in component
    }
    new_node_counts = {
        node: count for node, count in node_counts.items() if node in component
    }
    return new_edge_counts, new_node_counts


def test__restrict_to_connected_components_of():
    intbc_graph = (
        {
            "AAA": {"BBB": 5},
            "BBB": {"AAA": 5},
            "CCC": {"DDD": 3},
            "DDD": {"CCC": 3},
            "EEE": {},
        },
        {"AAA": 10, "BBB": 8, "CCC": 4, "DDD": 3, "EEE": 2},
    )
    assert _restrict_to_connected_components_of(intbc_graph, {"AAA"}) == (
        {"AAA": {"BBB": 5}, "BBB": {"AAA": 5}},
        {"AAA": 10, "BBB": 8},
    )
    assert _restrict_to_connected_components_of(intbc_graph, {"BBB", "DDD", "FFF"}) == (
        {"AAA": {"BBB": 5}, "BBB": {"AAA": 5}, "CCC": {"DDD": 3}, "DDD": {"CCC": 3}},
        {"AAA": 10, "BBB": 8, "CCC": 4, "DDD": 3},
    )
    assert _restrict_to_connected_components_of(intbc_graph, {"FFF"}) == ({}, {})


def _pop_highest_frequency_vertex(
    intbc_graph: GraphType,
) -> Tuple[IntBCType, GraphType]:
    """
    Pop the highest frequency vertex from the graph.
    """
    edge_counts, node_counts = intbc_graph
    if not node_counts:
        raise ValueError("The graph is empty.")
    # Ties are broken by intBC so the result does not depend on set iteration order.
    highest_frequency_vertex = min(node_counts, key=lambda node: (-node_counts[node], node))
    new_node_counts = {
        node: count
        for node, count in node_counts.items()
        if node != highest_frequency_vertex
    }
    new_edge_counts = {
        node: {
            neighbor: count
            for neighbor, count in neighbors.items()
            if neighbor != highest_frequency_vertex
        }
        for node, neighbors in edge_counts.items()
        if node != highest_frequency_vertex
    }
    return highest_frequency_vertex, (new_edge_counts, new_node_counts)


def test__pop_highest_frequency_vertex():
    intbc_graph = (
        {
            "CCC": {"AAA": 5, "BBB": 5},
            "AAA": {"CCC": 5, "BBB": 10, "DDD": 5},
            "BBB": {"CCC": 5, "AAA": 10, "DDD": 5},
            "DDD": {"AAA": 5, "BBB": 5},
        },
        {"CCC": 5, "AAA": 11, "BBB": 10, "DDD": 6},
    )
    intbc, new_intbc_graph = _pop_highest_frequency_vertex(intbc_graph)
    assert new_intbc_graph == (
        {"CCC": {"BBB": 5}, "BBB": {"CCC": 5, "DDD": 5}, "DDD": {"BBB": 5}},
        {"CCC": 5, "BBB": 10, "DDD": 6},
    )
    assert intbc == "AAA"
    intbc, new_intbc_graph = _pop_highest_frequency_vertex(new_intbc_graph)
    assert new_intbc_graph == ({"CCC": {}, "DDD": {}}, {"CCC": 5, "DDD": 6})
    assert intbc == "BBB"
    intbc, new_intbc_graph = _pop_highest_frequency_vertex(new_intbc_graph)
    assert new_intbc_graph == ({"CCC": {}}, {"CCC": 5})
    assert intbc == "DDD"
    intbc, new_intbc_graph = _pop_highest_frequency_vertex(new_intbc_graph)
    assert new_intbc_graph == ({}, {})
    assert intbc == "CCC"


def test__pop_highest_frequency_vertex_breaks_ties_by_intbc():
    intbc_graph = (
        {"CCC": {"AAA": 5}, "AAA": {"CCC": 5}, "BBB": {}},
        {"CCC": 10, "AAA": 10, "BBB": 10},
    )
    intbc, new_intbc_graph = _pop_highest_frequency_vertex(intbc_graph)
    assert intbc == "AAA"
    intbc, _ = _pop_highest_frequency_vertex(new_intbc_graph)
    assert intbc == "BBB"


def test__pop_highest_frequency_vertex_raises():
    intbc_graph = ({}, {})
    try:
        _pop_highest_frequency_vertex(intbc_graph)
        assert False
    except ValueError:
        assert True


def _is_empty(intbc_table_per_sample_for_clone):
    total_numer_of_rows = sum(
        intbc_table.shape[0]
        for intbc_table in intbc_table_per_sample_for_clone.values()
    )
    return total_numer_of_rows == 0


def _subset_intbc_tables(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
    rows_per_cellbc_per_sample: Dict[SampleNameType, Dict[CellBCType, np.ndarray]],
    cellbcs_per_sample: Dict[SampleNameType, Set[CellBCType]],
    intbcs: Set[IntBCType],
) -> Dict[SampleNameType, IntBCTableType]:
    """
    Restrict each sample's intBC table to the given cellBCs and intBCs.

    `rows_per_cellbc_per_sample` maps each cellBC to its row positions in its
    sample's table (as given by `groupby("cellBC").indices`), so that only the
    rows of the given cellBCs are visited. Row order and index are preserved.
    """
    res = {}
    for sample, intbc_table in intbc_table_per_sample.items():
        rows_per_cellbc = rows_per_cellbc_per_sample[sample]
        rows = [rows_per_cellbc[cellbc] for cellbc in cellbcs_per_sample.get(sample, ())]
        rows = np.sort(np.concatenate(rows)) if rows else np.array([], dtype=int)
        intbc_table_for_cells = intbc_table.iloc[rows]
        res[sample] = intbc_table_for_cells[intbc_table_for_cells["intBC"].isin(intbcs)]
    return res


def test__subset_intbc_tables():
    intbc_table_per_sample = {
        "s1": pd.DataFrame(
            data=[
                ["c1", "AAA", 10],
                ["c2", "AAA", 20],
                ["c1", "BBB", 30],
                ["c3", "CCC", 40],
                ["c1", "CCC", 50],
            ],
            columns=["cellBC", "intBC", "UMI_count"],
        ),
        "s2": pd.DataFrame(
            data=[["c1", "AAA", 60]],
            columns=["cellBC", "intBC", "UMI_count"],
        ),
    }
    rows_per_cellbc_per_sample = {
        sample: intbc_table.groupby("cellBC", sort=False).indices
        for sample, intbc_table in intbc_table_per_sample.items()
    }
    cellbcs_per_sample = {"s1": {"c1", "c3"}}
    intbcs = {"AAA", "CCC"}

    res = _subset_intbc_tables(
        intbc_table_per_sample, rows_per_cellbc_per_sample, cellbcs_per_sample, intbcs
    )

    for sample, intbc_table in intbc_table_per_sample.items():
        expected = intbc_table[
            intbc_table["intBC"].isin(intbcs)
            & intbc_table["cellBC"].isin(cellbcs_per_sample.get(sample, set()))
        ]
        pd.testing.assert_frame_equal(res[sample], expected)
    assert list(res["s1"].index) == [0, 3, 4]
    assert res["s2"].shape[0] == 0


def _duplicate_top_2_intbcs_of_effectively_small_coresets(
    coresets: List[Coreset[str]],
    cellbc_intbc_sets: Dict[CellBCType, Set[IntBCType]],
    effective_size_frequency_cutoff: float,  # 0.5
) -> List[Coreset[str]]:
    """
    For putative clonal signatures (aka coresets) that are effectively small
    (i.e. of size < 3), a cellBC carrying any of its top 2 intBCs should map to the
    clone, as discussed in the paper. This deals with the border case e.g. of a
    clone where all cells carry ["AAA", "BBB"] but there is one of more rare subclonal
    intBCs, leading to a signature of size > 2 where most cellBCs just carry ["AAA", "BBB"].
    The issue is that as soon as a cellBC loses "AAA" or "BBB" to dropout, it won't map to
    the clone. We thus identify these clones with effective signature size < 3 and
    duplicate their top 2 intBCs, so that the 2-intBC cell mapping rule passes.

    The criteria for a signature having effective size < 3 is that the third most frequent
    intBC appears in less than `effective_size_frequency_cutoff` of the mapped cellBCs
    (via the original 2-intBC intersection rule).
    """
    # We first map cellBCs to coresets using the original cellBC mapping rule.
    cellBC__to__clone_overlap = _cell_coreset_overlaps(cellbc_intbc_sets, coresets)
    intbc_counts = [defaultdict(int) for _ in coresets]  # The intBC frequency spectrum of each signature
    num_cells = [0] * len(coresets)
    for cell, cell_overlaps in cellBC__to__clone_overlap.items():
        for coreset_idx, overlap in cell_overlaps.items():
            if overlap >= 2:
                num_cells[coreset_idx] += 1
                for intbc in cellbc_intbc_sets[cell]:
                    intbc_counts[coreset_idx][intbc] += 1

    # Now that we have the intBC frequency spectrum of each signature, we can find the clones
    # with a small effective signature size and double their intBCs.
    res = []
    for coreset_idx, coreset in enumerate(coresets):
        intbcs = set(coreset)
        if len(intbcs) <= 2:
            res.append(coreset)  # These new no doubling -- they were already doubled in find_maximal_coresets.
            continue
        ranked_intbcs = sorted(intbcs, key=lambda intbc: (-intbc_counts[coreset_idx][intbc], intbc))  # The frequency spectrum
        next_intbc_frequency = intbc_counts[coreset_idx][ranked_intbcs[2]] / max(  # I.e. the third intBCs frequency
            num_cells[coreset_idx], 1
        )
        if next_intbc_frequency < effective_size_frequency_cutoff:
            res.append(Multiset(list(intbcs) + ranked_intbcs[:2]))
        else:
            res.append(coreset)
    return res


def test__duplicate_top_2_intbcs_of_effectively_small_coresets():
    """
    Coreset {A, B, C}: C is the most frequent intBC overall (it is homoplastic
    and carried by many other cells), but among the 7 cells overlapping the
    coreset in at least 2 intBCs, A and B are the most frequent, and C is in only
    2/7 of them, so the coreset is effectively small with anchors A and B.
    Coreset {E, F, G}: G is in 4/5 of its cells, so it is left unchanged.
    """
    cellbc_intbc_sets = {f"x{i}": {"A", "B"} for i in range(5)}
    cellbc_intbc_sets.update({f"y{i}": {"A", "C"} for i in range(2)})
    cellbc_intbc_sets.update({f"z{i}": {"C", "D"} for i in range(20)})
    cellbc_intbc_sets.update({f"w{i}": {"E", "F", "G"} for i in range(4)})
    cellbc_intbc_sets["v"] = {"E", "F"}
    res = _duplicate_top_2_intbcs_of_effectively_small_coresets(
        coresets=[{"A", "B", "C"}, Multiset(["D", "D"]), {"E", "F", "G"}],
        cellbc_intbc_sets=cellbc_intbc_sets,
        effective_size_frequency_cutoff=0.5,
    )
    assert res == [Multiset(["A", "A", "B", "B", "C"]), Multiset(["D", "D"]), {"E", "F", "G"}]


def remove_empty_clones(clone_call: CloneCallType) -> CloneCallType:
    """
    Remove empty clones from the clone call.

    A clone is considered empty if it has no cells assigned to it, or if
    its intBC set is empty. A multiplet left with a single clone becomes
    unassigned, since it was not confidently mapped to that clone.
    """
    non_empty_clones = {
        clone
        for clone, cells in clone_call.clone_to_cells_mapping.items()
        if len(cells) > 0 and len(clone_call.clone_intbc_sets.get(clone, set())) > 0
    }

    clone_to_cells_mapping = {
        clone: cells
        for clone, cells in clone_call.clone_to_cells_mapping.items()
        if clone in non_empty_clones
    }
    clone_intbc_sets = {
        clone: intbcs
        for clone, intbcs in clone_call.clone_intbc_sets.items()
        if clone in non_empty_clones
    }
    cell_to_clones_mapping = {}
    for cellbc, clones in clone_call.cell_to_clones_mapping.items():
        remaining_clones = {clone for clone in clones if clone in non_empty_clones}
        if len(clones) > 1 and len(remaining_clones) == 1:
            remaining_clones = set()
        cell_to_clones_mapping[cellbc] = remaining_clones

    return CloneCallType(
        clone_to_cells_mapping=clone_to_cells_mapping,
        cell_to_clones_mapping=cell_to_clones_mapping,
        clone_intbc_sets=clone_intbc_sets,
        cell_intbc_sets=clone_call.cell_intbc_sets,
    )


def test_remove_empty_clones():
    clone_call = CloneCallType(
        clone_to_cells_mapping={
            "clone_0": {"c1"},
            "clone_1": set(),
            "clone_2": {"c2"},
            "clone_3": {"c4"},
        },
        cell_to_clones_mapping={
            "c1": {"clone_0"},
            "c2": {"clone_2"},
            "c3": {"clone_1", "clone_2"},
            "c4": {"clone_3"},
        },
        clone_intbc_sets={
            "clone_0": {"A"},
            "clone_1": set(),
            "clone_2": {"C"},
            "clone_3": set(),
        },
        cell_intbc_sets={"c1": {"A"}, "c2": {"C"}, "c3": {"C"}, "c4": set()},
    )
    out = remove_empty_clones(clone_call)
    assert set(out.clone_to_cells_mapping.keys()) == {"clone_0", "clone_2"}
    assert set(out.clone_intbc_sets.keys()) == {"clone_0", "clone_2"}
    assert out.cell_to_clones_mapping["c3"] == set()
    assert out.cell_to_clones_mapping["c4"] == set()


def clone_calling_algorithm(
    # Input data
    intbc_table_per_sample: Dict[str, pd.DataFrame],
    # Key parameters
    min_intbc_umi_count: int = 10,
    min_clone_size: int = 10,
    edit_distance_cutoff: int = 4,
    # Optional filtering
    custom_intbc_filtering_function: Callable[[str], bool] = lambda intbc: False,
    # Recursive step parameters
    recursive: bool = False,
    # Logging level
    verbose: bool = True,
) -> CloneCallingAlgorithmReturnType:
    """
    Args:
        intbc_table_per_sample: Each value should be a pandas DataFrame with the following columns:
            "cellBC" (str), "intBC" (str), "UMI_count" (int). For example, a row might be:
            ["AAACCCAAGAGCCTGA", "ACCTCATGATATTC", 45]
            indicating that the intBC "ACCTCATGATATTC" was observed 45 times in the cellBC
            "AAACCCAAGAGCCTGA". There should be one intBC table per sample; the sample name acts as
            the key of the dictionary.
        min_intbc_umi_count: Rows of the intBC table with less than this number of UMI_counts will
            be discarded by the algorithm. The default value is 10, which is effective at removing
            sequencing errors and background RNA and sequencing errors. For some datasets, such as
            the macsGESTALT which we analyze, we lower this threshold to two UMIs, as described in
            the paper. More generally, we recommend to set the UMI cutoff by considering a
            histogram of UMI counts across all (cellBC, intBC) pairs (rows in the input table) and
            use the leftmost mode (in case the count distribution is multi-modal) or a low quantile
            (otherwise).
        min_clone_size: Size of the smallest clones you wish to recover. By default 10. If you are
            only interested in larger clones, raise `min_clone_size`. Lowering `min_clone_size`
            will recover smaller clones but the statistical guarantees on NovaClone's precision
            weaken, so make sure to look closely at the QC plots if you go this route.
        edit_distance_cutoff: Edit distance cutoff. E.g. if you expect there to exist sequencing
            errors at edit distance 4 but not 5, please set this to 4. To be precise about how this
            is used: When building clonal signatures (phase 1 of the algorithm), we identify
            putative sequencing errors by checking for intBCs `x` frequently co-occurring with
            another (more frequent) intBC `y` at an edit distance <= edit_distance_cutoff. If so,
            we remove `x`. Similarly, in the second phase of the algorithm, when we reconstruct the
            intBC set for each clone de novo, we discard each intBC with an edit distance <=
            edit_distance_cutoff to some more abundant intBC already kept in the clone's intBC set.
        custom_intbc_filtering_function: Optional; IntBCs for which this function gives `True` will
            be discarded.
        recursive: If True, then we will recursively call the algorithm on each clone, thus
            resolving the subclonal structure derived by the hierarchy of integrations.
            The recursive clone call will be in `results.recursive_clone_call`, and the tree of
            intBC integrations of each clone in `results.recursive_clone_call_integration_hierarchy`
        verbose: If `False`, silence all algorithm logging output for this call. When
            `verbose=True`, algorithm-specific QC plots will be plotted at the directory
            `algorithm_qc_plots_dir`. These can aid in identifying issues with the parameter
            settings of NovaClone.

    Returns:
        A `results` NamedTuple of type CloneCallingAlgorithmReturnType, which contains
        the clone call in the field `clone_call`. The `clone_call` itself is also a
        NamedTuple; the most important fields are:
        - `results.clone_call.cell_to_clones_mapping (Dict[str, Set[str]])`:
            Dictionary mapping cellBCs to clone IDs. A cellBCs mapping to more than one
            clone is a multiplet, and a cellBC mapping to no clone is an empty cellBC or
            a dropped cellBC (e.g. due to low quality).
        - `results.clone_call.clone_to_cells_mapping (Dict[str, Set[str]])`:
            Dictionary clone IDs to cellBCs.
        - `results.clone_call.clone_intbc_sets (Dict[str, Set[str]])`:
            Dictionary mapping clone IDs to its set of IntBCs.
        - `results.clone_call.cell_intbc_sets (Dict[str, Set[str]])`:
            Dictionary mapping cellBCs to its set of IntBCs.
        The recursive clone call fields are `results.recursive_clone_call` mapping each clone to
        its recursive clone call, and `results.recursive_clone_call_integration_hierarchy`
        containing the tree of intBC integrations for each clone.
        NOTE: the cellBCs are prefixed with the sample name in the `results` (to avoid
        cellBC collision between different samples.)
    """
    with logging_verbosity(verbose):
        return _clone_calling_algorithm(
            intbc_table_per_sample=intbc_table_per_sample,
            min_intbc_umi_count=min_intbc_umi_count,
            custom_intbc_filtering_function=custom_intbc_filtering_function,
            min_clone_size=min_clone_size,
            edit_distance_cutoff=edit_distance_cutoff,
            recursive=recursive,
            algorithm_qc_plots_dir="algorithm_qc_plots_dir" if verbose else None,
        )


def qc_plots__before__prune_low_umi_count_intbcs(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
    min_intbc_umi_count: int,
    algorithm_qc_plots_dir: Optional[str] = None,
):
    if algorithm_qc_plots_dir is None:
        return
    max_umi_count_per_cellbc = pd.concat(
        [
            intbc_table.groupby("cellBC")["UMI_count"].max()
            for intbc_table in intbc_table_per_sample.values()
        ]
    )
    pct_cellbcs_which_lose_all_intbcs = round(
        100.0 * (max_umi_count_per_cellbc < min_intbc_umi_count).mean(), 1
    )
    commentary = (
        f"\n[e.g. if a cellBC has intBCs+UMI_counts ('AACG', 15), ('TCTG', 7) then its 'max UMI count' is 15.]"
        f"\n[You are running NovaClone with `min_intbc_umi_count={min_intbc_umi_count}`,"
        f"\nwhich means {pct_cellbcs_which_lose_all_intbcs}% of your cellBCs will lose ALL intBCs."
        f"\nThis is expected for e.g. empty droplets, but if this percentage seems too high"
        f"\nyou might want to consider reducing `min_intbc_umi_count` in NovaClone.]"
    )
    _pre_qc.pre_qc_max_umi_count_per_cellbc_quantiles(
        intbc_table_per_sample=intbc_table_per_sample,
        show_plot=True,
        fig_path=os.path.join(algorithm_qc_plots_dir, "pre_qc_max_umi_count_per_cellbc_quantiles"),
        commentary=commentary,
    )

    umi_counts = pd.concat(
        [intbc_table["UMI_count"] for intbc_table in intbc_table_per_sample.values()]
    )
    pct_rows_dropped = round(100.0 * (umi_counts < min_intbc_umi_count).mean(), 1)
    commentary = (
        f"\n[NovaClone will remove all intBCs with fewer than {min_intbc_umi_count} UMIs "
        f"\n(since you provided `min_intbc_umi_count={min_intbc_umi_count}`)."
        f"\nThus {pct_rows_dropped}% of rows in the intBC table(s) will be dropped.]"
    )
    _pre_qc.pre_qc_umi_distribution(
        intbc_table_per_sample=intbc_table_per_sample,
        show_plot=True,
        fig_path=os.path.join(algorithm_qc_plots_dir, "pre_qc_umi_distribution"),
        commentary=commentary,
    )
    _pre_qc.pre_qc_intbcs_per_cellbc(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        show_plot=True,
        fig_path=os.path.join(algorithm_qc_plots_dir, "pre_qc_intbcs_per_cellbc"),
    )


def qc__before__prune_low_cellbc_count_intbcs(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
    min_intbc_umi_count: int,
    min_intbc_cellbc_count: int,
    algorithm_qc_plots_dir: Optional[str] = None,
):
    if algorithm_qc_plots_dir is None:
        return
    cellbc_count_per_intbc = pd.concat(intbc_table_per_sample.values()).groupby("intBC").size()
    is_pruned = cellbc_count_per_intbc < min_intbc_cellbc_count
    pct_intbcs_to_be_pruned = round(
        100.0 * is_pruned.sum() / max(len(is_pruned), 1), 1
    )
    pct_rows_dropped = round(
        100.0 * cellbc_count_per_intbc[is_pruned].sum() / max(cellbc_count_per_intbc.sum(), 1), 1
    )
    commentary = "\n[A left mode is characteristic of rare intBCs and sequencing errors.]"
    commentary += f"\n[NovaClone will proceed to prune intBCs seen in less than {min_intbc_cellbc_count} cellBCs."
    commentary += f"\nThis amounts to {pct_intbcs_to_be_pruned}% of intBCs,"
    commentary += f"\nwhich account for {pct_rows_dropped}% of rows in the intBC table(s).]"
    _pre_qc.pre_qc_intbc_frequencies(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        show_plot=True,
        fig_path=os.path.join(algorithm_qc_plots_dir, "pre_qc_intbc_frequencies__before__prune_low_cellbc_count_intbcs"),
        commentary=commentary,
    )


def qc__after__prune_low_cellbc_count_intbcs(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
    min_intbc_umi_count: int,
    min_intbc_cellbc_count: int,
    algorithm_qc_plots_dir: Optional[str] = None,
):
    if algorithm_qc_plots_dir is None:
        return
    commentary = f"\n[Distribution after pruning intBCs seen in less than {min_intbc_cellbc_count} cellBCs.]"
    commentary += f"\n[Sequencing errors may remain; they will be pruned in a later step.]"
    _pre_qc.pre_qc_intbc_frequencies(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        show_plot=True,
        fig_path=os.path.join(algorithm_qc_plots_dir, "pre_qc_intbc_frequencies__after__prune_low_cellbc_count_intbcs"),
        commentary=commentary,
        plot_top_intbcs=False,
    )


def qc__after__prune_likely_sequencing_errors(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
    pruned_intbcs: List[IntBCType],
    edit_distance_cutoff: int,
    edit_distances: List[float],
    ratio: float,
    algorithm_qc_plots_dir: Optional[str] = None,
):
    if algorithm_qc_plots_dir is None:
        return
    # We simply plot the distribution of edit distances
    if len(edit_distances) > 0:
        max_edit_distance = int(max(edit_distances))
        plt.hist(
            edit_distances,
            bins=np.arange(0.5, max_edit_distance + 1.5),
            edgecolor="black",
        )
        plt.xticks(range(1, max_edit_distance + 1))
    plt.xlabel("edit distance")
    plt.ylabel("frequency")
    intbc_column = pd.concat(
        [intbc_table["intBC"] for intbc_table in intbc_table_per_sample.values()]
    )
    is_pruned = intbc_column.isin(set(pruned_intbcs))
    pct_intbcs_to_be_pruned = round(
        100.0 * intbc_column[is_pruned].nunique() / max(intbc_column.nunique(), 1), 1
    )
    pct_rows_dropped = round(100.0 * is_pruned.sum() / max(len(is_pruned), 1), 1)
    title = "Distribution of edit distances for highly co-occuring intBCs in the intBC graph"
    title += f"\n[Two intBCs i and j are 'highly co-occuring' if:"
    title += f"\ncounts(i, j) / min(counts(i), counts(j)) >= {ratio}]"
    title += "\n[The left tail may contain sequencing errors;"
    title += f"\nNovaClone prunes the less abundant intBC of each pair where edit distance <= {edit_distance_cutoff}."
    title += f"\nThis amounts to {pct_intbcs_to_be_pruned}% of intBCs,"
    title += f"\nwhich account for {pct_rows_dropped}% of rows in the intBC table(s);"
    title += "\nyou can change this cutoff via `edit_distance_cutoff` in NovaClone.]"
    plt.title(title)
    plt.savefig(os.path.join(algorithm_qc_plots_dir, "edit_distance_distribution"), bbox_inches='tight', dpi=300)
    plt.show()
    plt.close()


def qc__before__keep_reliable_edges(
    intbc_graph: GraphType,
    ratio_cutoff: float,
    algorithm_qc_plots_dir: Optional[str] = None,
):
    if algorithm_qc_plots_dir is None:
        return
    edge_counts, intbc_counts = intbc_graph
    ratios = [
        co_counts / min(intbc_counts[intbc], intbc_counts[neighbor])
        for intbc, neighbors in edge_counts.items()
        for neighbor, co_counts in neighbors.items()
        if intbc < neighbor
    ]
    pct_edges_dropped = round(
        100.0 * sum(ratio < ratio_cutoff for ratio in ratios) / max(len(ratios), 1), 1
    )
    plt.hist(ratios, bins=np.linspace(0, 1, 51), edgecolor="black")
    plt.axvline(ratio_cutoff, color="red", linestyle="--")
    plt.xlabel("ratio")
    plt.ylabel("Number of edges with this ratio")
    plt.title(
        "Distribution of edge ratios in the intBC graph"
        "\n(ratio(intBC i, intBC j) = counts(intBC i, intBC j) / min(counts(intBC i), counts(intBC j)))"
        "\n[Edges with a low ratio are likely due to noise (e.g. multiplets)"
        "\nrather than to the two intBCs being integrations of the same clone."
        f"\nNovaClone will drop all edges with ratio < {ratio_cutoff} (red line)."
        f"\nThis amounts to {pct_edges_dropped}% of the {len(ratios)} edges.]"
        "\n[The ratio distribution is highly skewed, so NovaClone is robust to the 0.5 cutoff.]"
    )
    plt.savefig(os.path.join(algorithm_qc_plots_dir, "edge_ratio_distribution"), bbox_inches='tight', dpi=300)
    plt.show()
    plt.close()



def _clone_calling_algorithm(
    # Phase 1 parameters
    intbc_table_per_sample: Dict[str, pd.DataFrame],
    min_intbc_umi_count: int = 10,
    custom_intbc_filtering_function: Callable[[str], bool] = lambda intbc: False,
    min_clone_size: int = 10,
    edit_distance_cutoff: int = 4,
    # Phase 2 parameters
    min_intbc_fraction: float = 0.01,  # Min fraction of the clone's cells containing an intBC to include it in the clone's intBC set.
    min_intbc_cellbc_count_phase_2: Optional[int] = None,  # If `None`, defaults to `min_intbc_cellbc_count` value
    edit_distance_cutoff_phase_2: Optional[int] = None,  # If `None`, defaults to `edit_distance_cutoff` value
    # Recursive step parameters
    recursive: bool = False,
    recursive_min_fraction_uniquely_mapped_cells_to_recurse: float = 0.7,
    # algorithm QC plots for detecting issues with algorithm parameters
    algorithm_qc_plots_dir: Optional[str] = None,
    ##### Private parameters, set e.g. by the recursive clone calls #####
    _min_overlap: int = 2,  # Min overlap for merging coresets and for assigning cells to coresets.
    _size_of_small_coresets: int = 2,  # Small coresets require a "min overlap of only 1" for cell assignment, achieved through increasing the multiplicity of their intBCs.
    _effective_size_frequency_cutoff: Optional[float] = 0.5,  # If given, a coreset larger than `_size_of_small_coresets` is effectively small if its next most frequent intBC (among cells overlapping it in at least `_min_overlap` intBCs) is in fewer than this fraction of those cells; its `_size_of_small_coresets` most frequent intBCs then get multiplicity 2. Not applied in recursive calls.
    _min_intbc_frequency_for_rescuing_stragglers: float = 0.5,  # Assign unassigned cells through the unique intBCs of each clone that are carried by at least this fraction of its confidently assigned cells. Any value above 1 (e.g. `float("inf")`) disables this. Not applied in recursive calls.
    _flag_cells_with_foreign_intbcs: bool = True,  # Toggles doublet detection at the end of Phase 2. Treats cells carrying intBCs foreign to their clone's intBC set as multiplets. Not applied in recursive calls.
    _validate_inputs: bool = True, # Private parameter. Sanity checks the input data. Recursive calls skip re-validation as data has already been validated.
) -> CloneCallingAlgorithmReturnType:
    min_intbc_cellbc_count = min(10, min_clone_size)  # We never need more than 10 thanks to statistical phase transition, as discussed in our paper. If the user wants to find smaller clones though, we *must* lower this.
    if recursive:
        if min_intbc_fraction > 0.05:
            raise ValueError("When using recursive mode, we recommend (and will enforce) using: min_intbc_fraction <= 0.05. Otherwise, the subclonal intBCs will be discarded and little recursive structure will be found.")

    if edit_distance_cutoff_phase_2 is None:
        edit_distance_cutoff_phase_2 = edit_distance_cutoff

    if min_intbc_cellbc_count_phase_2 is None:
        min_intbc_cellbc_count_phase_2 = min_intbc_cellbc_count

    st = time.time()
    logger.info(
        "*********************************************************************************"
    )
    logger.info(
        '***** Phase 1 of algorithm: Construct clonal signatures (a.k.a. "coresets") *****'
    )
    logger.info(
        "*********************************************************************************"
    )

    # Validate arguments (skipped on recursive calls — schema already checked).
    if _validate_inputs:
        validate_intbc_table_per_sample(intbc_table_per_sample=intbc_table_per_sample)
    original_intbc_table_per_sample = deepcopy(
        intbc_table_per_sample
    )  # Phase 2 starts from the original intBC table.
    for sample in intbc_table_per_sample:
        if "_" in sample:
            raise ValueError("The sample names should not contain underscores.")

    if algorithm_qc_plots_dir is not None:
        os.makedirs(algorithm_qc_plots_dir, exist_ok=True)

    # TODO: plot raw edit distance distribution? (Pre-QC plots already show this)

    # Filter intBCs based on min_intbc_umi_count
    qc_plots__before__prune_low_umi_count_intbcs(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        algorithm_qc_plots_dir=algorithm_qc_plots_dir,
    )
    intbc_table_per_sample = prune_low_umi_count_intbcs(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        validate=False,
    ).intbc_table_per_sample

    # Filter intBCs based on `custom_intbc_filtering_function`
    intbc_table_per_sample = prune_custom_intbcs(
        intbc_table_per_sample=intbc_table_per_sample,
        custom_intbc_filtering_function=custom_intbc_filtering_function,
        validate=False,
    ).intbc_table_per_sample

    # Filter intBCs based on `min_intbc_cellbc_count`
    qc__before__prune_low_cellbc_count_intbcs(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        min_intbc_cellbc_count=min_intbc_cellbc_count,
        algorithm_qc_plots_dir=algorithm_qc_plots_dir,
    )
    intbc_table_per_sample = prune_low_cellbc_count_intbcs(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_cellbc_count=min_intbc_cellbc_count,
        validate=False,
    ).intbc_table_per_sample
    qc__after__prune_low_cellbc_count_intbcs(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        min_intbc_cellbc_count=min_intbc_cellbc_count,
        algorithm_qc_plots_dir=algorithm_qc_plots_dir,
    )

    # Build the intBC graph.
    intbc_graph = build_intbc_graph(
        intbc_table_per_sample=intbc_table_per_sample,
    ).intbc_graph

    # Prune intBCs with small edit distance and high co-occurrence to some more
    # frequent intBC. This gets rid of sequencing errors that the UMI count filter didn't.
    prune_likely_sequencing_errors_return = prune_likely_sequencing_errors(
        intbc_graph=intbc_graph,
        edit_distance_cutoff=edit_distance_cutoff,  # noqa
        co_occurrence_cutoff=0.5,
    )
    qc__after__prune_likely_sequencing_errors(
        intbc_table_per_sample=intbc_table_per_sample,
        pruned_intbcs=prune_likely_sequencing_errors_return.sequencing_errors_filtered,
        edit_distance_cutoff=edit_distance_cutoff,
        algorithm_qc_plots_dir=algorithm_qc_plots_dir,
        ratio=0.5,
        edit_distances=prune_likely_sequencing_errors_return.edit_distances,
    )
    intbc_graph = prune_likely_sequencing_errors_return.intbc_graph
    pruned_sequencing_errors = (
        prune_likely_sequencing_errors_return.sequencing_errors_and_originals
    )

    # Keep reliable edges only, i.e. edges which represent real co-expression of intBCs
    # rather than spurious edges from multiplets.
    _reliable_edges_step__ratio_cutoff = 0.5
    qc__before__keep_reliable_edges(
        intbc_graph=intbc_graph,
        ratio_cutoff=_reliable_edges_step__ratio_cutoff,
        algorithm_qc_plots_dir=algorithm_qc_plots_dir,
    )
    intbc_graph = keep_reliable_edges(
        intbc_graph=intbc_graph,
        ratio_cutoff=_reliable_edges_step__ratio_cutoff,
    ).intbc_graph

    # Infer preliminary clonal signatures by merging cliques
    preliminary_coresets = find_maximal_coresets(
        graph=intbc_graph,
        min_overlap_for_merging_coresets=_min_overlap,
        size_of_small_coresets=_size_of_small_coresets,
    ).maximal_coresets

    # Find aliased coresets; we first need to assign the cells to the coresets.
    # For this, we first need to refine the cellBC mapping rule: putative signatures
    # of effective size < 3 need to relax their mapping rule to allow an intersection
    # of 1 with the top 2 intBCs. We use the same trick as in `find_maximal_coresets`,
    # simply doubling the top 2 intBCs in the signatures of effective size < 2, so that
    # we obtain a reduction to the 2-intBC intersection rule.
    logger.info("Going to compute_coreset_co_assignment_matrix ...")
    cellbc_intbc_sets = _cell_intbc_sets_from_intbc_tables(
        intbc_table_per_sample=intbc_table_per_sample,
    )
    if _effective_size_frequency_cutoff is not None:
        preliminary_coresets = _duplicate_top_2_intbcs_of_effectively_small_coresets(
            coresets=preliminary_coresets,
            cellbc_intbc_sets=cellbc_intbc_sets,
            effective_size_frequency_cutoff=_effective_size_frequency_cutoff,
        )
    # Now that we have the relaxed cellBC mapping rule in place, we de-alias the coresets.
    # Essentially, `find_maximal_coresets` used second-order information to de-alias, but
    # now that we have larger intBC sets, we can exploit higher-order information.
    preliminary_coreset_co_assignment_matrix = compute_coreset_co_assignment_matrix(
        cellbc_intbc_sets=cellbc_intbc_sets,
        coresets=preliminary_coresets,
        min_overlap_for_assigning_cellbc=_min_overlap,
    ).coreset_co_assignment_matrix
    # Prune preliminary signatures that are aliased (so we end with one per clone)
    clonal_signatures = prune_coresets(
        coresets=preliminary_coresets,
        coreset_co_assignment_matrix=preliminary_coreset_co_assignment_matrix,
        co_occurrence_cutoff=0.5,
        min_cells_assigned=min_clone_size,
    ).coresets
    # We are done with phase 1! Now each clonal signature identifies (with high probability)
    # one and only one clone. Furthermore, the signatures have duplicated intBCs so that the
    # cellBC mapping rule is equivalent to just an intersection of 2.

    logger.info("********************************************************************")
    logger.info("***** Phase 2 of algorithm: Call clones from clonal signatures *****")
    logger.info("********************************************************************")

    call_clones_from_coresets_return = call_clones_from_coresets(
        intbc_table_per_sample=original_intbc_table_per_sample,  # We start from the raw data again, to completely decouple both steps
        min_intbc_umi_count=min_intbc_umi_count,
        coresets=clonal_signatures,  # Each uniquely identifies a clone in the data now
        min_intbc_counts_for_adding_intbc_to_clone_intbc_set=min_intbc_cellbc_count_phase_2,
        min_intbc_fraction_for_adding_to_clone_intbc_set=min_intbc_fraction,
        edit_distance_cutoff=edit_distance_cutoff_phase_2,
        custom_intbc_filtering_function=custom_intbc_filtering_function,
        min_overlap_for_assigning_cellbc=_min_overlap,  # (In the recursive calls this is 1 instead of 2)
        min_intbc_frequency_for_rescuing_stragglers=_min_intbc_frequency_for_rescuing_stragglers,
        flag_cells_with_foreign_intbcs=_flag_cells_with_foreign_intbcs,  # (Refined doublet detection)
        validate=False,
    )
    clone_call = call_clones_from_coresets_return.clone_call

    # Remove empty clones -- can happen in very extreme cases (low quality input data)
    # due to e.g. the intBC quality filter in step 2 rejecting even the intBCs in the
    # clonal signature, leading to a clone with empty intBC set.
    clone_call = remove_empty_clones(clone_call)

    # Call recursively on each clone, if requested.
    if recursive:
        recursive_clone_call = {}
        recursive_clone_call_integration_hierarchy = {}
        rows_per_cellbc_per_sample = {  # We precompute this to build the intBC table for each clone quickly.
            sample: intbc_table.groupby("cellBC", sort=False).indices
            for sample, intbc_table in original_intbc_table_per_sample.items()
        }
        clones = list(clone_call.clone_to_cells_mapping.keys())
        for clone in clones:
            logger.info(f"Recursively calling clones on clone: {clone} ...")

            cells_in_clone = sorted(list(clone_call.clone_to_cells_mapping[clone]))
            # A clone may span multiple samples
            cells_in_clone_per_sample = defaultdict(set)
            for cell in cells_in_clone:
                sample, cellbc = cell.split("_", 1)
                cells_in_clone_per_sample[sample].add(cellbc)

            # We pop intBCs from the clone's full intBC set until the graph disconnects.
            # Since we want to start from a connected graph, we restrict the graph to the
            # connected component of the clonal signature. (note: in principle this could
            # already be disconnected based on the intBC filters, but it is rare).
            clone_id = int(clone[len("clone_") :])
            clonal_signature = clonal_signatures[clone_id]  # Kept to find the connected component later.
            clone_intbc_set = clone_call.clone_intbc_sets[clone]
            intbc_set_to_disconnect = set(clone_intbc_set)

            # Phase 1: Identify the progenitor intBC set.
            # We first subset the intbc table to the cells in this clone,
            # and to the intBCs in this clone (since we know they are high
            # quality intBCs at this point, i.e. they do not contain sequencing
            # errors nor homoplastic intBCs).
            intbc_table_per_sample_for_clone = _subset_intbc_tables(
                intbc_table_per_sample=original_intbc_table_per_sample,
                rows_per_cellbc_per_sample=rows_per_cellbc_per_sample,
                cellbcs_per_sample=cells_in_clone_per_sample,
                intbcs=intbc_set_to_disconnect,
            )
            if _is_empty(intbc_table_per_sample_for_clone):
                logger.info(
                    "intbc_table_per_sample_for_clone empty (case #1). Not recursing on clone."
                )
                recursive_clone_call[clone] = None
                recursive_clone_call_integration_hierarchy[clone] = (
                    clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                    None,
                )
                continue
            # Filter intBCs based on min_intbc_umi_count
            intbc_table_per_sample_for_clone = prune_low_umi_count_intbcs(
                intbc_table_per_sample=intbc_table_per_sample_for_clone,
                min_intbc_umi_count=min_intbc_umi_count,
                validate=False,
            ).intbc_table_per_sample
            if _is_empty(intbc_table_per_sample_for_clone):
                logger.info(
                    "intbc_table_per_sample_for_clone empty (case #2). Not recursing on clone."
                )
                recursive_clone_call[clone] = None
                recursive_clone_call_integration_hierarchy[clone] = (
                    clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                    None,
                )
                continue
            # Filter intBCs based on `custom_intbc_filtering_function`
            intbc_table_per_sample_for_clone = prune_custom_intbcs(
                intbc_table_per_sample=intbc_table_per_sample_for_clone,
                custom_intbc_filtering_function=custom_intbc_filtering_function,
                validate=False,
            ).intbc_table_per_sample
            if _is_empty(intbc_table_per_sample_for_clone):
                logger.info(
                    "intbc_table_per_sample_for_clone empty (case #3). Not recursing on clone."
                )
                recursive_clone_call[clone] = None
                recursive_clone_call_integration_hierarchy[clone] = (
                    clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                    None,
                )
                continue
            # Filter intBCs based on `min_intbc_cellbc_count`
            intbc_table_per_sample_for_clone = prune_low_cellbc_count_intbcs(
                intbc_table_per_sample=intbc_table_per_sample_for_clone,
                min_intbc_cellbc_count=min_intbc_cellbc_count,
                validate=False,
            ).intbc_table_per_sample
            if _is_empty(intbc_table_per_sample_for_clone):
                logger.info(
                    "intbc_table_per_sample_for_clone empty (case #4). Not recursing on clone."
                )
                recursive_clone_call[clone] = None
                recursive_clone_call_integration_hierarchy[clone] = (
                    clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                    None,
                )
                continue
            # Build intBC graph for this clone
            intbc_graph_for_clone = build_intbc_graph(
                intbc_table_per_sample=intbc_table_per_sample_for_clone,
            ).intbc_graph
            # Keep reliable edges only
            intbc_graph_for_clone = keep_reliable_edges(
                intbc_graph=intbc_graph_for_clone,
                ratio_cutoff=_reliable_edges_step__ratio_cutoff,
            ).intbc_graph
            intbc_graph_for_clone = _restrict_to_connected_components_of(
                intbc_graph=intbc_graph_for_clone,
                intbcs=clonal_signature,
            )
            progenitor_intbc_set = set()
            all_intbcs_popped = False
            while _is_connected(intbc_graph_for_clone):
                if len(intbc_graph_for_clone[1]) == 0:
                    # We have popped all the intBCs. I.e. there was no subclonal structure left.
                    all_intbcs_popped = True
                    break
                intbc, intbc_graph_for_clone = _pop_highest_frequency_vertex(
                    intbc_graph_for_clone
                )
                progenitor_intbc_set.add(intbc)
            if all_intbcs_popped or len(progenitor_intbc_set) == 0:
                # There was no subclonal structure left.
                recursive_clone_call[clone] = None
                recursive_clone_call_integration_hierarchy[clone] = (
                    clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                    None,
                )
                logger.info(
                    "All intBCs popped when trying to identify progenitor intBC set, or "
                    "progenitor_intbc_set empty. No subclonal structure found. Will not "
                    "try to recurse."
                )
                continue
            # If we are here, it means we were able to disconnect the graph.
            # Therefore, unless the two (or more) components are aliased, we have a subclonal structure
            # which we are ready to uncover using the recursive call.
            logger.info(
                f"Putative progenitor intBC set found (will proceed to call clones recursively excluding these intBCs): {progenitor_intbc_set}"
            )

            # Phase 2: Remove progenitor intBC set, and call recursively.
            # Note that in the recursive call, we can just retain the intBCs
            # in the clone's intBC set. This ensures there are no more
            # sequencing errors nor homoplastic intBCs, simplifying the
            # recursive clone call.
            intbcs_for_recursive_call = clone_intbc_set - progenitor_intbc_set
            intbc_table_per_sample_for_clone = _subset_intbc_tables(
                intbc_table_per_sample=original_intbc_table_per_sample,
                rows_per_cellbc_per_sample=rows_per_cellbc_per_sample,
                cellbcs_per_sample=cells_in_clone_per_sample,
                intbcs=intbcs_for_recursive_call,
            )
            recursive_clone_call__for_this_clone = _clone_calling_algorithm(
                intbc_table_per_sample=intbc_table_per_sample_for_clone,  # This no longer contains sequencing errors not homoplastic intBCs.
                min_intbc_umi_count=min_intbc_umi_count,  # OK (still need it to discard intra-clone background RNA)
                custom_intbc_filtering_function=custom_intbc_filtering_function,  # Doesn't matter (OK)
                min_clone_size=min_clone_size,  # OK
                edit_distance_cutoff=edit_distance_cutoff,  # Doesn't actually matter since there are no sequencing errors at this point
                _min_overlap=1,  # There is no homoplasy at this point, so coresets are just connected components and a single intBC suffices to assign a cell.
                min_intbc_cellbc_count_phase_2=min_intbc_cellbc_count_phase_2,  # OK (And maybe one can even lower it)
                min_intbc_fraction=min_intbc_fraction,  # OK.
                edit_distance_cutoff_phase_2=edit_distance_cutoff_phase_2,  # Doesn't actually matter since there are no sequencing errors at this point
                recursive=True,
                recursive_min_fraction_uniquely_mapped_cells_to_recurse=recursive_min_fraction_uniquely_mapped_cells_to_recurse,
                _size_of_small_coresets=0,  # Again, there is no homoplasy, so we can turn this off.
                _effective_size_frequency_cutoff=None,
                _min_intbc_frequency_for_rescuing_stragglers=float("inf"),  # No homoplasy, so every intBC can be used to rescue stragglers.
                _flag_cells_with_foreign_intbcs=False,  # Nothing is really foreign any more (cells are known to belong to this clone).
                _validate_inputs=False,
                algorithm_qc_plots_dir=None,
            )
            # Check how many cells were mapped in the recursive clone call, to determine if we should retain the recursive split.
            num_subclones_found = len(
                recursive_clone_call__for_this_clone.clone_call.clone_to_cells_mapping
            )
            logger.info(
                f"Found {num_subclones_found} clones in recursive call, with intBC sets: {recursive_clone_call__for_this_clone.clone_call.clone_intbc_sets}"
            )
            uniquely_mapped_cells_in_recursive_clone_call = sum(
                [
                    len(cells_in_subclone)
                    for cells_in_subclone in recursive_clone_call__for_this_clone.clone_call.clone_to_cells_mapping.values()
                ]
            )
            fraction_uniquely_mapped_cells_in_recursive_clone_call = (
                uniquely_mapped_cells_in_recursive_clone_call / len(cells_in_clone)
            )
            logger.info(
                f"fraction_uniquely_mapped_cells_in_recursive_clone_call = {fraction_uniquely_mapped_cells_in_recursive_clone_call}"
            )
            if (
                len(
                    recursive_clone_call__for_this_clone.clone_call.clone_to_cells_mapping
                )
                == 1
            ):
                logger.info(
                    f"While is able to disconnect the coreset intBC graph, I was only able to find one subclone. This may be because either (1) the coresets were aliased, or (2) the subclonal structure was too small to be detected. Hence I will not recurse and just retain the original clone."
                )
                recursive_clone_call[clone] = None
                recursive_clone_call_integration_hierarchy[clone] = (
                    clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                    None,
                )
            elif (
                len(
                    recursive_clone_call__for_this_clone.clone_call.clone_to_cells_mapping
                )
                >= 2
            ):
                if (
                    fraction_uniquely_mapped_cells_in_recursive_clone_call
                    >= recursive_min_fraction_uniquely_mapped_cells_to_recurse
                ):
                    logger.info(
                        f"Recursive clone call found {num_subclones_found} subclones, and enough cells were uniquely mapped to these subclones ({fraction_uniquely_mapped_cells_in_recursive_clone_call}). Accepting the recursive decomposition."
                    )
                    recursive_clone_call[clone] = recursive_clone_call__for_this_clone
                    recursive_clone_call_integration_hierarchy[clone] = (
                        progenitor_intbc_set,
                        recursive_clone_call__for_this_clone.recursive_clone_call_integration_hierarchy,
                    )
                else:
                    logger.info(
                        f"Recursive clone call found {num_subclones_found} subclones, but not enough cells were uniquely mapped to these subclones ({fraction_uniquely_mapped_cells_in_recursive_clone_call}). Hence I will not recurse and just retain the original clone."
                    )
                    recursive_clone_call[clone] = None
                    recursive_clone_call_integration_hierarchy[clone] = (
                        clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                        None,
                    )
            else:
                # No clones found.
                logger.info(
                    f"No subclonal structure found (i.e.). Hence I will not recurse and just retain the original clone."
                )
                recursive_clone_call[clone] = None
                recursive_clone_call_integration_hierarchy[clone] = (
                    clone_intbc_set,  # Note that we use the clone intBC set, to make sure we include everything.
                    None,
                )
    else:
        recursive_clone_call = None
        recursive_clone_call_integration_hierarchy = None

    sanity_check_clone_call(clone_call)

    total_time = time.time() - st
    res = CloneCallingAlgorithmReturnType(
        clone_call=clone_call,
        recursive_clone_call=recursive_clone_call,
        recursive_clone_call_integration_hierarchy=recursive_clone_call_integration_hierarchy,
        total_time=total_time,
        metadata={
            "pruned_sequencing_errors": pruned_sequencing_errors,
        },
    )
    return res


def _get_clone_to_cellbcs(
    clone_call: CloneCallType,
) -> Dict[CloneType, List[CellBCType]]:
    """
    Return the set of cellBCs mapping (uniquely, i.e. eliminating multiplets)
    to each clone.
    """
    res = defaultdict(list)
    for cellbc, clones in clone_call.cell_to_clones_mapping.items():
        if len(clones) == 1:  # I.e. we ignore multiplets
            clone = list(clones)[0]
            res[clone].append(cellbc)
    return res


def _check_are_clones(
    clone_call: CloneCallType, expected_clones: List[List[CellBCType]]
) -> None:
    """
    Raise error if the clone_call does not have the .
    """
    clone_to_cellbcs = _get_clone_to_cellbcs(clone_call=clone_call)
    expected_clones = sorted([sorted(x) for x in expected_clones])
    actual_clones = sorted([sorted(x) for x in clone_to_cellbcs.values()])
    if expected_clones != actual_clones:
        raise ValueError(
            f"Expected clones:\n"
            f"{expected_clones}\n"
            f"but actual clones:\n"
            f"{actual_clones}"
        )


def test_clone_calling_algorithm_mini():
    """
    Just tests that the clone calling algorithm runs on a trivial case.

    In this test case, there are two clones characterized by the intBC sets
    ["AAA", "BBB", "CCC"] and ["DDD", "EEE", "FFF"] respectively. The first
    clone contains the cellBCs ["cellBC_1", "cellBC_2"] whereas the second
    clone contains the cellBCs ["cellBC_3", "cellBC_4", "cellBC_5"].

    Uniquely assigned cells should have ``cell_intbc_sets`` equal to the
    intersection of their observed intBCs with their clone's intBC set.
    """
    intbc_table = pd.DataFrame(
        data=[
            ["cellBC_1", "AAA", 40],
            ["cellBC_1", "BBB", 40],
            # ["cellBC_1", "CCC", 40], # Exclude this to make test more interesting.
            ["cellBC_2", "AAA", 40],
            ["cellBC_2", "BBB", 40],
            ["cellBC_2", "CCC", 40],
            ["cellBC_3", "DDD", 40],
            ["cellBC_3", "EEE", 40],
            ["cellBC_3", "FFF", 40],
            ["cellBC_4", "DDD", 40],
            ["cellBC_4", "EEE", 40],
            ["cellBC_4", "FFF", 40],
            ["cellBC_5", "DDD", 9],  # Low UMI count to make the test more interesting.
            ["cellBC_5", "EEE", 40],
            ["cellBC_5", "FFF", 40],
            ["cellBC_5", "FFH", 15], # Sequencing error.
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )

    clone_call = clone_calling_algorithm(
        intbc_table_per_sample={"sample1": intbc_table},
        min_clone_size=1,
        # Collapse 1-edit neighbors of an already-kept intBC (drops FFH vs FFF).
        edit_distance_cutoff=1,
        verbose=False,
    ).clone_call
    _check_are_clones(
        clone_call=clone_call,
        expected_clones=[
            {"sample1_cellBC_1", "sample1_cellBC_2"},
            {"sample1_cellBC_3", "sample1_cellBC_4", "sample1_cellBC_5"},
        ],
    )
    assert clone_call.clone_intbc_sets["clone_0"] == set(["AAA", "BBB", "CCC"])
    assert clone_call.clone_intbc_sets["clone_1"] == set(["DDD", "EEE", "FFF"])
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_1"] == set(["clone_0"])
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_2"] == set(["clone_0"])
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_3"] == set(["clone_1"])
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_4"] == set(["clone_1"])
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_5"] == set(["clone_1"])

    clone0_intbcs = {"AAA", "BBB", "CCC"}
    clone1_intbcs = {"DDD", "EEE", "FFF"}
    assert clone_call.cell_intbc_sets["sample1_cellBC_1"] == {"AAA", "BBB"}
    assert clone_call.cell_intbc_sets["sample1_cellBC_2"] == clone0_intbcs
    assert clone_call.cell_intbc_sets["sample1_cellBC_3"] == clone1_intbcs
    assert clone_call.cell_intbc_sets["sample1_cellBC_4"] == clone1_intbcs
    assert clone_call.cell_intbc_sets["sample1_cellBC_5"] == {"EEE", "FFF"}


def test_recursive_clone_calling_algorithm_mini():
    """
    Just tests that the resursive clone calling algorithm runs on a small case.

    Subclone structure is:
    
        root
         |
        A,B  (first round of integration)
         |
        /  \
       C    D  (second round of integration)
       |    |
      ABC  ABD
    """

    intbc_table = pd.DataFrame(
        data=[
            ["cellBC_1", "AAA", 40],
            ["cellBC_1", "BBB", 40],
            ["cellBC_1", "CCC", 40],
            ["cellBC_11", "AAA", 40],
            ["cellBC_11", "BBB", 40],
            ["cellBC_11", "CCC", 40],
            ["cellBC_2", "AAA", 40],
            ["cellBC_2", "BBB", 40],
            ["cellBC_2", "CCC", 40],
            ["cellBC_22", "AAA", 40],
            ["cellBC_22", "BBB", 40],
            ["cellBC_22", "CCC", 40],
            ["cellBC_3", "AAA", 40],
            ["cellBC_3", "BBB", 40],
            ["cellBC_3", "DDD", 40],
            ["cellBC_33", "AAA", 40],
            ["cellBC_33", "BBB", 40],
            ["cellBC_33", "DDD", 40],
            ["cellBC_4", "AAA", 40],
            ["cellBC_4", "BBB", 40],
            ["cellBC_4", "DDD", 40],
            ["cellBC_44", "AAA", 40],
            ["cellBC_44", "BBB", 40],
            ["cellBC_44", "DDD", 40],
            ["cellBC_5", "AAA", 40],  # Cell must be unmapped in the recursion
            ["cellBC_5", "BBB", 40],
            ["cellBC_6", "AAA", 40],  # Intra-clonal doublet.
            ["cellBC_6", "BBB", 40],
            ["cellBC_6", "CCC", 40],
            ["cellBC_6", "DDD", 40],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )

    clone_call_namedtuple = clone_calling_algorithm(
        intbc_table_per_sample={"sample1": intbc_table},
        min_clone_size=1,
        edit_distance_cutoff=0,
        recursive=True,
        verbose=False,
    )
    clone_call = clone_call_namedtuple.clone_call
    recursive_clone_call = clone_call_namedtuple.recursive_clone_call
    _check_are_clones(
        clone_call=clone_call,
        expected_clones=[
            [
                "sample1_cellBC_1",
                "sample1_cellBC_11",
                "sample1_cellBC_2",
                "sample1_cellBC_22",
                "sample1_cellBC_3",
                "sample1_cellBC_33",
                "sample1_cellBC_4",
                "sample1_cellBC_44",
                "sample1_cellBC_5",
                "sample1_cellBC_6",
            ],
        ],
    )
    _check_are_clones(
        clone_call=recursive_clone_call["clone_0"].clone_call,
        expected_clones=[
            [
                "sample1_cellBC_1",
                "sample1_cellBC_11",
                "sample1_cellBC_2",
                "sample1_cellBC_22",
            ],
            [
                "sample1_cellBC_3",
                "sample1_cellBC_33",
                "sample1_cellBC_4",
                "sample1_cellBC_44",
            ],
        ],
    )
    logger.info(
        f"clone_call_namedtuple.recursive_clone_call_integration_hierarchy = {clone_call_namedtuple.recursive_clone_call_integration_hierarchy}"
    )
    assert clone_call_namedtuple.recursive_clone_call_integration_hierarchy == {
        "clone_0": (
            {"AAA", "BBB"},
            {
                "clone_0": ({"CCC"}, None),
                "clone_1": ({"DDD"}, None),
            },
        ),
    }


def test_recursive_clone_calling_algorithm_larger():
    """
    Same as test_recursive_clone_calling_algorithm_mini but with many cells.

    Subclone structure is:

        root
         |
        A,B  (first round of integration)
         |
        /  \
       C    D  (second round of integration)
       |    |
      ABC  ABD
    """

    n_cell_copies = 10

    intbc_table = pd.DataFrame(
        data=[
            [f"cellBC_1_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_1_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_1_{i}", "CCC", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_11_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_11_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_11_{i}", "CCC", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_2_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_2_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_2_{i}", "CCC", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_22_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_22_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_22_{i}", "CCC", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_3_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_3_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_3_{i}", "DDD", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_33_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_33_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_33_{i}", "DDD", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_4_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_4_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_4_{i}", "DDD", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_44_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_44_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_44_{i}", "DDD", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_5_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_5_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_6_{i}", "AAA", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_6_{i}", "BBB", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_6_{i}", "CCC", 40] for i in range(n_cell_copies)
        ] + [
            [f"cellBC_6_{i}", "DDD", 40] for i in range(n_cell_copies)
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )

    clone_call_namedtuple = clone_calling_algorithm(
        intbc_table_per_sample={"sample1": intbc_table},
        edit_distance_cutoff=0,
        recursive=True,
        verbose=False,
    )
    clone_call = clone_call_namedtuple.clone_call
    recursive_clone_call = clone_call_namedtuple.recursive_clone_call
    _check_are_clones(
        clone_call=clone_call,
        expected_clones=[  # all cells
            [f"sample1_cellBC_1_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_11_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_2_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_22_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_3_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_33_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_4_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_44_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_5_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_6_{i}" for i in range(n_cell_copies)]
        ],
    )
    _check_are_clones(
        clone_call=recursive_clone_call["clone_0"].clone_call,
        expected_clones=[[]
            + [f"sample1_cellBC_1_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_11_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_2_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_22_{i}" for i in range(n_cell_copies)]
        ] + [ []
            + [f"sample1_cellBC_3_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_33_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_4_{i}" for i in range(n_cell_copies)]
            + [f"sample1_cellBC_44_{i}" for i in range(n_cell_copies)]
        ],
    )
    logger.info(
        f"clone_call_namedtuple.recursive_clone_call_integration_hierarchy = {clone_call_namedtuple.recursive_clone_call_integration_hierarchy}"
    )
    assert clone_call_namedtuple.recursive_clone_call_integration_hierarchy == {
        "clone_0": (
            {"AAA", "BBB"},
            {
                "clone_0": ({"CCC"}, None),
                "clone_1": ({"DDD"}, None),
            },
        ),
    }


def test_recursive_clone_calling_algorithm_on_real_data():
    """
    Tests the recursive clone calling algorithm on real data.
    """
    res = clone_calling_algorithm(
        intbc_table_per_sample={
            "3B": pd.read_csv(
                "notebooks/test_data/3B_clone_11_intBC_table_per_sample.csv"
            )
        },
        recursive=True,
        verbose=False,
    )

    clone_to_cells_mapping = res.clone_call.clone_to_cells_mapping
    clone_intbc_sets = res.clone_call.clone_intbc_sets
    cell_intbc_sets = res.clone_call.cell_intbc_sets

    clone = "clone_0"

    cells_in_clone = clone_to_cells_mapping[clone]

    intbc_co_counts = pd.DataFrame(
        np.zeros(shape=(len(clone_intbc_sets[clone]), len(clone_intbc_sets[clone]))),
        index=sorted(list(clone_intbc_sets[clone])),
        columns=sorted(list(clone_intbc_sets[clone])),
    )

    for cell in cells_in_clone:
        cell_intbc_list = list(cell_intbc_sets[cell])
        for i in range(len(cell_intbc_list)):
            intbc_i = cell_intbc_list[i]
            for j in range(len(cell_intbc_list)):
                intbc_j = cell_intbc_list[j]
                intbc_co_counts.loc[intbc_i, intbc_j] += 0.5
                intbc_co_counts.loc[intbc_j, intbc_i] += 0.5

    g = sns.clustermap(intbc_co_counts)

    ### This would show the co-occurrence matrix with the rows and columns reordered
    ### according to the hierarchical clustering.
    # # Get the reordered row and column indices
    # row_order = g.dendrogram_row.reordered_ind
    # col_order = g.dendrogram_col.reordered_ind

    # # Reorder the matrix
    # reordered_matrix = intbc_co_counts.iloc[row_order, col_order]

    # # Print or use the reordered matrix
    # print(reordered_matrix)

    assert res.recursive_clone_call_integration_hierarchy == {
        "clone_0": (
            {
                "CCTATGGAAAATGT",
                "CGTCGTAATCGTCT",
                "GCCCCTAATATAAG",
                "GCTAGCGACGTTCG",
                "TTTGCCCTGCAAAC",
            },
            {
                "clone_0": (
                    {
                        "AAATGAGCATTACG",
                        "CGGTTCAACGAGTA",
                        "GTAGTGACTGACTG",
                        "TCTTCAGTTTTAAT",
                    },
                    None,
                ),
                "clone_1": (
                    {
                        "ACATTGAACATCTT",
                        "ACATTGGAGGCCGA",
                        "ACTATTAATCTGCT",
                        "GGGCCCCGCGCTTA",
                    },
                    None,
                ),
                "clone_2": (
                    {"ATTCCTGCTGTACG", "CTTCAACCATTTTG", "GTTGAGTGTCGTCT"},
                    None,
                ),
                "clone_3": (
                    {
                        "CAAAATCTGATAAA",
                        "CTATTTTCATTAAT",
                        "GCTACCTGCCAGCG",
                        "GTCCCCCAATCTGC",
                        "TTCATTTCTTACGA",
                    },
                    None,
                ),
            },
        )
    }


def test_clone_calling_algorithm_doublet():
    ncells_per_clone = 100
    intbc_table = pd.DataFrame(
        data=[[f"cellBC_{i}", "AAA", 40] for i in range(ncells_per_clone)]
        + [[f"cellBC_{i}", "BBB", 40] for i in range(ncells_per_clone)]
        + [[f"cellBC_{i}", "CCC", 40] for i in range(ncells_per_clone)]
        + [
            [f"cellBC_{i}", "DDD", 40]
            for i in range(ncells_per_clone, 2 * ncells_per_clone)
        ]
        + [
            [f"cellBC_{i}", "EEE", 40]
            for i in range(ncells_per_clone, 2 * ncells_per_clone)
        ]
        + [
            [f"cellBC_{i}", "FFF", 40]
            for i in range(ncells_per_clone, 2 * ncells_per_clone)
        ]
        + [
            ["cellBC_doublet", "AAA", 40],
            ["cellBC_doublet", "BBB", 40],
            ["cellBC_doublet", "CCC", 40],
            ["cellBC_doublet", "DDD", 40],
            ["cellBC_doublet", "EEE", 40],
            ["cellBC_doublet", "FFF", 40],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )

    clone_call = clone_calling_algorithm(
        intbc_table_per_sample={"sample1": intbc_table},
        edit_distance_cutoff=0,  # Turn off sequencing error correction
        verbose=False,
    ).clone_call

    _check_are_clones(
        clone_call=clone_call,
        expected_clones=[
            [f"sample1_cellBC_{i}" for i in range(ncells_per_clone)],
            [
                f"sample1_cellBC_{i}"
                for i in range(ncells_per_clone, 2 * ncells_per_clone)
            ],
        ],
    )
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_doublet"] == set(
        ["clone_0", "clone_1"]
    )


def test_clone_calling_algorithm_single_intBC_clones():
    """
    NovaClone can recover single intBC clones too.
    """
    ncells_per_clone = 100
    intbc_table = pd.DataFrame(
        data=[[f"cellBC_{i}", "AAA", 40] for i in range(ncells_per_clone)]
        + [[f"cellBC_{i}", "BBB", 40] for i in range(ncells_per_clone)]
        + [[f"cellBC_{i}", "CCC", 40] for i in range(ncells_per_clone)]
        + [
            [f"cellBC_{i}", "DDD", 40]
            for i in range(ncells_per_clone, 2 * ncells_per_clone)
        ]
        + [
            [f"cellBC_{i}", "EEE", 40]
            for i in range(ncells_per_clone, 2 * ncells_per_clone)
        ]
        + [
            [f"cellBC_{i}", "FFF", 40]
            for i in range(ncells_per_clone, 2 * ncells_per_clone)
        ] + [
            [f"cellBC_{i}", "GGG", 40]
            for i in range(2 * ncells_per_clone, 3 * ncells_per_clone)
        ] + [
            [f"cellBC_{i}", "HHH", 40]
            for i in range(3 * ncells_per_clone, 4 * ncells_per_clone)
        ]
        + [
            ["cellBC_doublet", "AAA", 40],
            ["cellBC_doublet", "BBB", 40],
            ["cellBC_doublet", "CCC", 40],
            ["cellBC_doublet", "DDD", 40],
            ["cellBC_doublet", "EEE", 40],
            ["cellBC_doublet", "FFF", 40],
        ] + [
            ["cellBC_doublet2", "AAA", 40],
            ["cellBC_doublet2", "BBB", 40],
            ["cellBC_doublet2", "CCC", 40],
            ["cellBC_doublet2", "GGG", 40],
        ] + [
            ["cellBC_doublet3", "GGG", 40],
            ["cellBC_doublet3", "HHH", 40],
        ] + [
            ["cellBC_doublet4", "AAA", 40],
            ["cellBC_doublet4", "BBB", 40],
            ["cellBC_doublet4", "GGG", 40],
            ["cellBC_doublet4", "HHH", 40],
        ] + [
            ["empty_droplet", "AAA", 1],
            ["empty_droplet", "BBB", 1],
            ["empty_droplet", "GGG", 1],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )

    clone_call = clone_calling_algorithm(
        intbc_table_per_sample={"sample1": intbc_table},
        edit_distance_cutoff=0,  # Turn off sequencing error correction
        verbose=False,
    ).clone_call

    _check_are_clones(
        clone_call=clone_call,
        expected_clones=[
            [f"sample1_cellBC_{i}" for i in range(ncells_per_clone)],
            [
                f"sample1_cellBC_{i}"
                for i in range(ncells_per_clone, 2 * ncells_per_clone)
            ],
            [
                f"sample1_cellBC_{i}"
                for i in range(2 * ncells_per_clone, 3 * ncells_per_clone)
            ],
            [
                f"sample1_cellBC_{i}"
                for i in range(3 * ncells_per_clone, 4 * ncells_per_clone)
            ],
        ],
    )
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_doublet"] == set(
        ["clone_0", "clone_1"]
    )
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_doublet2"] == set(
        ["clone_0", "clone_2"]
    )
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_doublet3"] == set(
        ["clone_2", "clone_3"]
    )
    assert clone_call.cell_to_clones_mapping["sample1_cellBC_doublet4"] == set(
        ["clone_0", "clone_2", "clone_3"]
    )
    assert clone_call.cell_to_clones_mapping["sample1_empty_droplet"] == set(
        []
    )


def test_clone_calling_algorithm_single_intBC_clones_trivial():
    """
    NovaClone can recover single intBC clones too.
    Just one clone with one intBC.
    """
    ncells_per_clone = 100
    intbc_table = pd.DataFrame(
        data=[[f"cellBC_{i}", "AAA", 40] for i in range(ncells_per_clone)],
        columns=["cellBC", "intBC", "UMI_count"],
    )

    clone_call = clone_calling_algorithm(
        intbc_table_per_sample={"sample1": intbc_table},
        edit_distance_cutoff=0,  # Turn off sequencing error correction
        verbose=False,
    ).clone_call

    _check_are_clones(
        clone_call=clone_call,
        expected_clones=[
            [f"sample1_cellBC_{i}" for i in range(ncells_per_clone)],
        ],
    )
