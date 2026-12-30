"""
Module for computing the overlap (intersection) between intBC sets (of cellBCs)
and coresets.

The main function exposed by this module is `compute_cellbc_vs_coreset_overlap_matrix`.
"""

import time
from typing import *

from multiset import Multiset

from ._types import *
from ._utils import _cell_coreset_overlaps

from ._logging import logger


class ComputeCellBCvsCoresetOverlapMatrixReturnType(NamedTuple):
    """
    Object returned by the `compute_cellbc_vs_coreset_overlap_matrix` function.

    Attributes:
        cellbc_vs_coreset_overlaps: For each cellBC, the size of the
            intersection between its intBC set and each coreset, keyed by
            coreset index. This is a sparse representation of the
            #cellBC x #coresets overlap matrix: zero overlaps are omitted.
        total_time: Total time taken.
    """

    cellbc_vs_coreset_overlaps: Dict[CellBCType, Dict[int, int]]
    total_time: float


def compute_cellbc_vs_coreset_overlap_matrix(
    cellbc_intbc_sets: Dict[IntBCType, Set[IntBCType]],
    coresets: List[Coreset[IntBCType]],
) -> ComputeCellBCvsCoresetOverlapMatrixReturnType:
    """
    Sparse cell vs coreset overlap matrix.

    Entry [cell][j] contains the overlap of the cell's intBC set with coreset j,
    if non-zero.
    """
    st = time.time()
    logger.info("Going to compute_cellbc_vs_coreset_overlap_matrix ...")
    cellbc_vs_coreset_overlaps = _cell_coreset_overlaps(cellbc_intbc_sets, coresets)  # The cellBC mapping rule
    total_time = time.time() - st
    res = ComputeCellBCvsCoresetOverlapMatrixReturnType(
        cellbc_vs_coreset_overlaps=cellbc_vs_coreset_overlaps,
        total_time=total_time,
    )
    logger.info(
        f"Done with compute_cellbc_vs_coreset_overlap_matrix! Total time: {total_time}"
    )
    return res


def test_compute_cell_vs_coreset_overlap_matrix():
    cellbc_intbc_sets = {
        "cell_1": {"1", "2", "3"},
        "cell_2": {"4", "5", "6"},
        "cell_3": {"1", "2", "3", "4", "5", "6"},
        "cell_4": {"1", "2", "4"},
        "cell_5": {"7"},
    }
    coresets = [
        {"1", "2", "3"},
        {"4", "5", "6"},
    ]
    overlaps = compute_cellbc_vs_coreset_overlap_matrix(
        cellbc_intbc_sets=cellbc_intbc_sets,
        coresets=coresets,
    ).cellbc_vs_coreset_overlaps
    assert overlaps == {
        "cell_1": {0: 3},
        "cell_2": {1: 3},
        "cell_3": {0: 3, 1: 3},
        "cell_4": {0: 2, 1: 1},
        "cell_5": {},
    }


def test_compute_cell_vs_coreset_overlap_matrix_with_multisets():
    cellbc_intbc_sets = {
        "cell_1": {"1", "2"},
        "cell_2": {"1", "3"},
        "cell_3": {"1", "2", "3"},
        "cell_4": {"1", "2", "4"},
        "cell_5": {"4"},
    }
    coresets = [
        {"1", "2"},
        {"1", "3"},
        Multiset(["4"]) + Multiset(["4"]),
    ]
    overlaps = compute_cellbc_vs_coreset_overlap_matrix(
        cellbc_intbc_sets=cellbc_intbc_sets,
        coresets=coresets,
    ).cellbc_vs_coreset_overlaps
    assert overlaps == {
        "cell_1": {0: 2, 1: 1},
        "cell_2": {0: 1, 1: 2},
        "cell_3": {0: 2, 1: 2},
        "cell_4": {0: 2, 1: 1, 2: 2},
        "cell_5": {2: 2},
    }
