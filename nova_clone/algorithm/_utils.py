from typing import Set

from ._types import *


def _cell_coreset_overlaps(
    cellbc_intbc_sets: Dict[CellBCType, Set[IntBCType]],
    coresets: List[Coreset[IntBCType]],
) -> Dict[CellBCType, Dict[int, int]]:
    """
    Overlap between each cell's intBC set and each coreset, keyed by coreset index.

    For ordinary set coresets the overlap is |intersection|. For Multiset
    coresets, coreset multiplicity is counted (used for single-intBC clone
    support). Coresets with zero overlap are omitted.

    Uses an inverted index from intBCs to coresets, so each cell only visits
    the coresets that share an intBC with it.
    """
    coresets_containing_intbc = defaultdict(list)
    for coreset_idx, coreset in enumerate(coresets):
        if isinstance(coreset, (set, frozenset)):
            intbc_multiplicities = ((intbc, 1) for intbc in coreset)
        else:
            intbc_multiplicities = coreset.items()
        for intbc, multiplicity in intbc_multiplicities:
            coresets_containing_intbc[intbc].append((coreset_idx, multiplicity))

    res = {}
    for cell, cell_intbc_set in cellbc_intbc_sets.items():
        overlaps = defaultdict(int)
        for intbc in cell_intbc_set:
            for coreset_idx, multiplicity in coresets_containing_intbc.get(intbc, ()):
                overlaps[coreset_idx] += multiplicity
        res[cell] = dict(overlaps)
    return res


def _cell_intbc_sets_with_counts__for_intbc_table(
    intbc_table: IntBCTableType,
) -> Dict[CellBCType, Dict[IntBCType, UMICountType]]:
    """
    Get the intBC sets corresponding to each cell, w/#UMIs.
    """
    cell_intbc_sets_with_counts = {}
    for cellbc, cell_df in intbc_table.groupby(
        "cellBC"
    ):  # Not using tqdm bc its fast (<10 sec)
        # Lets see what intBCs this cell has
        intbc_and_umi_count = list(zip(list(cell_df.intBC), list(cell_df.UMI_count)))
        cell_intbc_sets_with_counts[cellbc] = dict(intbc_and_umi_count)
    return cell_intbc_sets_with_counts


def _cell_intbc_set_from_intbc_table(
    intbc_table: IntBCTableType,
) -> Dict[str, Set[str]]:
    """
    Get the intBC sets corresponding to each cell.
    """
    cell_intbc_sets: Dict[str, Set[str]] = {}
    # Iterate raw column values to avoid pandas groupby/row overhead.
    cellbcs = intbc_table["cellBC"].to_numpy()
    intbcs = intbc_table["intBC"].to_numpy()
    for cellbc, intbc in zip(cellbcs, intbcs):
        cell_intbc_sets.setdefault(cellbc, set()).add(intbc)
    return cell_intbc_sets


def _cell_intbc_sets_from_intbc_tables(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
) -> Dict[str, Set[str]]:
    """
    Get the intBC sets corresponding to each cell.

    Assumes tables were already validated by the caller (hot path).
    """
    res: Dict[str, Set[str]] = {}
    for sample_name, intbc_table in intbc_table_per_sample.items():
        prefix = f"{sample_name}_"
        cellbcs = intbc_table["cellBC"].to_numpy()
        intbcs = intbc_table["intBC"].to_numpy()
        for cellbc, intbc in zip(cellbcs, intbcs):
            res.setdefault(prefix + cellbc, set()).add(intbc)
    return res


def test__cell_intbc_sets_from_intbc_tables():
    intbc_table_1 = pd.DataFrame(
        data=[
            ["cellBC_1", "AAA", 40],
            ["cellBC_1", "BBB", 10],
            ["cellBC_2", "AAA", 40],
            ["cellBC_2", "CCC", 40],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )
    intbc_table_2 = pd.DataFrame(
        data=[
            ["cellBC_1", "DDD", 20],
            ["cellBC_1", "EEE", 5],
            ["cellBC_3", "FFF", 40],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )
    res = _cell_intbc_sets_from_intbc_tables(
        intbc_table_per_sample={
            "sample1": intbc_table_1,
            "sample2": intbc_table_2,
        },
    )
    assert res == {
        "sample1_cellBC_1": {"AAA", "BBB"},
        "sample1_cellBC_2": {"AAA", "CCC"},
        "sample2_cellBC_1": {"DDD", "EEE"},
        "sample2_cellBC_3": {"FFF"},
    }


def test__cell_coreset_overlaps_matches_brute_force():
    import random

    from multiset import Multiset

    rng = random.Random(0)
    intbcs = [f"intBC_{i}" for i in range(30)]
    coresets = []
    for _ in range(40):
        coreset = set(rng.sample(intbcs, rng.randint(1, 5)))
        if len(coreset) <= 2:
            coreset = Multiset(coreset) + Multiset(coreset)
        coresets.append(coreset)
    cellbc_intbc_sets = {
        f"cell_{i}": set(rng.sample(intbcs, rng.randint(0, 6))) for i in range(200)
    }

    res = _cell_coreset_overlaps(cellbc_intbc_sets, coresets)

    for cell, cell_intbc_set in cellbc_intbc_sets.items():
        expected = {}
        for coreset_idx, coreset in enumerate(coresets):
            overlap = sum(1 for intbc in coreset if intbc in cell_intbc_set)
            if overlap > 0:
                expected[coreset_idx] = overlap
        assert res[cell] == expected
