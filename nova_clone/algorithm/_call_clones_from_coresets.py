"""
Module for calling clones once coresets have been identified.

The main function exposed by this module is `call_clones_from_coresets`.
"""

import time

import editdistance
import pandas as pd

from ._compute_cellbc_vs_coreset_overlap_matrix import (
    compute_cellbc_vs_coreset_overlap_matrix,
)
from ._logging import tqdm
from ._prune_low_umi_count_intbcs import prune_low_umi_count_intbcs
from ._types import *
from ._utils import _cell_intbc_sets_from_intbc_tables


class CallClonesFromCoresetsReturnType(NamedTuple):
    """
    Object returned by the `call_clones_from_coresets` function.

    Attributes:
        clone_call: The clone call.
        total_time: Total time taken.
    """

    clone_call: CloneCallType
    total_time: float


def call_clones_from_coresets(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
    min_intbc_umi_count: int,
    coresets: List[Coreset[str]],
    min_intbc_counts_for_adding_intbc_to_clone_intbc_set: int,
    min_intbc_fraction_for_adding_to_clone_intbc_set: float,
    edit_distance_cutoff: int,
    custom_intbc_filtering_function: str,
    min_overlap_for_assigning_cellbc: int = 1,  # (2 in the first call, 1 in the recursive call)
    min_intbc_frequency_for_rescuing_stragglers: float = 0.5,
    flag_cells_with_foreign_intbcs: bool = False,
    validate: bool = True,
) -> CallClonesFromCoresetsReturnType:
    """
    Call clones given the clonal signatures of each clone.

    First maps all cellBCs to clones using the cellBC mapping rule, identifying multiplets in
    the process.
    Then finds the full intBC set of each clone de-novo, by traversing the intBCs
    from each clone from highest to lowest frequency, identifying sequencing errors in the process.
    Finally we recover stragglers and perform refined multiplet detection.
    """
    st = time.time()

    if validate:
        validate_intbc_table_per_sample(intbc_table_per_sample=intbc_table_per_sample)

    # Remember pre-prune cellBCs so cells that lose all intBCs to UMI filtering
    # still appear in the output mappings. Only the keys are needed here - avoid
    # building full cell <-> intBC sets twice.
    all_cellbc = {
        f"{sample_name}_{cellbc}"
        for sample_name, intbc_table in intbc_table_per_sample.items()
        for cellbc in intbc_table["cellBC"].unique()
    }
    intbc_table_per_sample = prune_low_umi_count_intbcs(
        intbc_table_per_sample=intbc_table_per_sample,
        min_intbc_umi_count=min_intbc_umi_count,
        validate=False,
    ).intbc_table_per_sample
    cell_intbc_sets = _cell_intbc_sets_from_intbc_tables(
        intbc_table_per_sample=intbc_table_per_sample,
    )

    if min_overlap_for_assigning_cellbc < 1:
        raise ValueError(
            f"min_overlap_for_assigning_cellbc should be at least 1, but is {min_overlap_for_assigning_cellbc}."
        )
    cellbc_vs_coreset_overlaps = compute_cellbc_vs_coreset_overlap_matrix(  # The cellBC mapping rule. NB: We MUST prune low-count UMIs before doing this! Else the background RNA will mess it up. In constrast, it's OK to not have discarded sequencing errors (bc they are not in the coresets anyway) nor homoplastic intBCs (because they are also not in the coresets anyway). Sequencing errors and homoplastic intBCs will be recovered de-novo.
        cellbc_intbc_sets=cell_intbc_sets,
        coresets=coresets,
    ).cellbc_vs_coreset_overlaps

    cells = sorted(list(cell_intbc_sets.keys()))
    num_clones = len(coresets)

    # First compute clone_intbc_counts by using the confidently mapped cells.
    # (i.e. the intBC frequency spectrum of each clone)
    clone_intbc_counts = {
        clone_idx: defaultdict(int) for clone_idx in range(num_clones)
    }
    clone_mapping = {cell: {} for cell in cell_intbc_sets}
    clone_to_cells_mapping = {clone_idx: set() for clone_idx in range(num_clones)}
    clone_sizes = defaultdict(int)
    for cell in tqdm(cells):
        clones_assigned = sorted(
            clone_idx
            for clone_idx, overlap in cellbc_vs_coreset_overlaps[cell].items()
            if overlap >= min_overlap_for_assigning_cellbc
        )
        clone_mapping[cell] = set(clones_assigned)
        if len(clones_assigned) == 1:
            # Is confidently assigned, so use to compute clone intBC sets
            clone_idx = clones_assigned[0]
            clone_to_cells_mapping[clone_idx].add(cell)
            clone_sizes[clone_idx] += 1
            for intbc in cell_intbc_sets[cell]:
                clone_intbc_counts[clone_idx][intbc] += 1

    # Now it's time to figure out the intBC sets of each clone from their intBC
    # counts
    clone_intbc_sets = {}
    for clone_idx in tqdm(range(num_clones)):
        clone_size = clone_sizes[clone_idx]
        kept_intbcs = []
        # Ties are broken by intBC so the result does not depend on set iteration order.
        intbc_counts = sorted(
            clone_intbc_counts[clone_idx].items(), key=lambda x: (-x[1], x[0])
        )
        for intbc, counts in intbc_counts:
            if custom_intbc_filtering_function(intbc):
                # Is weird, so we discard it immediately
                continue
            else:
                # First see if it looks anything like another *kept* intBC
                ds = {
                    kept_intbc: editdistance.eval(intbc, kept_intbc)
                    for kept_intbc in kept_intbcs
                }
                close_kept_intbcs = [  # See if it's a sequencing error
                    kept_intbc
                    for (kept_intbc, d) in ds.items()
                    if d <= edit_distance_cutoff
                ]
                if len(close_kept_intbcs) == 0:  # Not a sequencing error
                    # If it meets the fraction & count cutoff, we keep it
                    intbc_fraction = counts / clone_size
                    if (
                        (
                            (
                                intbc_fraction
                                >= min_intbc_fraction_for_adding_to_clone_intbc_set
                            )
                        )
                        and counts
                        >= min_intbc_counts_for_adding_intbc_to_clone_intbc_set
                    ):
                        kept_intbcs.append(intbc)
        clone_intbc_sets[clone_idx] = set(kept_intbcs)

    clones_with_intbc = defaultdict(set)
    for clone_idx, clone_intbc_set in clone_intbc_sets.items():
        for intbc in clone_intbc_set:
            clones_with_intbc[intbc].add(clone_idx)

    # Time to recover stragglers.
    clones_with_rescuing_intbc = defaultdict(set)  # map from intBC -> clone containing it, for non-homoplastic intBCs
    for clone_idx, clone_intbc_set in clone_intbc_sets.items():
        for intbc in clone_intbc_set:
            if (
                len(clones_with_intbc[intbc]) == 1  # i.e. intBC is not homoplastic
                and clone_intbc_counts[clone_idx][intbc]
                >= min_intbc_frequency_for_rescuing_stragglers * clone_sizes[clone_idx]  # i.e. intBC appears in at least 50% of cells
            ):
                clones_with_rescuing_intbc[intbc].add(clone_idx)
    stragglers = [cell for cell in cells if len(clone_mapping[cell]) == 0]
    for cell in stragglers:
        clones_hit = set().union(  # Note that we only test against non-homoplastic intBCs
            *(clones_with_rescuing_intbc.get(intbc, set()) for intbc in cell_intbc_sets[cell])
        )
        if len(clones_hit) == 1:  # yay, straggler recovered.
            clone_idx = next(iter(clones_hit))
            clone_mapping[cell] = {clone_idx}
            clone_to_cells_mapping[clone_idx].add(cell)

    # Refined multiplet detection: a cell carrying intBCs foreign to its clone is a multiplet.
    if flag_cells_with_foreign_intbcs:
        for clone_idx in range(num_clones):
            clone_intbc_set = clone_intbc_sets[clone_idx]
            for cell in sorted(clone_to_cells_mapping[clone_idx]):
                foreign_intbcs = {
                    intbc
                    for intbc in cell_intbc_sets[cell] - clone_intbc_set
                    if not custom_intbc_filtering_function(intbc)
                    and all(
                        editdistance.eval(intbc, clone_intbc) > edit_distance_cutoff
                        for clone_intbc in clone_intbc_set
                    )
                }
                if len(foreign_intbcs) == 0:  # No foreign intBCs
                    continue
                other_clones = set().union(
                    *(clones_with_intbc.get(intbc, set()) for intbc in foreign_intbcs)
                )
                clone_to_cells_mapping[clone_idx].discard(cell)
                clone_mapping[cell] = ({clone_idx} | other_clones) if other_clones else set()  # NB: A multiplet against undetected clones is left unmapped, otherwise we would need to do something awkward like create a fake "clone_undetected" label which is hacky. I also don't want to bloat the clone call object with metadata, so this is a sensible choice.

    # At this point, we have our clone intBC sets! It's time to compute the
    # cell intBC sets (simply by intersection)
    observed_cell_intbc_sets = cell_intbc_sets
    cell_intbc_sets = {}
    for cell, clones in tqdm(clone_mapping.items()):
        observed = observed_cell_intbc_sets[cell]
        if len(clones) != 1:
            # We did not confidently map the cell, so we just drop all intBCs
            cell_intbc_set = set()
        else:
            clone_idx = list(clones)[0]
            clone_intbc_set = clone_intbc_sets[clone_idx]
            cell_intbc_set = observed.intersection(clone_intbc_set)
        cell_intbc_sets[cell] = cell_intbc_set

    cell_to_clones_mapping = {
        x: set(["clone_" + str(y) for y in ys]) for (x, ys) in clone_mapping.items()
    }
    for cellbc in all_cellbc:
        if cellbc not in cell_to_clones_mapping:
            cell_to_clones_mapping[cellbc] = (
                set()
            )  # These lost all their intBCs due to low UMI counts
        if cellbc not in cell_intbc_sets:
            cell_intbc_sets[cellbc] = (
                set()
            )  # These lost all their intBCs due to low UMI counts
    clone_intbc_sets = {("clone_" + str(x)): y for (x, y) in clone_intbc_sets.items()}
    clone_to_cells_mapping = {
        ("clone_" + str(x)): y for (x, y) in clone_to_cells_mapping.items()
    }

    clone_call = CloneCallType(
        clone_to_cells_mapping=clone_to_cells_mapping,
        cell_to_clones_mapping=cell_to_clones_mapping,
        clone_intbc_sets=clone_intbc_sets,
        cell_intbc_sets=cell_intbc_sets,
    )

    total_time = time.time() - st
    res = CallClonesFromCoresetsReturnType(
        clone_call=clone_call,
        total_time=total_time,
    )
    return res


def test_call_clones_from_coresets():
    intbc_table = pd.DataFrame(
        [
            ["c1", "A", 5],
            ["c1", "B", 5],
            ["c2", "C", 5],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )
    out = call_clones_from_coresets(
        intbc_table_per_sample={"s0": intbc_table},
        min_intbc_umi_count=1,
        coresets=[{"A", "B"}, {"C"}],
        min_intbc_counts_for_adding_intbc_to_clone_intbc_set=1,
        min_intbc_fraction_for_adding_to_clone_intbc_set=0.0,
        edit_distance_cutoff=0,
        custom_intbc_filtering_function=lambda intbc: False,
    )
    assert out.total_time >= 0.0
    cc = out.clone_call
    c1, c2 = "s0_c1", "s0_c2"
    assert cc.clone_to_cells_mapping["clone_0"] == {c1}
    assert cc.clone_to_cells_mapping["clone_1"] == {c2}
    assert cc.clone_intbc_sets["clone_0"] == {"A", "B"}
    assert cc.clone_intbc_sets["clone_1"] == {"C"}
    assert cc.cell_intbc_sets[c1] == {"A", "B"}
    assert cc.cell_intbc_sets[c2] == {"C"}


def test_call_clones_from_coresets_flags_cells_with_foreign_intbcs():
    """
    Clone 0 has intBCs AAAA and CCCC, clone 1 has GGGG and TTTT. Cell x carries
    one intBC of clone 1 (a multiplet with clone 1), cell y carries an intBC of
    no clone (a multiplet with an uncalled clone), cell z carries a sequencing
    error of CCCC, and cell w carries an intBC discarded by the custom filter.
    """
    rows = [[f"a{i}", intbc, 5] for i in range(10) for intbc in ["AAAA", "CCCC"]]
    rows += [[f"g{i}", intbc, 5] for i in range(10) for intbc in ["GGGG", "TTTT"]]
    rows += [["x", "AAAA", 5], ["x", "CCCC", 5], ["x", "GGGG", 5]]
    rows += [["y", "AAAA", 5], ["y", "CCCC", 5], ["y", "ACGT", 5]]
    rows += [["z", "AAAA", 5], ["z", "CCCC", 5], ["z", "CCCA", 5]]
    rows += [["w", "AAAA", 5], ["w", "CCCC", 5], ["w", "NNNN", 5]]
    intbc_table = pd.DataFrame(rows, columns=["cellBC", "intBC", "UMI_count"])

    for flag in [False, True]:
        cc = call_clones_from_coresets(
            intbc_table_per_sample={"s0": intbc_table},
            min_intbc_umi_count=1,
            coresets=[{"AAAA", "CCCC"}, {"GGGG", "TTTT"}],
            min_intbc_counts_for_adding_intbc_to_clone_intbc_set=5,
            min_intbc_fraction_for_adding_to_clone_intbc_set=0.0,
            edit_distance_cutoff=1,
            custom_intbc_filtering_function=lambda intbc: "N" in intbc,
            min_overlap_for_assigning_cellbc=2,
            flag_cells_with_foreign_intbcs=flag,
        ).clone_call
        assert cc.clone_intbc_sets == {"clone_0": {"AAAA", "CCCC"}, "clone_1": {"GGGG", "TTTT"}}
        assert cc.cell_to_clones_mapping["s0_z"] == {"clone_0"}
        assert cc.cell_to_clones_mapping["s0_w"] == {"clone_0"}
        if flag:
            assert cc.cell_to_clones_mapping["s0_x"] == {"clone_0", "clone_1"}
            assert cc.cell_to_clones_mapping["s0_y"] == set()
            assert cc.clone_to_cells_mapping["clone_0"] == {f"s0_a{i}" for i in range(10)} | {"s0_z", "s0_w"}
            assert cc.cell_intbc_sets["s0_x"] == set()
        else:
            assert cc.cell_to_clones_mapping["s0_x"] == {"clone_0"}
            assert cc.cell_to_clones_mapping["s0_y"] == {"clone_0"}


def test_call_clones_from_coresets_rescues_stragglers():
    """
    Clone 0 has intBCs AAAA, CCCC, GGGG (GGGG in 40% of its cells) and clone 1
    has TTTT, ACGT. With a min overlap of 2, cells observing a single intBC are
    not assigned. Cell s1 (AAAA) is rescued into clone 0, s3 (AAAA and TTTT, two
    clones) is not, and s4 (AAAA plus a foreign intBC) is rescued only without
    foreign intBC flagging. s2 (GGGG) is rescued only without the frequency
    cutoff. A cutoff above 1 disables the rescue.
    """
    rows = [[f"a{i}", intbc, 5] for i in range(10) for intbc in ["AAAA", "CCCC"]]
    rows += [[f"a{i}", "GGGG", 5] for i in range(4)]
    rows += [[f"t{i}", intbc, 5] for i in range(10) for intbc in ["TTTT", "ACGT"]]
    rows += [["s1", "AAAA", 5], ["s2", "GGGG", 5], ["s3", "AAAA", 5], ["s3", "TTTT", 5]]
    rows += [["s4", "AAAA", 5], ["s4", "TGCA", 5]]
    intbc_table = pd.DataFrame(rows, columns=["cellBC", "intBC", "UMI_count"])

    for flag, frequency in [(False, float("inf")), (False, 1.01), (False, 0.5), (True, 0.5), (True, 0.0)]:
        rescue = frequency <= 1
        cc = call_clones_from_coresets(
            intbc_table_per_sample={"s0": intbc_table},
            min_intbc_umi_count=1,
            coresets=[{"AAAA", "CCCC", "GGGG"}, {"TTTT", "ACGT"}],
            min_intbc_counts_for_adding_intbc_to_clone_intbc_set=2,
            min_intbc_fraction_for_adding_to_clone_intbc_set=0.0,
            edit_distance_cutoff=1,
            custom_intbc_filtering_function=lambda intbc: False,
            min_overlap_for_assigning_cellbc=2,
            min_intbc_frequency_for_rescuing_stragglers=frequency,
            flag_cells_with_foreign_intbcs=flag,
        ).clone_call
        assert cc.clone_intbc_sets == {"clone_0": {"AAAA", "CCCC", "GGGG"}, "clone_1": {"TTTT", "ACGT"}}
        assert cc.cell_to_clones_mapping["s0_s1"] == ({"clone_0"} if rescue else set())
        assert cc.cell_to_clones_mapping["s0_s2"] == ({"clone_0"} if rescue and frequency == 0.0 else set())
        assert cc.cell_to_clones_mapping["s0_s3"] == set()
        assert cc.cell_to_clones_mapping["s0_s4"] == ({"clone_0"} if rescue and not flag else set())
        if rescue:
            assert "s0_s1" in cc.clone_to_cells_mapping["clone_0"]
            assert cc.cell_intbc_sets["s0_s1"] == {"AAAA"}


def test_call_clones_from_coresets_breaks_edit_distance_ties_by_intbc():
    """
    AAB and AAA are 1 edit apart and present in the same number of cells, so
    only one of them can be kept. The alphabetically first one is kept,
    regardless of the order in which they appear.
    """
    for intbc_order in [["AAB", "AAA"], ["AAA", "AAB"]]:
        intbc_table = pd.DataFrame(
            [[f"c{i}", intbc, 5] for i in range(3) for intbc in intbc_order + ["CCC"]],
            columns=["cellBC", "intBC", "UMI_count"],
        )
        out = call_clones_from_coresets(
            intbc_table_per_sample={"s0": intbc_table},
            min_intbc_umi_count=1,
            coresets=[{"CCC"}],
            min_intbc_counts_for_adding_intbc_to_clone_intbc_set=1,
            min_intbc_fraction_for_adding_to_clone_intbc_set=0.0,
            edit_distance_cutoff=1,
            custom_intbc_filtering_function=lambda intbc: False,
        )
        assert out.clone_call.clone_intbc_sets["clone_0"] == {"AAA", "CCC"}
