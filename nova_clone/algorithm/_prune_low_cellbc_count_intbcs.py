"""
This module implements filtering of intBCs based on cellBC counts.

The main function exposed by this module is `prune_low_cellbc_count_intbcs`.
"""
import os
import time

from ._types import *

from ._logging import logger
from . import _pre_qc


class PruneLowCellBCCountIntBCsReturnType(NamedTuple):
    """
    Object returned by the prune_low_cellbc_count_intbcs function.

    Attributes:
        intbc_table_per_sample: The filtered `intbc_table_per_sample`,
            containing only the intBCs meeting the `min_intbc_cellbc_count`.
        fraction_discarded_intbcs: What fraction of intBCs (i.e. rows in the
            intBC tables) were discarded by the `min_intbc_cellbc_count`
            threshold.
        total_time: Total time taken.
    """

    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType]
    fraction_discarded_intbcs: float
    total_time: float


def prune_low_cellbc_count_intbcs(
    intbc_table_per_sample: Dict[SampleNameType, IntBCTableType],
    min_intbc_cellbc_count: int,
    validate: bool = True,
    algorithm_qc_plots_dir: Optional[str] = None,
) -> PruneLowCellBCCountIntBCsReturnType:
    """
    Prunes away all intBCs appearing in to few cellBCs.

    This is effective at getting rid of many (but not all) sequencing errors.

    Set ``validate=False`` when the caller has already validated the tables.
    """
    st = time.time()
    logger.info(f"Going to prune_low_cellbc_count_intbcs ...")
    if validate:
        validate_intbc_table_per_sample(intbc_table_per_sample)

    if algorithm_qc_plots_dir is not None:
        commentary = "\n[A left mode is characteristic of sequencing errors]"
        commentary += "\n[Sequencing errors will be identified and pruned in a later step]"
        _pre_qc.pre_qc_intbc_frequencies(
            intbc_table_per_sample=intbc_table_per_sample,
            min_intbc_umi_count=-1,  # (Filtering has already happened upstream)
            show_plot=True,
            fig_path=os.path.join(algorithm_qc_plots_dir, "pre_qc_intbc_frequencies"),
            commentary=commentary,
        )

    all_intbc_tables_concatenated = pd.concat(intbc_table_per_sample.values())
    cellbc_counts = all_intbc_tables_concatenated.groupby("intBC").size()
    allowed_intbcs = set(cellbc_counts[cellbc_counts >= min_intbc_cellbc_count].index)

    new_intbc_table_per_sample = {}
    for sample_name, intbc_table in intbc_table_per_sample.items():
        new_intbc_table = intbc_table[
            intbc_table.intBC.isin(allowed_intbcs)
        ].reset_index(drop=True)
        new_intbc_table_per_sample[sample_name] = new_intbc_table

    denominator = sum(
        intbc_table.shape[0] for intbc_table in intbc_table_per_sample.values()
    )
    numerator = denominator - sum(
        intbc_table.shape[0] for intbc_table in new_intbc_table_per_sample.values()
    )
    fraction_discarded_intbcs = numerator / (denominator + 1e-9)
    total_time = time.time() - st
    res = PruneLowCellBCCountIntBCsReturnType(
        intbc_table_per_sample=new_intbc_table_per_sample,
        fraction_discarded_intbcs=fraction_discarded_intbcs,
        total_time=total_time,
    )
    logger.info(
        f"Pruned {100.0 * fraction_discarded_intbcs:.1f}% = {numerator} / {denominator} rows from the intBC tables. [Lower is better.]"
    )
    logger.info(f"Done with prune_low_cellbc_count_intbcs! Total time: {total_time}.")
    return res


def test_prune_low_cellbc_count_intbcs():
    intbc_table_1 = pd.DataFrame(
        data=[
            ["cellBC_1", "AAA", 30],
            ["cellBC_1", "BBB", 40],
            ["cellBC_2", "AAA", 40],
            ["cellBC_2", "BBB", 40],
            ["cellBC_2", "CCC", 40],
            ["cellBC_3", "DDD", 40],
            ["cellBC_3", "EEE", 40],
            ["cellBC_3", "FFF", 40],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )
    intbc_table_2 = pd.DataFrame(
        data=[
            ["cellBC_1", "DDD", 20],
            ["cellBC_1", "EEE", 10],
            ["cellBC_2", "FFF", 40],
            ["cellBC_2", "GGG", 40],
        ],
        columns=["cellBC", "intBC", "UMI_count"],
    )
    res = prune_low_cellbc_count_intbcs(
        intbc_table_per_sample={
            "sample1": intbc_table_1,
            "sample2": intbc_table_2,
        },
        min_intbc_cellbc_count=2,
    )
    filtered_intbc_table_per_sample = res.intbc_table_per_sample
    expected_intbc_table_per_sample = {
        "sample1": pd.DataFrame(
            data=[
                ["cellBC_1", "AAA", 30],
                ["cellBC_1", "BBB", 40],
                ["cellBC_2", "AAA", 40],
                ["cellBC_2", "BBB", 40],
                ["cellBC_3", "DDD", 40],
                ["cellBC_3", "EEE", 40],
                ["cellBC_3", "FFF", 40],
            ],
            columns=["cellBC", "intBC", "UMI_count"],
        ),
        "sample2": pd.DataFrame(
            data=[
                ["cellBC_1", "DDD", 20],
                ["cellBC_1", "EEE", 10],
                ["cellBC_2", "FFF", 40],
            ],
            columns=["cellBC", "intBC", "UMI_count"],
        ),
    }
    assert (
        filtered_intbc_table_per_sample.keys() == expected_intbc_table_per_sample.keys()
    )
    for sample in filtered_intbc_table_per_sample.keys():
        pd.testing.assert_frame_equal(
            filtered_intbc_table_per_sample[sample],
            expected_intbc_table_per_sample[sample],
        )
