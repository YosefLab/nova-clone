# NovaClone

NovaClone is a network-based *clone calling* algorithm for datasets generated through static or evolving transgene-integration events such as lineage tracing experiments.

## Overview

NovaClone assigns cells to clones in a principled, noise-aware way and provides QC metrics for evaluating dataset quality and clone calling results.
NovaClone works with barcode tables and supports multi-sample datasets.

## Features

- Network-based clone calling algorithm robust to sequencing errors, missing data, multiplets, background noise and homoplasy.
- Applicable to static and evolving transgene-integration barcoding.
- Built-in QC metrics (pre- and post-clone-calling)
- Fast Python implementation.
- Simple API.
- Default parameters should work well for most datasets.

## Installation

```
git clone git@github.com:YosefLab/nova-clone.git
cd nova-clone

# Option 1 (conda)
conda env create -f environment.yml
conda activate nova_clone-env

# Option 2 (pip)
pip install -r requirements.txt
```

You may verify your installation by running the test suite:

```
python -m pytest tests
```

## System requirements

This package requires Python version >= 3.10.

## Input format

NovaClone expects a dictionary mapping sample names to their **intBC (integration barcode) table**, where each intBC table is a pandas DataFrame with columns:

- **cellBC** — cell barcode  
- **intBC** — integration barcode (transgene insertion site)  
- **UMI_count** — UMI count or evidence score for that integration event

Example:

```
intBC_table_per_sample = {"sample0": intBC_table, "sample1": another_intBC_table}
```
Example `intBC_table`:
| Row number | cellBC | intBC | UMI_count |
|---|---|---|---|
| 1 | AAACCCATCAAACGAA | AAACCCATCAAACGAA | 27 |
| 2 | AAACCCATCAAACGAA | ACCAGTCGTATTGA | 2 |
| 3 | TTGCTACGCGTATCGC | ACCAGTCGTATTGT | 14 |

## Quick start

The typical workflow is:
(0) Read your data and build the intBC_table_per_sample dictionary that NovaClone expects.
(1) Run NovaClone's pre-QC on your intBC_table_per_sample, which will provide quality metrics and highlight potential issues with your data *before* the NovaClone is run.
(2) Run NovaClone on your intBC_table_per_sample.
(3) Run QC on the clone call found by NovaClone. NOTE: you can run this QC on clone calls from any other algorithm you are using, the QC is not specific to the NovaClone algorithm.

```
import pandas as pd
from nova_clone import clone_calling_algorithm
from nova_clone.qc import pre_qc_complete_analysis, qc_complete_analysis

# load your intBC table(s)
intBC_table_sample0 = pd.read_csv('intBC_table_sample0.csv')
intBC_table_sample1 = pd.read_csv('intBC_table_sample1.csv')
intBC_table_per_sample = {"sample0": intBC_table_sample0, "sample1": intBC_table_sample1}  # The sample names can be anything you want e.g. "sample0", "right_lung", etc.

# run pre-QC
pre_qc_complete_analysis(intBC_table_per_sample)

# run clone calling
clone_calling_results = clone_calling_algorithm(intBC_table_per_sample)

# run post-QC
qc_complete_analysis(intBC_table_per_sample, clone_call=clone_calling_results.clone_call)
```

See [Example.ipynb](notebooks/Example.ipynb) for a self-contained example on the macsGESTALT data, and [clone_calling_macsGESTALT_fig2Res.ipynb](notebooks/macsGESTALT_data/clone_calling_macsGESTALT_fig2Res.ipynb) for a longer version of the example which reproduces the figures in our paper.

## Output

NovaClone's `clone_calling_algorithm` returns a `results` tuple which contains the `clone_call`. The main entries of interest are thus:

- `results.clone_call.cell_to_clones_mapping (Dict[str, Set[str]])`: Dictionary mapping cellBCs to clone IDs. A cellBCs mapping to more than one clone is a multiplet, and a cellBC mapping to no clone is an empty cellBC or a dropped cellBC (e.g. due to low quality).
- `results.clone_call.clone_to_cells_mapping (Dict[str, Set[str]])`: Dictionary clone IDs to cellBCs.
- `results.clone_call.clone_intbc_sets (Dict[str, Set[str]])`: Dictionary mapping clone IDs to its set of IntBCs.
- `results.clone_call.cell_intbc_sets (Dict[str, Set[str]])`: Dictionary mapping cellBCs to its set of IntBCs.

## Full API

While we expect the default settings to work well on most datasets (as we show in our paper), here is the full list of parameters.

```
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
```

### Return type

In addition to the `clone_call`, the `results` returned by NovaClone's `clone_calling_algorithm` also contains other information such as the recursive clone call (when NovaClone is run with `recursive=True`).
Below is the exact definition of the return type.

```
CellBCType = str
IntBCType = str
UMICountType = int
CloneType = str


class CloneCallType(NamedTuple):
    clone_to_cells_mapping: Dict[CloneType, Set[CellBCType]]
    cell_to_clones_mapping: Dict[CellBCType, Set[CloneType]]
    clone_intbc_sets: Dict[CloneType, Set[IntBCType]]
    cell_intbc_sets: Dict[CellBCType, Set[IntBCType]]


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
```
