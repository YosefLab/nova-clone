import os
import pickle
from itertools import combinations
from typing import Dict, FrozenSet, List, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from nova_clone.simulation.evaluation import check_missing_files
from nova_clone.simulation.plot_benchmark_lines import DEFAULTS, FIXED, OUTDIR, REPETITIONS

# metrics in the plot and their names
PLOT_METRICS = {
    "triplets_recall": "Triplets recall",
    "triplets_precision": "Triplets precision",
    "robinson_foulds": "RF distance",
}


def get_clades(
    synthetic_data: Dict,
    model_results: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Get the clades (nodes of the tree as sets of cells) of the ground truth tree and of the predicted tree

    Args:
        synthetic_data: simulation results (ground truth)
        model_results: clone calling results with the recursive results

    Returns:
        gt_clades: dataframe of ground truth clades, columns are node, leaves, cells
        pred_clades: dataframe of predicted clades, columns are node, parent, cells
    """
    # multiplets (e.g. 'cell_3_cell_17') are in more than one clone, so we remove them from both trees
    singlet_cells: Set[str] = set()
    for cell, clones in synthetic_data["final_cell_clone"].items():
        if cell.count("cell_") == 1 and len(clones) == 1:
            singlet_cells.add(cell)

    # ground truth tree: subtree_combinations has the leaf clones under each node of the simulated tree,
    # so the cells of a node are the cells of all its leaves
    gt_rows: List[Dict] = []
    for i, leaves in enumerate(synthetic_data["subtree_combinations"]):
        cells: Set[str] = set()
        for leaf in leaves:
            for cell in synthetic_data["clone_cells_dict"][leaf]:
                if cell in singlet_cells:
                    cells.add(cell)
        gt_rows.append({"node": f"gt_{i}", "leaves": set(leaves), "cells": cells})
    gt_clades = pd.DataFrame(gt_rows)

    # predicted tree: recursive_results[clone] is None if the clone was not split, otherwise it has the
    # subclones (clone_call) and their own recursive results (recursive_clone_call), so we go over it level by level
    pred_rows: List[Dict] = []
    levels_to_check = [(
        model_results["clone_calling_results"].clone_to_cells_mapping,
        model_results["recursive_clone_calling_results"],
        None,  # parent node
    )]
    while len(levels_to_check) > 0:
        clone_to_cells, recursive_results, parent = levels_to_check.pop()
        for clone, cells in clone_to_cells.items():
            # clone names start again from clone_0 in every level, so the node name is the full path (clone_2/clone_0)
            if parent is None:
                node = clone
            else:
                node = f"{parent}/{clone}"
            # remove the sample name: 'sample0_cell_12' -> 'cell_12'
            cells_names: Set[str] = set()
            for cell in cells:
                cell_name = "_".join(cell.split("_")[1:])
                if cell_name in singlet_cells:
                    cells_names.add(cell_name)
            pred_rows.append({"node": node, "parent": parent, "cells": cells_names})
            if recursive_results[clone] is not None:
                levels_to_check.append((
                    recursive_results[clone].clone_call.clone_to_cells_mapping,
                    recursive_results[clone].recursive_clone_call,
                    node,
                ))
    pred_clades = pd.DataFrame(pred_rows)
    return gt_clades, pred_clades


def map_gt_clones_to_pred_nodes(
    gt_clades: pd.DataFrame,
    pred_clades: pd.DataFrame,
) -> Dict[str, str]:
    """
    Place every ground truth clone (leaf of the ground truth tree) at the deepest predicted node that has
    more than half of its cells. Several clones can be placed at the same node (a star, no structure between them)

    Args:
        gt_clades: dataframe of ground truth clades
        pred_clades: dataframe of predicted clades

    Returns:
        mapping of ground truth clone to predicted node (clones that no node has more than half of their cells are not in it)
    """
    mapping: Dict[str, str] = {}
    for _, gt_row in gt_clades.iterrows():
        # only the leaves (clones) that still have cells
        if len(gt_row["leaves"]) != 1 or len(gt_row["cells"]) == 0:
            continue
        clone = next(iter(gt_row["leaves"]))
        best_node = None
        best_depth = -1
        for _, pred_row in pred_clades.iterrows():
            shared = len(gt_row["cells"] & pred_row["cells"])
            depth = pred_row["node"].count("/")
            if shared > len(gt_row["cells"]) / 2 and depth > best_depth:
                best_node = pred_row["node"]
                best_depth = depth
        if best_node is not None:
            mapping[clone] = best_node
    return mapping


def resolved_triplets(
    clades: List[FrozenSet[str]],
    clones: List[str],
) -> Set[Tuple[FrozenSet[str], str]]:
    """
    Get all the triplets ((A, B), C) that are resolved in a tree, meaning there is a clade with A and B but not C
    (if A, B and C are in a star, the triplet is not resolved)

    Args:
        clades: clades of the tree, each as a set of ground truth clones
        clones: clones to make the triplets from

    Returns:
        set of resolved triplets, each as ({A, B}, C)
    """
    triplets: Set[Tuple[FrozenSet[str], str]] = set()
    for a, b, c in combinations(clones, 3):
        for pair, out in [((a, b), c), ((a, c), b), ((b, c), a)]:
            for clade in clades:
                if pair[0] in clade and pair[1] in clade and out not in clade:
                    triplets.add((frozenset(pair), out))
                    break
    return triplets


def is_recoverable_clade(
    clade: FrozenSet[str],
    superclone_clones: List[str],
    clones_barcodes: Dict[str, Set[str]],
) -> bool:
    """
    A ground truth clade is recoverable if some barcode is in every clone of the clade and in no other clone
    of the superclone (otherwise no barcode distinguishes the clade, so no method can find it)

    Args:
        clade: the clade, as a set of ground truth clones
        superclone_clones: all the ground truth clones of the clade's superclone
        clones_barcodes: barcodes of every ground truth clone

    Returns:
        True if the clade is recoverable
    """
    inside = set.intersection(*(clones_barcodes[clone] for clone in clade))
    outside = set().union(*(clones_barcodes[clone] for clone in superclone_clones if clone not in clade))
    return len(inside - outside) > 0


def test_is_recoverable_clade():
    clones = ["superclone_0_clone_0", "superclone_0_clone_1", "superclone_0_clone_2"]
    a, b, c = clones
    # {a, b} is marked by x
    barcodes = {a: {"r", "x"}, b: {"r", "x"}, c: {"r"}}
    assert is_recoverable_clade(frozenset([a, b]), clones, barcodes)
    assert is_recoverable_clade(frozenset(clones), clones, barcodes)
    # no barcode distinguishes the clones
    barcodes = {a: {"r"}, b: {"r"}, c: {"r"}}
    assert not is_recoverable_clade(frozenset([a, b]), clones, barcodes)
    # x was lost in b, so no barcode is in all of {a, b}
    barcodes = {a: {"r", "x"}, b: {"r"}, c: {"r"}}
    assert not is_recoverable_clade(frozenset([a, b]), clones, barcodes)
    # x is also in c, so it does not mark {a, b}
    barcodes = {a: {"r", "x"}, b: {"r", "x"}, c: {"r", "x"}}
    assert not is_recoverable_clade(frozenset([a, b]), clones, barcodes)


def test_benchmark_recursive_calling_recoverable_only(tmp_path):
    """
    Two superclones with the same tree ((A, B), C), 2 cells per clone. In superclone_0 the clade (A, B) is
    marked by barcode x, in superclone_1 all clones have the same barcodes, so (D, E) is not recoverable.
    The prediction recovers ((A, B), C) and leaves superclone_1 unsplit.
    """
    from types import SimpleNamespace

    clones = {
        "A": "superclone_0_clone_0", "B": "superclone_0_clone_1", "C": "superclone_0_clone_2",
        "D": "superclone_1_clone_0", "E": "superclone_1_clone_1", "F": "superclone_1_clone_2",
    }
    clone_cells = {clone: [f"cell_{2 * i}", f"cell_{2 * i + 1}"] for i, clone in enumerate(clones.values())}
    synthetic_data = {
        "subtree_combinations": [
            [clones[x] for x in leaves]
            for leaves in ["ABC", "AB", "A", "B", "C", "DEF", "DE", "D", "E", "F"]
        ],
        "clone_cells_dict": clone_cells,
        "final_cell_clone": {cell: {clone} for clone, cells in clone_cells.items() for cell in cells},
        "each_subclone_barcodes": {
            clones["A"]: ["r", "x"], clones["B"]: ["r", "x"], clones["C"]: ["r"],
            clones["D"]: ["s"], clones["E"]: ["s"], clones["F"]: ["s"],
        },
    }

    def cells_of(letters):
        return {f"sample0_{cell}" for x in letters for cell in clone_cells[clones[x]]}

    subclones = SimpleNamespace(
        clone_call=SimpleNamespace(clone_to_cells_mapping={"clone_0": cells_of("AB"), "clone_1": cells_of("C")}),
        recursive_clone_call={"clone_0": None, "clone_1": None},
    )
    model_results = {
        "clone_calling_results": SimpleNamespace(
            clone_to_cells_mapping={"clone_0": cells_of("ABC"), "clone_1": cells_of("DEF")}
        ),
        "recursive_clone_calling_results": {"clone_0": subclones, "clone_1": None},
    }
    synthetic_data_path = tmp_path / "synthetic_data.pickle"
    model_results_path = tmp_path / "model_results.pickle"
    with open(synthetic_data_path, "wb") as f:
        pickle.dump(synthetic_data, f)
    with open(model_results_path, "wb") as f:
        pickle.dump(model_results, f)

    def run(recoverable_only):
        return benchmark_recursive_calling(
            synthetic_data_path=synthetic_data_path, model_results_path=model_results_path,
            recoverable_only=recoverable_only, verbose=False,
        )

    # Full tree: ((D, E), F) is missed, and the clade (D, E) is only in the ground truth (1 of 7 clades)
    results = run(recoverable_only=False)
    assert results["n_gt_triplets"] == 2
    assert results["triplets_recall"] == 0.5
    assert results["triplets_precision"] == 1.0
    assert results["robinson_foulds"] == 1 / 7
    # Recoverable clades only: (D, E) is contracted away, so the prediction is perfect
    results = run(recoverable_only=True)
    assert results["n_gt_triplets"] == 1
    assert results["triplets_recall"] == 1.0
    assert results["triplets_precision"] == 1.0
    assert results["robinson_foulds"] == 0.0


def get_cache_paths(
    cache_dir: str,
    regime: Dict,
    seed: int,
) -> Tuple[str, str]:
    """
    Get the cache paths of the simulation and of the model results (same as in _caching.py:
    <function>/<param>_<value>/.../seed_<seed>/result.pickle)

    Args:
        cache_dir: cache directory
        regime: simulation parameters (in the same order as in the cache path)
        seed: seed of the simulation

    Returns:
        synthetic_data_path: path to the simulation result.pickle
        model_results_path: path to the model result.pickle
    """
    params_path = ""
    for param, value in regime.items():
        params_path += f"{param}_{value}/"
    params_path += f"seed_{seed}/result.pickle"
    synthetic_data_path = os.path.join(cache_dir, "run_synthetic_data_creation_for_eval", params_path)
    model_results_path = os.path.join(cache_dir, "run_model_for_eval", "model_name_clone_calling_algorithm_recursive", params_path)
    return synthetic_data_path, model_results_path


def benchmark_recursive_calling(
    cache_dir: str = "_cache",
    regime: Dict = {**FIXED, **DEFAULTS},
    seed: int = 0,
    synthetic_data_path: str | None = None,
    model_results_path: str | None = None,
    recoverable_only: bool = False,
    verbose: bool = True,
) -> Dict:
    """
    Compare the tree of the recursive clone calling to the ground truth tree of the simulation.
    Both trees have the ground truth clones as leaves: every clone is placed at a predicted node
    (map_gt_clones_to_pred_nodes), and a predicted node = all the clones placed at it or under it.
    With recoverable_only, the ground truth tree is first contracted to its recoverable clades
    (is_recoverable_clade), so the metrics only score the structure that the barcodes can reveal.
    Metrics (triplets only inside each ground truth superclone):
        triplets_recall: fraction of the ground truth triplets that are also in the predicted tree
        triplets_precision: fraction of the predicted triplets that are also in the ground truth tree
        robinson_foulds: normalized RF, clades (with > 1 clone) in only one of the trees / clades of both trees
                         (0 = same tree, 1 = no shared clade)

    Args:
        cache_dir: cache directory
        regime: simulation parameters (in the same order as in the cache path)
        seed: seed of the simulation
        synthetic_data_path: path to the simulation result.pickle, if None taken from the cache
        model_results_path: path to the model result.pickle, if None taken from the cache
        recoverable_only: score against the ground truth tree contracted to its recoverable clades
        verbose: print the metrics

    Returns:
        dictionary with the metrics and the numbers they are calculated from
    """
    # load the simulation and the model results
    cache_synthetic_data_path, cache_model_results_path = get_cache_paths(cache_dir, regime, seed)
    if synthetic_data_path is None:
        synthetic_data_path = cache_synthetic_data_path
    if model_results_path is None:
        model_results_path = cache_model_results_path
    with open(synthetic_data_path, "rb") as f:
        synthetic_data = pickle.load(f)
    with open(model_results_path, "rb") as f:
        model_results = pickle.load(f)

    # both trees as clades of cells, and the ground truth clones placed on the predicted tree
    gt_clades, pred_clades = get_clades(synthetic_data, model_results)
    mapping = map_gt_clones_to_pred_nodes(gt_clades, pred_clades)

    # both trees as clades of ground truth clones
    gt_sets = [frozenset(leaves) for leaves in gt_clades["leaves"]]
    pred_sets: List[FrozenSet[str]] = []
    for node in pred_clades["node"]:
        clones_under = set()
        for clone, placed_node in mapping.items():
            if placed_node == node or placed_node.startswith(node + "/"):
                clones_under.add(clone)
        pred_sets.append(frozenset(clones_under))

    all_clones = sorted(synthetic_data["clone_cells_dict"].keys())
    superclones = sorted({clone.split("_clone_")[0] for clone in all_clones})
    if recoverable_only:
        clones_barcodes = {clone: set(barcodes) for clone, barcodes in synthetic_data["each_subclone_barcodes"].items()}
        superclone_clones = {
            superclone: [clone for clone in all_clones if clone.split("_clone_")[0] == superclone]
            for superclone in superclones
        }
        gt_sets = [
            clade for clade in gt_sets
            if len(clade) == 1 or is_recoverable_clade(
                clade, superclone_clones[next(iter(clade)).split("_clone_")[0]], clones_barcodes,
            )
        ]

    # triplets inside each superclone (clone names are 'superclone_<i>_clone_<j>')
    # clones that were not placed are not in the predicted tree, so their triplets count as missed
    gt_triplets: Set = set()
    pred_triplets: Set = set()
    for superclone in superclones:
        clones = [clone for clone in all_clones if clone.split("_clone_")[0] == superclone]
        gt_triplets |= resolved_triplets(gt_sets, clones)
        mapped_clones = [clone for clone in clones if clone in mapping]
        pred_triplets |= resolved_triplets(pred_sets, mapped_clones)
    n_shared = len(gt_triplets & pred_triplets)
    triplets_recall = n_shared / len(gt_triplets) if len(gt_triplets) > 0 else np.nan
    triplets_precision = n_shared / len(pred_triplets) if len(pred_triplets) > 0 else np.nan

    # normalized Robinson-Foulds, without the clades of one clone (they are in every tree)
    gt_big = {clade for clade in gt_sets if len(clade) > 1}
    pred_big = {clade for clade in pred_sets if len(clade) > 1}
    n_all_clades = len(gt_big) + len(pred_big)
    robinson_foulds = len(gt_big ^ pred_big) / n_all_clades if n_all_clades > 0 else np.nan

    results = {
        "triplets_recall": triplets_recall,
        "triplets_precision": triplets_precision,
        "robinson_foulds": robinson_foulds,
        "n_gt_triplets": len(gt_triplets),
        "n_pred_triplets": len(pred_triplets),
        "n_gt_clones": len(all_clones),
        "n_mapped_clones": len(mapping),
        "n_pred_leaves": int((~pred_clades["node"].isin(pred_clades["parent"])).sum()),
        # clones placed at an internal node (the clone was split, but most of their cells were not in one subclone)
        "n_clones_on_internal_nodes": sum(node in set(pred_clades["parent"]) for node in mapping.values()),
    }
    if verbose:
        print(f"seed {seed}:")
        for key, value in results.items():
            print(f"  {key}: {value:.3f}" if isinstance(value, float) else f"  {key}: {value}")
    return results


def benchmark_default_simulations(
    cache_dir: str = "_cache",
    seeds: range = REPETITIONS,
    recoverable_only: bool = False,
) -> pd.DataFrame:
    """
    Run benchmark_recursive_calling on the simulations with the default parameters

    Args:
        cache_dir: cache directory
        seeds: seeds of the simulations
        recoverable_only: score only the recoverable clades (see benchmark_recursive_calling)

    Returns:
        dataframe with the metrics, one row per seed
    """
    rows: List[Dict] = []
    for seed in seeds:
        # run the recursive clone calling if it is not in the cache (the regular benchmark runs without recursion)
        check_missing_files(model_name="clone_calling_algorithm_recursive", regime_args=dict(DEFAULTS), seed=seed, **FIXED)
        results = benchmark_recursive_calling(cache_dir=cache_dir, regime={**FIXED, **DEFAULTS}, seed=seed,
                                              recoverable_only=recoverable_only, verbose=False)
        rows.append({"seed": seed, **results})
    return pd.DataFrame(rows)


def plot_tree_metrics(
    results: pd.DataFrame,
    outpath: str | None = None,
    title: str = "Recursive calling",
) -> plt.Figure:
    """
    Boxplot of every metric, with a dot for every seed

    Args:
        results: output of benchmark_default_simulations
        outpath: path to save the figure, if None not saved
        title: title of the plot

    Returns:
        the figure
    """
    long_results = results.melt(id_vars="seed", value_vars=list(PLOT_METRICS.keys()), var_name="metric", value_name="score")
    long_results["metric"] = long_results["metric"].map(PLOT_METRICS)
    order = list(PLOT_METRICS.values())

    fig, ax = plt.subplots(figsize=(3, 5))
    sns.boxplot(data=long_results, x="metric", y="score", order=order, color="lightgrey", width=0.6,
                showfliers=False, linecolor="black", linewidth=1, ax=ax)
    rng = np.random.default_rng(0)
    for i, metric in enumerate(order):
        values = long_results.loc[long_results["metric"] == metric, "score"].dropna()
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, facecolors="none", edgecolors="black",
                   s=10, linewidths=0.7, zorder=3,
                   label=f"Simulations (n = {len(values)})" if i == 0 else None)
    ax.set_xlabel("")
    ax.tick_params(axis="x", labelrotation=90)
    ax.set_ylim(0, 1.03)
    ax.set_ylabel("Score")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="center right", frameon=False, fontsize=10, handletextpad=0.2, bbox_to_anchor=(1, 1))
    ax.set_title(title)
    fig.tight_layout()
    if outpath:
        fig.savefig(outpath, bbox_inches="tight", dpi=300)
    return fig


if __name__ == "__main__":
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42
    plt.rcParams["font.size"] = 13
    outdir = os.path.join(OUTDIR, "recursive_calling")
    os.makedirs(outdir, exist_ok=True)

    # the default scores the full ground truth tree; "_recoverable" scores only the clades the barcodes can reveal
    for recoverable_only, suffix, title in [(False, "", "Recursive calling"),
                                            (True, "_recoverable", "Recoverable clades")]:
        results = benchmark_default_simulations(cache_dir="_cache", seeds=REPETITIONS, recoverable_only=recoverable_only)
        print(f"\n===== recoverable_only={recoverable_only}")
        print(results.round(3).to_string(index=False))
        print("\nmean +- SEM:")
        for metric in PLOT_METRICS:
            print(f"  {metric}: {results[metric].mean():.3f} +- {results[metric].sem():.3f}")
        results.to_csv(os.path.join(outdir, f"recursive_calling_tree_metrics{suffix}.csv"), index=False)
        fig = plot_tree_metrics(results, outpath=os.path.join(outdir, f"recursive_calling_tree_metrics{suffix}.pdf"), title=title)
        fig.savefig(os.path.join(outdir, f"recursive_calling_tree_metrics{suffix}.png"), bbox_inches="tight", dpi=200)
