"""
Scaling with the number of clones (reviewer question): cell F1, barcode F1 and run time as the number of
clones grows, at the main benchmark's default homoplasy (sigma 0.5) and at two intBC lengths.

- number_superclones is a top-level argument of eval_function (not part of regime_args), so it is
  moved out of regime_args by eval_function_number_of_clones below.
- The library size grows with the number of clones (clone_to_sequences.py), so with 14 nt intBCs the
  barcode space (4^14) is never filled. The 8 nt context (4^8 = 65,536) is where more clones cover a
  large part of the barcode space.
- Same regimes as the number_superclones knob of slice_benchmark_clone_calling_hard.py, so the cached
  results are shared.

Plotted by plot_clones_row in plot_benchmark_lines_hard.py (clones_cellF1_barcodeF1_runtime.png).

Run with (from nova-clone/):
$ time python -m nova_clone.simulation.slice_benchmark_clone_calling_number_of_clones
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))
from nova_clone.simulation.evaluation import eval_function as eval_function_clone_calling
from nova_clone.simulation.slice_benchmark import slice_benchmark


def eval_function_number_of_clones(model_name, metric_name, regime_args, repetition):
    regime_args = dict(regime_args)
    number_superclones = regime_args.pop("number_superclones")
    return eval_function_clone_calling(
        model_name=model_name,
        metric_name=metric_name,
        number_superclones=number_superclones,
        regime_args=regime_args,
        repetition=repetition,
    )


def slice_benchmark_clone_calling_number_of_clones():
    slice_benchmark(
        model_names=["clone_calling_algorithm", "cassiopeia", "jaccard_hierarchical", "pearson_hdbscan"],
        metric_names=[
                "subclone_cells_F1",     # are cells assigned to the right (sub)clone
                "subclone_barcodes_F1",  # are the right intBC sets recovered
                "time_model",
            ],
        eval_function=eval_function_number_of_clones,
        # contexts are merged into regime_args, so size_of_barcodes and homoplasy_sigma reach the simulation
        context_names=["seq_error_sub_rate", "missing_data_rate", "multiplet_rate", "homoplasy_sigma",
                       "size_of_barcodes"],
        context_values=[
            {"seq_error_sub_rate": 0.0001, "missing_data_rate": 0.05, "multiplet_rate": 0.05,
             "homoplasy_sigma": 0.5, "size_of_barcodes": 14},
            {"seq_error_sub_rate": 0.0001, "missing_data_rate": 0.05, "multiplet_rate": 0.05,
             "homoplasy_sigma": 0.5, "size_of_barcodes": 8},
        ],
        knobs=["number_superclones"],
        defaults={"number_superclones": 50},
        ranges={"number_superclones": [10, 25, 50, 100]},
        repetitions=range(10),
        plot_model_params=None,
        metric_display_names=None,
        knob_display_names=None,
        metric_lower_is_better=None,
        log=False,
        use_tqdm=True,
        aggregation="mean",
        use_ranks=False,
        plot_type="lines",
        cmap="YlGnBu",
        fmt=None,
        figsize=None,
        ylim=None,
        outdir="slice_benchmark_clone_calling_number_of_clones_figures",
        num_processes=8,
    )


if __name__ == "__main__":
    slice_benchmark_clone_calling_number_of_clones()
