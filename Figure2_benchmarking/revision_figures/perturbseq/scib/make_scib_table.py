"""Render the Perturb-seq scIB tables (publication panel).

Draws two plottable Tables per label key from the CSVs written by ``run_scib.py``:
one with every metric and one with the batch-correction metrics only. Tripso
(``geneformer_h512_update_emb``) x {TGFb, TNFa} -- averaged over seeds 0/1/2 -- against the
log_expr baseline x {TGFb, TNFa}.

The MetricPlotter below is the one from
``02.1_benchmarking_repeat/perturbseq/evaluation_metrics/make_scib_table.ipynb`` (itself a
re-implementation of scib-metrics' own ``plot_results_table`` that works from a saved CSV):
PRGn (green<->purple) circles, YlGnBu ``Total`` bar, ``min_max_scale=False``,
``pdf.fonttype=42``.

``PCR comparison`` is dropped -- it is 0 for every method by construction (see
``run_scib.py``), so it is a dead column rather than a real result.

Seed averaging is a plain mean over the seed rows. The aggregate columns (``Batch
correction``, ``Bio conservation``, ``Total``) are linear combinations of the per-metric
columns, so their mean over seeds equals the aggregate of the means.

No compute: reads two small CSVs. Runs anywhere pandas/plottable are available.
"""

import argparse
import os
import re
from typing import Optional

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.cm import PRGn, YlGnBu
from plottable import ColumnDefinition, Table
from plottable.cmap import normed_cmap
from plottable.plots import bar
from sklearn.preprocessing import MinMaxScaler

matplotlib.rcParams["pdf.fonttype"] = 42

# Colour maps: the plottable defaults used in the 02.1 make_scib_table.ipynb.
CIRCLE_CMAP = PRGn      # per-metric circle cells (green <-> purple)
TOTAL_CMAP = YlGnBu     # aggregate 'Total' bar

HERE = os.path.dirname(os.path.abspath(__file__))
PERTURBSEQ_DIR = os.path.dirname(HERE)
FIG_DIR = os.path.join(PERTURBSEQ_DIR, "figures")

LABELS = ["target_pathway", "cell_type"]
DROP_COLS = ["PCR comparison"]   # 0 for every method -- see the module docstring
DATASET_LABEL = "Perturb-seq (Jiang)"

# Batch-correction metrics + the aggregate columns, as in the 02.1 notebook.
BATCH_COLS = ["BRAS", "iLISI", "KBET", "Graph connectivity", "Batch correction", "Total"]

SEED_RE = re.compile(r"_seed\d+$")   # rows differing only by this suffix are averaged

DISPLAY_NAMES = {
    "tripso_TGFb": "Tripso TGFb",
    "tripso_TNFa": "Tripso TNFa",
    "expr_TGFb": "log expr TGFb",
    "expr_TNFa": "log expr TNFa",
}


class MetricPlotter:
    """Plot scIB metrics as a plottable Table (rows = methods, cols = metrics)."""

    def __init__(self, results_df: pd.DataFrame):
        self.results_df = results_df.copy()

    def get_scaled_results(self, min_max_scale=True, recompute_total=False):
        df = self.results_df
        if min_max_scale:
            scaler = MinMaxScaler()
            df = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)
        if recompute_total:
            df['Total'] = df.mean(axis=1)
        return df

    def plot_results(self, min_max_scale=True, show=True, save_path: Optional[str] = None,
                     show_n: Optional[int] = None, recompute_total: Optional[bool] = False,
                     title: Optional[str] = None):
        df = self.get_scaled_results(min_max_scale=min_max_scale, recompute_total=recompute_total)
        plot_df = df.sort_values(by='Total', ascending=False).astype(float)
        plot_df['Method'] = plot_df.index
        if show_n:
            plot_df = pd.concat([plot_df.head(n=show_n), plot_df.tail(n=show_n)])

        cmap_fn = lambda col_data: normed_cmap(col_data, cmap=CIRCLE_CMAP, num_stds=2.5)
        column_definitions = [
            ColumnDefinition('Method', width=1.5, textprops={'ha': 'left', 'weight': 'bold'}),
        ] + [
            ColumnDefinition(
                col, title=col.replace(' ', '\n', 1), width=1,
                textprops={'ha': 'center', 'bbox': {'boxstyle': 'circle', 'pad': 0.25}},
                cmap=cmap_fn(plot_df[col]), formatter='{:.2f}',
            )
            for col in plot_df.columns if col not in ['Method', 'Total']
        ] + [
            ColumnDefinition(
                'Total', width=1, title='Total', plot_fn=bar,
                plot_kw={'cmap': TOTAL_CMAP, 'plot_bg_bar': False, 'annotate': True,
                         'height': 0.9, 'formatter': '{:.2f}'},
                border='left',
            )
        ]

        with matplotlib.rc_context({'svg.fonttype': 'none'}):
            fig, ax = plt.subplots(figsize=(len(plot_df.columns) * 1.25, 3 + 0.3 * len(plot_df)))
            Table(
                plot_df, cell_kw={'linewidth': 0, 'edgecolor': 'k'},
                column_definitions=column_definitions, ax=ax, row_dividers=True,
                footer_divider=True, textprops={'fontsize': 11, 'ha': 'center'},
                row_divider_kw={'linewidth': 1, 'linestyle': (0, (1, 5))},
                col_label_divider_kw={'linewidth': 1, 'linestyle': '-'},
                column_border_kw={'linewidth': 1, 'linestyle': '-'},
                index_col='Method',
            ).autoset_fontcolors(colnames=plot_df.columns)
            if title:
                ax.set_title(title, fontsize=14, weight='bold', pad=24)

        if save_path:
            fig.savefig(save_path, facecolor=ax.get_facecolor(), dpi=300, bbox_inches='tight')
            print('wrote', save_path)
        if show:
            plt.show()
        plt.close(fig)


def clean_index(idx):
    """``X_tripso_TGFb_seed1`` -> ``Tripso TGFb``: strip the obsm prefix and the seed
    suffix, so the seed replicates of one method collapse onto a single label."""
    out = []
    for k in idx:
        e = str(k)[2:] if str(k).startswith('X_') else str(k)
        e = SEED_RE.sub('', e)
        out.append(DISPLAY_NAMES.get(e, e))
    return out


def load_scib_csv(path):
    """Read one scIB CSV -> float DataFrame; drop the 'Metric Type' row and the dead
    PCR column; clean the index to method display names and average over seeds."""
    df = pd.read_csv(path, index_col=0)
    df = df[df.index != 'Metric Type'].astype(float)
    df = df.drop(columns=DROP_COLS, errors='ignore')
    df.index = clean_index(df.index)
    n_seeds = df.groupby(level=0).size()
    for method, n in n_seeds.items():
        if n > 1:
            print(f"  averaging {n} seeds for {method}")
    # sort=False keeps the CSV's method order; the plot re-sorts by Total anyway.
    return df.groupby(level=0, sort=False).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", nargs="+", default=LABELS)
    parser.add_argument("--scib-dir", default=HERE)
    parser.add_argument("--fig-dir", default=FIG_DIR)
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    for name in args.labels:
        path = os.path.join(args.scib_dir, f"scib_results_{name}.csv")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{path} not found -- run run_scib.py first.")
        print(f"=== {name} ===")
        df = load_scib_csv(path)
        print(f"  {df.shape[0]} methods x {df.shape[1]} metrics")
        MetricPlotter(results_df=df).plot_results(
            min_max_scale=False, show=False, title=f"{DATASET_LABEL}: {name}",
            save_path=os.path.join(args.fig_dir, f"scib_{name}_table.pdf"),
        )
        # Second table: batch-correction metrics only (plus the aggregate columns).
        batch_cols = [c for c in BATCH_COLS if c in df.columns]
        MetricPlotter(results_df=df[batch_cols]).plot_results(
            min_max_scale=False, show=False,
            title=f"{DATASET_LABEL}: {name} (batch correction)",
            save_path=os.path.join(args.fig_dir, f"scib_{name}_table_batch.pdf"),
        )
        df.to_csv(os.path.join(args.fig_dir, f"scib_{name}_seed_averaged.csv"))


if __name__ == "__main__":
    main()
