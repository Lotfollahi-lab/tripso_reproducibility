"""Cell-level pathway classification for the Tripso run (publication panel).

Predicts ``target_pathway`` (TGFb vs TNFa) from the whole-cell representation
(``cell_token``) with kNN (k=30) and logistic regression, for the Tripso run used in the
perturb-seq panels: ``geneformer_h512_update_emb`` (02.2 gene-embedding ablation), seeds
0/1/2.

The probing protocol is that of
``02.1_benchmarking_repeat/perturbseq/evaluation_metrics/eval_knn_cell.py`` -- same
``calc_eval_metrics`` call, same k, same train-fit ``StandardScaler`` before the logistic
regression -- so the CSVs are directly comparable with the Expimap / Spectra ones in the
02.1 tree, which ``plot_f1_cell.py`` reads alongside them. Only the Tripso arm is run here,
and its replicates are ``seed_{0,1,2}`` of one run.

**Requires the Global stage.** ``cell_token`` is written by the Global model only; the
ablation run ships a Base stage (``output_base``), whose exports carry the per-GP
embeddings and ``gene_encoder_cls`` but no ``cell_token``. Train it first with

    python 02.2_benchmark_gene_emb_ablation/train.py --emb_name geneformer --seed S \\
        --model_type Global --tripso_latent_size original --freeze_gene_emb false
    python 02.2_benchmark_gene_emb_ablation/generate_embeddings.py --emb_name geneformer \\
        --seed S --tripso_latent_size original --freeze_gene_emb false --model_stage global

(both stages are submitted by ``../submit_update_gpu.sh``).

CPU job in the tripso venv.
"""

import argparse
import os

import numpy as np
import scanpy as sc
from datasets import load_from_disk
from sklearn import preprocessing

from tripso.Evaluate.downstream import calc_eval_metrics
from tripso.Utils.utils import encode_labels_h5ad

np.random.seed(0)

# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO_ROOT = os.path.dirname(os.path.dirname(HERE))

ABLATION_RUNS = os.path.join(
    REPRO_ROOT, "02.2_benchmark_gene_emb_ablation", "runs", "geneformer_h512_update_emb"
)
OUTPUT_DIR = os.path.join(HERE, "eval_cell")

# The whole-cell representation. calc_eval_metrics special-cases this name: instead of
# subsetting .X by var names it uses the full matrix, which is why pp_cell_token renames
# the vars to cls_*.
GP = "cell_token"
LABEL = "target_pathway"
LABEL_ID = f"{LABEL}_id"
K = 30


def embeddings_path(seed, split):
    return os.path.join(ABLATION_RUNS, f"seed_{seed}", "output_global", "embeddings", split)


def pp_cell_token(data, obs_cols):
    adata = sc.AnnData(
        X=np.array(data[GP]),
        obs=data.select_columns(obs_cols).to_pandas(),
    )
    adata.var.index = [f"cls_{i}" for i in range(len(adata.var.index))]
    return adata


def run_seed(seed):
    train_path = embeddings_path(seed, "train_set")
    test_path = embeddings_path(seed, "test_set")
    for p in (train_path, test_path):
        if not os.path.isdir(p):
            raise FileNotFoundError(
                f"embeddings not found: {p}\n"
                "The Global stage has not been trained/exported for this seed -- see the "
                "module docstring."
            )

    print(f"\n=== seed {seed} | loading {os.path.dirname(train_path)} ===")
    train_set = load_from_disk(train_path).shuffle(seed=0)
    test_set = load_from_disk(test_path).shuffle(seed=0)

    if GP not in train_set.column_names:
        raise KeyError(
            f"'{GP}' is not a column of {train_path} (columns: {train_set.column_names}). "
            "These look like Base-stage embeddings; only the Global stage writes cell_token."
        )

    obs_cols = ["idx", LABEL, "gene"]
    cell_train = pp_cell_token(train_set, obs_cols)
    cell_test = pp_cell_token(test_set, obs_cols)

    # Encode the label on train, then map onto test: encode_labels_h5ad numbers classes in
    # order of appearance, so encoding the two splits independently could disagree.
    cell_train = encode_labels_h5ad(cell_train, LABEL, LABEL_ID)
    conversion = cell_train.obs[[LABEL, LABEL_ID]].drop_duplicates()
    conversion_dict = dict(zip(conversion[LABEL], conversion[LABEL_ID]))
    cell_test.obs[LABEL_ID] = cell_test.obs[LABEL].map(conversion_dict)

    out_label = os.path.join("tripso", f"seed_{seed}")

    print("===========================")
    print("Predicting target pathway from cell token")
    print("===========================")
    calc_eval_metrics(
        cell_train,
        cell_test,
        GP,
        LABEL_ID,
        output_dir=os.path.join(OUTPUT_DIR, out_label, "knn"),
        k=K,
        data_type="h5ad",
    )

    print("\n*** Scaling data for logistic regression ***\n")
    scaler = preprocessing.StandardScaler().fit(cell_train.X)
    cell_train.X = scaler.transform(cell_train.X)
    cell_test.X = scaler.transform(cell_test.X)

    calc_eval_metrics(
        cell_train,
        cell_test,
        GP,
        LABEL_ID,
        output_dir=os.path.join(OUTPUT_DIR, out_label, "logistic_regression"),
        data_type="h5ad",
        model_type="logistic",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()

    for seed in args.seeds:
        run_seed(seed)
    print(f"\nDone -> {OUTPUT_DIR}/tripso/seed_*/{{knn,logistic_regression}}/")


if __name__ == "__main__":
    main()
