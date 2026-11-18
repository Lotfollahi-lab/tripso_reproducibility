"""Linear probing of the T_tcr-activation GP representation, across methods and seeds.

Two tasks by default, both reading the same per-cell GP representation and differing
only in which cells are kept and what is predicted:

  condition                stimulation state, Rest vs Stim8hr, on NTC cells only.
                           Headline metric = F1 of the `Rest` class.
                           NOTE: this task is SATURATED — even expiMap's single scalar
                           reaches F1(Rest) ~0.975 and tripso ~0.996.

  perturbation_binary      control vs perturbed, **in activated cells only**. Cells =
                           the NTC controls plus the curated perturbation whitelist the
                           scGraph benchmark uses for this GP, restricted to
                           `culture_condition == Stim8hr`; the label collapses every
                           whitelisted perturbation into one `Perturbed` class.
                           Restricted to activated cells because these are TCR-signalling
                           knockouts: with the receptor unengaged (Rest) there is little
                           transcriptional consequence to detect, so resting cells would
                           only add label noise. `--pert-condition Rest` runs exactly that
                           negative control, and `--pert-condition all` pools both.
                           Measured far from saturated (expiMap macro F1 ~0.40).

`perturbation_multiclass` — the same cells with `perturbed_gene_name` as the label — is
also selectable via `--tasks`. It stays off by default for the default whitelist (48
classes, and the binary task has ample headroom), but it is the more informative task for
the small curated gene sets, where it gives 6 and 11 classes and a readable confusion
matrix.

WHICH PERTURBATIONS ARE SCORED (`--gene-set`)
---------------------------------------------
  scgraph (default)   the 47-gene biorxiv whitelist, parsed straight out of
                      `evaluations/scgraph/run_scgraph_zhu.py::GENE_PROGRAMS` with `ast`,
                      so the probe scores exactly the cells the scGraph panel does and the
                      two cannot drift apart. Parsing rather than importing keeps this
                      script free of scgraph_core and its dependencies.
  tcr_paper_all       the published paper's curated regulator list (43 of 55 have cells)
  tcr_paper_top10     the 10 strongest of those, by n_total_de_genes at Stim8hr
  tcr_paper_top5      the 5 strongest
                      -> these three come from `gene_sets/` (see its README and
                      EXCLUDED_GENES.txt) and write under
                      `linear_probing/gene_sets/<set>/<balance>/`, separate from the
                      default-whitelist results.

CONTROL BALANCE (`--balance`)
-----------------------------
  full (default)      every NTC control cell.
  balanced            NTC downsampled. Needed for the small sets: at tcr_paper_top5 the
                      test split holds ~145 perturbed cells against 30,288 NTC (0.48%), so
                      F1 of the minority class is noise-dominated. Binary downsamples NTC
                      1:1 against the perturbed cells; multiclass caps NTC at the median
                      per-gene count so it is one class among equals.
                      The retained NTC cells are chosen ONCE per (gene set, task, split)
                      and cached under `gene_sets/subsample_idx/`, so every method and
                      every model seed is scored on identical cells — otherwise the
                      comparison stops being cell-matched.

Protocol (identical for every method, so the comparison is cell-matched):

    probe train  = the canonical seed-0 VAL split
    probe test   = the canonical seed-0 TEST split
    probe        = tripso.run_linear_probing (Lightning single nn.Linear, AdamW,
                   inverse-frequency class weights, StandardScaler fit on train)

Why val rather than train: only seed 0 has `train_set` embeddings — seeds 1/2 were
embedded test-only (see job_scripts/submit_seed_grid.sh) and regenerating their train
split costs ~360 GB. `val_set` is the same canonical partition, disjoint from test, and
~10% of cells. Caveat: val was tripso's early-stopping monitor, so it
is held out from gradients but not from model selection; SPECTRA was fitted on all cells
and has seen both val and test.

Methods and their input format:
  tripso, tripso_state_learned  HF datasets, one column per GP  (data_type='dataset')
  expimap                       val_latent.h5ad / test_latent.h5ad, 1 dim per GP
                                (written by baselines/expimap/extract_latent.py)
  spectra                       spectra_latent.h5ad over all cells, split by `idx`

CLASSIFIERS
-----------
The canonical probe is `tripso.run_linear_probing` — a Lightning single `nn.Linear` with
cross-entropy, i.e. multinomial logistic regression. `--sklearn` additionally fits
`sklearn.linear_model.LogisticRegression` on the very same feature matrices and splits
(reusing tripso's own `dataset_to_xy`/`h5ad_to_xy`/`make_indices`), writing into a
`sklearn/` subdirectory. It is an independent cross-check, not a replacement, and it is
cheap: the widest case is 27k x 2048 on CPU. Being probability-based it also reports AUROC
and average precision, which stay meaningful where F1 collapses under class imbalance.

Both classifiers emit a confusion matrix. It is computed here rather than inside tripso,
because that package is shared with the tahoe/jiang/endom studies.

Usage:
    python scripts/09_linear_probing.py                            # all tasks/models/seeds
    python scripts/09_linear_probing.py --tasks perturbation_binary
    python scripts/09_linear_probing.py --models tripso --seeds 0 --max-epochs 3
    python scripts/09_linear_probing.py --gene-set tcr_paper_top5 --balance balanced \
        --tasks perturbation_binary perturbation_multiclass --sklearn
    python scripts/09_linear_probing.py --backfill-confusion      # existing results only

Outputs:
    evaluations/linear_probing/{model}__seed{N}/{GP}/{task}/                  (default whitelist)
    evaluations/linear_probing/gene_sets/{set}/{balance}/{model}__seed{N}/{GP}/{task}/
        summary.json, classification_report.csv, predictions.csv, training_curves.png,
        confusion_matrix.csv, confusion_matrix_rownorm.csv, confusion_matrix.png,
        subsample.json                 (balanced arm only)
        sklearn/summary.json, sklearn/classification_report.csv,
        sklearn/predictions.csv, sklearn/confusion_matrix{,_rownorm}.csv,
        sklearn/confusion_matrix.png   (--sklearn only)
"""

import argparse
import ast
import json
import os
import sys
import zlib

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np
import pandas as pd
import pytorch_lightning as pl
import scanpy as sc
from datasets import load_from_disk

import tripso


def _silence_progress_bar():
    """Stop Lightning printing a tqdm frame per batch into the LSF log.

    run_linear_probing constructs its own pl.Trainer, so `enable_progress_bar` cannot be
    passed in; it resolves `pl.Trainer` at call time, so defaulting the flag on the
    module attribute reaches it. Filtering in the job script instead would need single
    quotes, which LSF mangles inside a `bsub /bin/bash -c` body. Unfiltered, a tahoe
    probing run writes a log of ~365 MB.
    """
    original = pl.Trainer

    class QuietTrainer(original):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault('enable_progress_bar', False)
            super().__init__(*args, **kwargs)

    pl.Trainer = QuietTrainer


_silence_progress_bar()

sys.path.insert(0, os.path.dirname(__file__))
from config import (  # noqa: E402
    ROOT_DIR, GROUP_COL, PERT_COL, NTC_COL, NTC_LABEL, EVAL_GP,
    get_emb_dir, get_base_model_dir,
)

GENE_SETS_DIR = os.path.join(ROOT_DIR, 'gene_sets')
sys.path.insert(0, GENE_SETS_DIR)
from tcr_gene_sets import (  # noqa: E402
    CHOICES as GENE_SET_CHOICES, LEGACY_SET, load_gene_set,
)

np.random.seed(0)

HF_MODELS = ('tripso', 'tripso_state_learned')
H5AD_MODELS = ('expimap', 'spectra')
ALL_PROBE_MODELS = HF_MODELS + H5AD_MODELS

BASELINE_DIR = os.path.join(ROOT_DIR, 'baselines')
RESULTS_DIR = os.path.join(ROOT_DIR, 'evaluations', 'linear_probing')
SCGRAPH_SCRIPT = os.path.join(ROOT_DIR, 'evaluations', 'scgraph', 'run_scgraph_zhu.py')
# Cell-matched NTC subsets for the balanced arm, shared by every method and model seed.
SUBSAMPLE_DIR = os.path.join(GENE_SETS_DIR, 'subsample_idx')

BALANCE_MODES = ('full', 'balanced')
# The split of the canonical seed-0 partition the shared NTC subsets are derived from.
# Mirrors the probe's own protocol: train on val, test on test.
SPLIT_FOR = {'train': 'val', 'test': 'test'}

# Label used for the collapsed "any whitelisted perturbation" class.
PERTURBED_LABEL = 'Perturbed'
# NTC as it appears in PERT_COL (distinct from NTC_COL/'non-targeting' in guide_type).
PERT_NTC_LABEL = 'NTC'

TASKS = ('condition', 'perturbation_binary', 'perturbation_multiclass')
# perturbation_multiclass stays selectable but off by default — the binary task has
# ample headroom, so the 48-class version is not needed.
DEFAULT_TASKS = ('condition', 'perturbation_binary')

# Stimulation state the perturbation task is restricted to. These are TCR-signalling
# knockouts, so the response is only expected where the receptor is engaged.
ACTIVATED_LABEL = 'Stim8hr'


def scgraph_whitelist(gp):
    """The curated perturbation whitelist for `gp`, read from run_scgraph_zhu.py.

    Parsed with ast rather than imported: that module pulls in scgraph_core and the
    scGraph stack, none of which this script needs. Parsing keeps a single source of
    truth so the probe and the scGraph panel always score the same cells.
    """
    with open(SCGRAPH_SCRIPT) as fh:
        tree = ast.parse(fh.read())
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if any(getattr(t, 'id', None) == 'GENE_PROGRAMS' for t in node.targets):
            programs = ast.literal_eval(node.value)
            if gp not in programs:
                raise KeyError(
                    f'GP {gp!r} not in GENE_PROGRAMS; have {sorted(programs)}')
            return list(programs[gp])
    raise RuntimeError(f'no GENE_PROGRAMS assignment found in {SCGRAPH_SCRIPT}')


def resolve_whitelist(gene_set, gp):
    """Perturbations to score, for the requested gene set.

    `scgraph` (default) uses the whitelist hardcoded in run_scgraph_zhu.py;
    every other name comes from gene_sets/, which is also what the scGraph panel reads, so
    the two benchmarks stay on the same cells.
    """
    if gene_set == LEGACY_SET:
        return scgraph_whitelist(gp)
    return load_gene_set(gene_set)


def results_root(gene_set, balance):
    """Top of the output tree for one (gene set, balance) combination.

    The default whitelist with the full balance writes directly into RESULTS_DIR; every
    other combination writes under a `gene_sets/` level so the outputs never collide.
    """
    if gene_set == LEGACY_SET and balance == 'full':
        return RESULTS_DIR
    if gene_set == LEGACY_SET:
        return os.path.join(RESULTS_DIR, 'gene_sets', LEGACY_SET, balance)
    return os.path.join(RESULTS_DIR, 'gene_sets', gene_set, balance)


# ── Path resolution ───────────────────────────────────────────────────────────


def emb_split_path(model, seed, split):
    """Path to a tripso model's embedding dataset for one split.

    The genome-scale CD4+ T-cell runs only trained the Base model, so embeddings live
    under `output_base/embeddings`; config.get_emb_dir points `tripso` at the unused
    `output_global`.
    """
    if model in ('tripso', 'main'):
        emb_dir = os.path.join(get_base_model_dir('main', seed), 'embeddings')
    else:
        emb_dir = get_emb_dir(model, seed)
    return os.path.join(emb_dir, f'{split}_set')


def expimap_dir(seed):
    return os.path.join(BASELINE_DIR, 'expimap', f'seed_{seed}')


def spectra_latent_path(seed):
    return os.path.join(BASELINE_DIR, 'spectra', f'seed_{seed}', 'spectra_latent.h5ad')


# ── Cell selection and label construction ─────────────────────────────────────
#
# Both are done here rather than through run_linear_probing's filter_obs_key, because
# dataset_to_xy materialises every non-GP column into pandas: at 2048-d x 7 GPs x 290k
# cells that is ~16 GB moved before any filter would apply.


def _keep_mask(obs_get, task, whitelist, pert_condition, ntc_keep=None):
    """Boolean mask over cells for one task. obs_get(col) -> 1-D str array.

    `ntc_keep` is the balanced arm's shared NTC subset as an array of cell `idx` values;
    None keeps every control.
    """
    if task == 'condition':
        return obs_get(NTC_COL) == NTC_LABEL

    pert = obs_get(PERT_COL)
    is_ntc = pert == PERT_NTC_LABEL
    keep = is_ntc | np.isin(pert, whitelist)
    # TCR-signalling knockouts only have a transcriptional effect where the receptor is
    # engaged, so the perturbation task is scored in activated cells by default.
    if pert_condition != 'all':
        keep &= obs_get(GROUP_COL) == pert_condition
    # Applied last, so the cached idx list and this mask always agree: the subset was
    # drawn from the cells surviving everything above.
    if ntc_keep is not None:
        keep &= ~is_ntc | np.isin(obs_get('idx'), ntc_keep)
    return keep


def _labels(obs_get, task):
    """Label array for one task, or None when an existing column is used as-is."""
    if task == 'perturbation_binary':
        pert = obs_get(PERT_COL)
        return np.where(pert == PERT_NTC_LABEL, PERT_NTC_LABEL, PERTURBED_LABEL)
    return None


def label_col_for(task):
    return {
        'condition': GROUP_COL,
        'perturbation_binary': 'pert_binary',
        'perturbation_multiclass': PERT_COL,
    }[task]


def out_leaf(task, pert_condition):
    """Result directory name for a task.

    The default activated-cell perturbation run keeps the bare task name; the Rest
    negative control and the pooled variant get a suffix so they never overwrite it.
    """
    if task == 'condition' or pert_condition == ACTIVATED_LABEL:
        return task
    return f'{task}_{pert_condition}'


def prepare_dataset(ds, task, whitelist, pert_condition, ntc_keep=None):
    """Subset an HF Dataset to the task's cells and attach its label column."""
    def obs_get(col):
        return np.asarray(ds[col]).astype(str)

    ds = ds.select(np.where(
        _keep_mask(obs_get, task, whitelist, pert_condition, ntc_keep))[0])
    labels = _labels(lambda c: np.asarray(ds[c]).astype(str), task)
    if labels is not None:
        ds = ds.add_column(label_col_for(task), list(labels))
    return ds


def prepare_adata(adata, task, whitelist, pert_condition, ntc_keep=None):
    """Subset an AnnData to the task's cells and attach its label column."""
    def obs_get(col):
        return adata.obs[col].astype(str).to_numpy()

    adata = adata[_keep_mask(obs_get, task, whitelist, pert_condition, ntc_keep)].copy()
    labels = _labels(lambda c: adata.obs[c].astype(str).to_numpy(), task)
    if labels is not None:
        adata.obs[label_col_for(task)] = labels
    return adata


def subset_adata_by_idx(latent, idx_set):
    """Subset an AnnData to cells whose id is in idx_set (obs['idx'] or the index)."""
    if 'idx' in latent.obs.columns:
        mask = latent.obs['idx'].isin(idx_set).to_numpy()
    else:
        mask = latent.obs.index.isin(idx_set)
    return latent[mask].copy()


# ── Balanced arm: one shared NTC subset per (gene set, task, split) ───────────
#
# Drawn once from the canonical seed-0 partition and cached on disk. Every method and
# model seed then filters to the same control cells; if each drew its own sample the
# methods would no longer be scored on identical cells and the comparison would break.


def subsample_path(gene_set, balance_seed, task, split, ext='txt'):
    return os.path.join(
        SUBSAMPLE_DIR, f'{gene_set}__seed{balance_seed}__{task}__{split}.{ext}')


def _subsample_rng(gene_set, balance_seed, task, split):
    """Deterministic per-(set, task, split) RNG, reproducible across processes."""
    key = f'{gene_set}|{task}|{split}|{balance_seed}'.encode()
    return np.random.default_rng(zlib.crc32(key) ^ (balance_seed << 16))


def ntc_target_count(task, pert_counts):
    """How many NTC cells the balanced arm keeps, given the per-gene perturbed counts."""
    if task == 'perturbation_binary':
        # 1:1 against the whole perturbed pool.
        return int(pert_counts.sum())
    if task == 'perturbation_multiclass':
        # One class among equals rather than a 30k-cell attractor.
        return int(np.median(pert_counts))
    raise ValueError(f'task {task!r} has no balanced variant')


def build_ntc_subset(gene_set, whitelist, task, split, pert_condition, balance_seed):
    """Return (ntc_idx array, meta dict) for the balanced arm, building the cache if needed."""
    os.makedirs(SUBSAMPLE_DIR, exist_ok=True)
    txt, js = (subsample_path(gene_set, balance_seed, task, split, e) for e in ('txt', 'json'))
    if os.path.exists(txt) and os.path.exists(js):
        with open(txt) as fh:
            idx = np.array([ln.strip() for ln in fh if ln.strip()], dtype=object)
        with open(js) as fh:
            meta = json.load(fh)
        print(f'    balanced: reusing cached NTC subset ({len(idx)} cells) '
              f'from {os.path.basename(txt)}')
        return idx, meta

    # Always derived from the canonical seed-0 tripso partition, whichever method is being
    # scored, so the subset is a property of the (gene set, task, split) alone.
    ds = load_from_disk(emb_split_path('tripso', 0, split))
    obs = ds.select_columns([c for c in ('idx', PERT_COL, GROUP_COL)
                             if c in ds.column_names]).to_pandas()

    def obs_get(col):
        return obs[col].astype(str).to_numpy()

    keep = _keep_mask(obs_get, task, whitelist, pert_condition)
    sel = obs[keep]
    pert = sel[PERT_COL].astype(str)
    is_ntc = (pert == PERT_NTC_LABEL).to_numpy()

    pert_counts = pert[~is_ntc].value_counts()
    if pert_counts.empty:
        raise RuntimeError(
            f'no perturbed cells for gene set {gene_set!r} in the {split} split — '
            f'cannot balance. Whitelist: {whitelist}')

    candidates = np.sort(sel.loc[is_ntc, 'idx'].astype(str).to_numpy())
    n_target = ntc_target_count(task, pert_counts.to_numpy())
    n_keep = int(min(n_target, len(candidates)))
    rng = _subsample_rng(gene_set, balance_seed, task, split)
    chosen = np.sort(rng.choice(candidates, size=n_keep, replace=False))

    meta = {
        'gene_set': gene_set,
        'task': task,
        'split': split,
        'pert_condition': pert_condition,
        'balance_seed': balance_seed,
        'rule': ('NTC downsampled 1:1 against the perturbed pool'
                 if task == 'perturbation_binary'
                 else 'NTC capped at the median per-gene cell count'),
        'n_ntc_before': int(is_ntc.sum()),
        'n_ntc_after': n_keep,
        'n_ntc_target': int(n_target),
        'n_perturbed': int((~is_ntc).sum()),
        'n_genes': int(len(pert_counts)),
        'median_gene_count': float(np.median(pert_counts.to_numpy())),
        'source_split': f'tripso seed 0 {split}_set',
    }
    if n_keep < n_target:
        meta['note'] = (f'only {len(candidates)} NTC cells available, fewer than the '
                        f'{n_target} the rule asks for; kept all of them')

    with open(txt, 'w') as fh:
        fh.write('\n'.join(chosen.tolist()) + '\n')
    with open(js, 'w') as fh:
        json.dump(meta, fh, indent=2)
    print(f'    balanced: drew {n_keep}/{meta["n_ntc_before"]} NTC cells '
          f'({meta["rule"]}) -> {os.path.basename(txt)}')
    return chosen.astype(object), meta


# ── Confusion matrices ────────────────────────────────────────────────────────
#
# Computed here, never inside tripso: that package lives outside this study and is shared
# with the tahoe/jiang/endom panels. run_linear_probing already writes predictions.csv
# with y_true/y_pred and the class order in summary.json, so this is exact rather than a
# re-derivation.


def plot_confusion(cm, classes, out_png, title):
    n = len(classes)
    size = max(4.0, min(0.55 * n + 2.0, 22.0))
    fig, ax = plt.subplots(figsize=(size, size * 0.92))
    # Row-normalised for colour so a dominant control class cannot flatten the rest.
    with np.errstate(invalid='ignore'):
        norm = cm / cm.sum(axis=1, keepdims=True)
    norm = np.nan_to_num(norm)
    im = ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(n), classes, fontsize=8)
    ax.set_xlabel('predicted')
    ax.set_ylabel('true')
    ax.set_title(title, fontsize=10)
    if n <= 12:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f'{cm[i, j]:d}', ha='center', va='center', fontsize=8,
                        color='white' if norm[i, j] > 0.5 else 'black')
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label='row-normalised')
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def write_confusion(out_dir, title=None):
    """Write confusion_matrix{,_rownorm}.csv and .png from an existing predictions.csv.

    Returns the count matrix, or None when there is nothing to work from.
    """
    from sklearn.metrics import confusion_matrix

    pred_path = os.path.join(out_dir, 'predictions.csv')
    if not os.path.exists(pred_path):
        return None
    # Class labels can legitimately be the empty string in sibling studies; never let
    # pandas turn one into NaN.
    pred = pd.read_csv(pred_path, keep_default_na=False, dtype=str)
    if not {'y_true', 'y_pred'} <= set(pred.columns):
        return None

    summary_path = os.path.join(out_dir, 'summary.json')
    classes = None
    if os.path.exists(summary_path):
        with open(summary_path) as fh:
            classes = json.load(fh).get('classes')
    if not classes:
        classes = sorted(set(pred.y_true) | set(pred.y_pred))
    classes = [str(c) for c in classes]

    cm = confusion_matrix(pred.y_true, pred.y_pred, labels=classes)
    df = pd.DataFrame(cm, index=pd.Index(classes, name='true'),
                      columns=pd.Index(classes, name='predicted'))
    df.to_csv(os.path.join(out_dir, 'confusion_matrix.csv'))

    rows = cm.sum(axis=1, keepdims=True)
    with np.errstate(invalid='ignore', divide='ignore'):
        norm = np.nan_to_num(cm / rows)
    pd.DataFrame(norm, index=df.index, columns=df.columns).to_csv(
        os.path.join(out_dir, 'confusion_matrix_rownorm.csv'))

    plot_confusion(cm, classes,
                   os.path.join(out_dir, 'confusion_matrix.png'),
                   title or os.path.relpath(out_dir, RESULTS_DIR))
    return cm


# ── sklearn cross-check arm ───────────────────────────────────────────────────


def run_sklearn_probe(data_type, gp, label_col, train, test, out_dir, feature_mode,
                      seed, no_class_weights):
    """Fit sklearn LogisticRegression on the same features and splits as the torch probe.

    An independent cross-check, not a replacement: the canonical numbers stay those of
    `tripso.run_linear_probing`. Feature extraction is tripso's own, so the matrices are
    identical to the ones the torch probe sees.

    One deliberate difference: the torch probe carves 15% off its training cells for
    early stopping, whereas lbfgs needs no such held-out set and fits on all of them.

    Being probability-based this arm also reports AUROC and average precision, which stay
    meaningful where F1 collapses under extreme class imbalance (0.48% at tcr_paper_top5).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score, average_precision_score, classification_report, roc_auc_score,
    )
    from sklearn.preprocessing import StandardScaler

    from tripso.Evaluate.linear_probing import dataset_to_xy, h5ad_to_xy
    from tripso.Utils.utils import wrangle_classification_report

    if data_type == 'dataset':
        x_train, y_train, _ = dataset_to_xy(train, gp, label_col, None, None)
        x_test, y_test, _ = dataset_to_xy(test, gp, label_col, None, None)
    else:
        x_train, y_train, _ = h5ad_to_xy(train, gp, label_col, feature_mode, None, None)
        x_test, y_test, _ = h5ad_to_xy(test, gp, label_col, feature_mode, None, None)

    scaler = StandardScaler().fit(x_train)   # fit on train only: no leakage
    x_train, x_test = scaler.transform(x_train), scaler.transform(x_test)

    clf = LogisticRegression(
        max_iter=2000,
        class_weight=None if no_class_weights else 'balanced',
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(x_train, y_train)
    y_pred = clf.predict(x_test)
    proba = clf.predict_proba(x_test)
    classes = [str(c) for c in clf.classes_]

    os.makedirs(out_dir, exist_ok=True)
    report = classification_report(y_test, y_pred, labels=classes, target_names=classes,
                                   output_dict=True, zero_division=0)
    wrangle_classification_report(report).to_csv(
        os.path.join(out_dir, 'classification_report.csv'), index=False)

    pred_df = pd.DataFrame({'y_true': y_test, 'y_pred': y_pred})
    for i, c in enumerate(classes):
        pred_df[f'proba_{c}'] = proba[:, i]
    pred_df.to_csv(os.path.join(out_dir, 'predictions.csv'), index=False)

    summary = {
        'classifier': 'sklearn.linear_model.LogisticRegression(lbfgs)',
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'macro_f1': float(report['macro avg']['f1-score']),
        'weighted_f1': float(report['weighted avg']['f1-score']),
        'n_train': int(len(y_train)),
        'n_test': int(len(y_test)),
        'n_features': int(x_train.shape[1]),
        'classes': classes,
        'class_weight': clf.class_weight,
        'n_iter': int(np.max(clf.n_iter_)),
        'converged': bool(np.max(clf.n_iter_) < clf.max_iter),
    }
    # Threshold-free metrics: the ones that survive a 0.5% minority class.
    seen = set(y_test)
    try:
        if len(classes) == 2:
            pos = classes[1]
            y_bin = (np.asarray(y_test) == pos).astype(int)
            summary['roc_auc'] = float(roc_auc_score(y_bin, proba[:, 1]))
            summary['average_precision'] = float(average_precision_score(y_bin, proba[:, 1]))
            summary['positive_class'] = pos
        elif seen >= set(classes):
            summary['roc_auc_ovr_macro'] = float(
                roc_auc_score(y_test, proba, multi_class='ovr', average='macro',
                              labels=classes))
    except ValueError as e:
        summary['roc_auc_error'] = str(e)

    with open(os.path.join(out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=2)
    write_confusion(out_dir, title=os.path.relpath(out_dir, RESULTS_DIR))
    return summary


# ── Input loading ─────────────────────────────────────────────────────────────


def load_raw(model, seed):
    """Return (data_type, val_obj, test_obj) before any task subsetting.

    Loaded once per (model, seed) and reused across tasks. Raises FileNotFoundError
    when the method's inputs are not on disk yet.
    """
    if model in HF_MODELS:
        paths = {s: emb_split_path(model, seed, s) for s in ('val', 'test')}
        for split, p in paths.items():
            if not os.path.exists(p):
                raise FileNotFoundError(f'{model} seed {seed}: missing {split}_set at {p}')
        return ('dataset',
                load_from_disk(paths['val']), load_from_disk(paths['test']))

    if model == 'expimap':
        d = expimap_dir(seed)
        train_p, test_p = (os.path.join(d, 'val_latent.h5ad'),
                           os.path.join(d, 'test_latent.h5ad'))
        for p in (train_p, test_p):
            if not os.path.exists(p):
                raise FileNotFoundError(
                    f'expimap seed {seed}: missing {p}. Run '
                    'job_scripts/submit_expimap_extract.sh for the val latents.')
        return 'h5ad', sc.read_h5ad(train_p), sc.read_h5ad(test_p)

    if model == 'spectra':
        p = spectra_latent_path(seed)
        if not os.path.exists(p):
            raise FileNotFoundError(f'spectra seed {seed}: missing {p}')
        # SPECTRA is fitted on all cells; the canonical split is applied here, taken
        # from the seed-0 tripso partition so every method scores the same cells.
        val_idx = set(load_from_disk(emb_split_path('tripso', 0, 'val'))['idx'])
        test_idx = set(load_from_disk(emb_split_path('tripso', 0, 'test'))['idx'])
        latent = sc.read_h5ad(p)
        return ('h5ad',
                subset_adata_by_idx(latent, val_idx),
                subset_adata_by_idx(latent, test_idx))

    raise ValueError(f'unknown model {model!r}')


def describe(data_type, train, test, label_col):
    """Log the cell counts and class balance the probe will actually see."""
    def get(obj):
        if data_type == 'dataset':
            return np.asarray(obj[label_col]).astype(str)
        return obj.obs[label_col].astype(str).to_numpy()

    for name, obj in (('train(val split)', train), ('test', test)):
        y = get(obj)
        labels, counts = np.unique(y, return_counts=True)
        shown = '  '.join(f'{a}={b}' for a, b in zip(labels[:6], counts[:6]))
        more = f'  (+{len(labels) - 6} more classes)' if len(labels) > 6 else ''
        print(f'    {name}: {len(y)} cells, {len(labels)} classes  {shown}{more}')


def backfill_confusion():
    """Write confusion matrices for every existing result dir, running no probe.

    `predictions.csv` and the class order in `summary.json` are all a confusion matrix
    needs, so existing runs get theirs without being retrained. Adds files only;
    nothing existing is modified.
    """
    made, skipped = 0, 0
    for dirpath, _, filenames in os.walk(RESULTS_DIR):
        if 'predictions.csv' not in filenames:
            continue
        rel = os.path.relpath(dirpath, RESULTS_DIR)
        if write_confusion(dirpath, title=rel) is None:
            print(f'  [skip] {rel}: predictions.csv has no y_true/y_pred')
            skipped += 1
        else:
            print(f'  [ok]   {rel}')
            made += 1
    print(f'\nBackfilled {made} confusion matrix/matrices under {RESULTS_DIR}/'
          + (f' ({skipped} skipped)' if skipped else ''))


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--models', nargs='+', default=list(ALL_PROBE_MODELS),
                   choices=list(ALL_PROBE_MODELS))
    p.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    p.add_argument('--tasks', nargs='+', default=list(DEFAULT_TASKS), choices=list(TASKS))
    p.add_argument('--gp', default=EVAL_GP, help=f'GP to probe (default: {EVAL_GP}).')
    p.add_argument('--pert-condition', default=ACTIVATED_LABEL,
                   choices=['Stim8hr', 'Rest', 'all'],
                   help='Stimulation state the perturbation tasks are restricted to '
                        f'(default: {ACTIVATED_LABEL}, the activated cells where a '
                        'TCR-pathway knockout is expected to show. "Rest" is the '
                        'negative control; "all" pools both).')
    p.add_argument('--val-size', type=float, default=0.15,
                   help="Fraction of the probe's training cells held out for early "
                        'stopping.')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--max-epochs', type=int, default=100)
    p.add_argument('--patience', type=int, default=10)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--num-workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0,
                   help='Probe RNG seed (val carve-out + init). Not the model seed.')
    p.add_argument('--no-class-weights', action='store_true')
    p.add_argument('--gene-set', default=LEGACY_SET, choices=list(GENE_SET_CHOICES),
                   help=f'Which perturbations to score (default: {LEGACY_SET}, the '
                        '47-gene whitelist from the bioRxiv version of the screen, written '
                        'to the top-level results paths). The tcr_paper_* sets come from gene_sets/.')
    p.add_argument('--balance', default='full', choices=list(BALANCE_MODES),
                   help='full keeps every NTC control; balanced downsamples them to a '
                        'shared, cached subset (default: full).')
    p.add_argument('--balance-seed', type=int, default=0,
                   help='RNG seed for the balanced arm\'s NTC draw. Not a model seed.')
    p.add_argument('--sklearn', action='store_true',
                   help='Also fit sklearn LogisticRegression on the same features and '
                        'splits, into a sklearn/ subdirectory.')
    p.add_argument('--backfill-confusion', action='store_true',
                   help='Standalone mode: write confusion matrices for every existing '
                        'result directory under evaluations/linear_probing from its '
                        'predictions.csv, and run no probe.')
    p.add_argument('--force', action='store_true',
                   help='Rerun even if summary.json already exists.')
    args = p.parse_args()

    if args.backfill_confusion:
        backfill_confusion()
        return

    if args.balance == 'balanced' and 'condition' in args.tasks:
        raise SystemExit(
            "--balance balanced is meaningless for the 'condition' task: it uses NTC "
            'cells only, so there is nothing to balance against. Drop it from --tasks.')

    whitelist = resolve_whitelist(args.gene_set, args.gp)
    origin = ('run_scgraph_zhu.py::GENE_PROGRAMS' if args.gene_set == LEGACY_SET
              else f'gene_sets/{args.gene_set}.csv')
    print(f'gene set {args.gene_set!r} ({origin}): {len(whitelist)} perturbations '
          f'(+ {PERT_NTC_LABEL} controls)  balance={args.balance}')
    print(f'  {" ".join(whitelist)}')
    results_dir = results_root(args.gene_set, args.balance)

    probe_kwargs = dict(
        val_size=args.val_size, batch_size=args.batch_size,
        max_epochs=args.max_epochs, patience=args.patience, lr=args.lr,
        weight_decay=args.weight_decay, num_workers=args.num_workers,
        seed=args.seed, no_class_weights=args.no_class_weights,
    )

    # The balanced arm's NTC subsets are a property of (gene set, task, split) alone, so
    # build them once up front and hand the same cells to every method and model seed.
    ntc_keep = {}
    if args.balance == 'balanced':
        print('\n=== balanced arm: shared NTC subsets ===')
        for task in args.tasks:
            for role, split in SPLIT_FOR.items():
                print(f'  {task} / {role} ({split}_set)')
                ntc_keep[(task, role)] = build_ntc_subset(
                    args.gene_set, whitelist, task, split, args.pert_condition,
                    args.balance_seed)

    skipped = []
    for model in args.models:
        for seed in args.seeds:
            tag = f'{model}__seed{seed}'

            # Which tasks still need doing for this (model, seed)?
            todo = [t for t in args.tasks
                    if args.force or not os.path.exists(
                        os.path.join(results_dir, tag, args.gp,
                                     out_leaf(t, args.pert_condition), 'summary.json'))]
            if not todo:
                print(f'\n=== {tag} === all requested tasks already done — skipping')
                continue

            print(f'\n=== {tag} | GP={args.gp} | tasks={todo} ===')
            try:
                data_type, val_raw, test_raw = load_raw(model, seed)
            except FileNotFoundError as e:
                print(f'  [SKIP] {e}')
                skipped.append(str(e))
                continue

            prep = prepare_dataset if data_type == 'dataset' else prepare_adata

            for task in todo:
                label_col = label_col_for(task)
                leaf = out_leaf(task, args.pert_condition)
                out = os.path.join(results_dir, tag, args.gp, leaf)
                cells = ('NTC only' if task == 'condition'
                         else f'NTC + whitelist, {args.pert_condition} cells')
                print(f'  -- task={task} label={label_col} cells=({cells})')

                keep_train, keep_test = (
                    (ntc_keep[(task, 'train')][0], ntc_keep[(task, 'test')][0])
                    if args.balance == 'balanced' else (None, None))
                train = prep(val_raw, task, whitelist, args.pert_condition, keep_train)
                test = prep(test_raw, task, whitelist, args.pert_condition, keep_test)
                describe(data_type, train, test, label_col)

                # AnnData latents need substring matching against var_names: expiMap
                # upper-cases the GP (T_TCR-ACTIVATION) and SPECTRA prefixes its factor
                # index (6-X-global-X-T_tcr-activation). gp_vars_contains is
                # case-insensitive, so one pattern covers both.
                extra = {} if data_type == 'dataset' else dict(
                    feature_mode='gp_vars_contains')

                try:
                    summary = tripso.run_linear_probing(
                        data_type=data_type,
                        gp=args.gp,
                        label_col=label_col,
                        train_path=train,
                        test_path=test,
                        output_dir=out,
                        **extra,
                        **probe_kwargs,
                    )
                except (KeyError, ValueError) as e:
                    print(f'    [SKIP] {tag} / {task}: {e}')
                    skipped.append(f'{tag} / {task}: {e}')
                    continue

                # n_features varies by method and, for SPECTRA, by seed (its factor
                # labelling is not stable) — surface it next to the metric.
                print(f'    n_features={summary["n_features"]}  '
                      f'accuracy={summary["accuracy"]:.4f}  '
                      f'macro_f1={summary["macro_f1"]:.4f}')

                write_confusion(out, title=f'{tag} | {args.gene_set} | {args.balance} | {task}')

                if args.balance == 'balanced':
                    with open(os.path.join(out, 'subsample.json'), 'w') as fh:
                        json.dump({'train': ntc_keep[(task, 'train')][1],
                                   'test': ntc_keep[(task, 'test')][1]}, fh, indent=2)

                if args.sklearn:
                    sk = run_sklearn_probe(
                        data_type, args.gp, label_col, train, test,
                        os.path.join(out, 'sklearn'),
                        extra.get('feature_mode'), args.seed, args.no_class_weights)
                    auc = sk.get('roc_auc', sk.get('roc_auc_ovr_macro'))
                    print(f'    sklearn: accuracy={sk["accuracy"]:.4f}  '
                          f'macro_f1={sk["macro_f1"]:.4f}'
                          + (f'  roc_auc={auc:.4f}' if auc is not None else '')
                          + ('' if sk['converged'] else '  [DID NOT CONVERGE]'))

                print(f'    -> {out}')

    print(f'\nDone. Results under {results_dir}/')
    if skipped:
        print(f'{len(skipped)} run(s) skipped:')
        for s in skipped:
            print(f'  - {s}')


if __name__ == '__main__':
    main()
