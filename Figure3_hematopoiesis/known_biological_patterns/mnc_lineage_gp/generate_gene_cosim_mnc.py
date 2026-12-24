"""Per-cell (gene, GP) cosine similarity on the MNC dataset. GPU, lightning2 venv.

One forward pass per GP over the union of the cell types that GP's contrasts need
(see config.PASSES), for each of the three trained seeds and each of the three splits.
The pairwise differential analysis is done afterwards on CPU by plot_importance_vs_deg.py,
which slices these h5ads -- so e.g. GP_RUNX1 is scored once over MEMP/MK/GMP/Mono and
serves all three of its contrasts.

Usage:
    python generate_gene_cosim_mnc.py                 # all seeds, all passes
    python generate_gene_cosim_mnc.py run_1           # one seed, to fan out over 3 jobs
    python generate_gene_cosim_mnc.py run_1 ery_mk    # one seed, one pass
    python generate_gene_cosim_mnc.py all bfue_mk     # all seeds, one pass

Re-running a pass overwrites its outputs, so name the pass explicitly rather than
recomputing everything when you only need one.

Output:
    run_{N}_by_study/output_global/gene_embedding_analysis/{GP}_mnc_{pass_tag}/
        gene_to_{GP}_cosine_similarity_{train,val,test}_set.h5ad
"""

import os
import shutil
import sys

import anndata as ad
import pandas as pd

import tripso

import config

# NOTE: generate_gene_embeddings() calls os.chdir(self.output_dir) as its very first
# statement, and gpEval.__init__ resolves gpdb_path and checkpoints/last.ckpt relative to
# the cwd at construction time. Every path used here therefore has to be absolute --
# config.py builds them all from __file__.


def run_pass(run, pass_tag, gp, gpdb):
    """Score one GP over one pass's cell-type union, for one seed."""
    cell_types = config.PASSES[pass_tag]['cell_types']
    expected_cells = config.PASSES[pass_tag]['n_cells']

    produced = config.produced_cosim_dir(run, gp, cell_types)
    dest = config.cosim_dir(run, gp, pass_tag)

    # A crashed earlier run would leave stale per-split h5ads in the source directory,
    # which the shutil.move below would then carry across as if they were fresh.
    shutil.rmtree(produced, ignore_errors=True)

    gp_genes = gpdb[gp].dropna().tolist()
    print(f'{gp}: {len(gp_genes)} member genes', flush=True)

    gp_downstream = tripso.gpEval(
        dataset_path=config.MNC_TOKENIZED,
        gpdb_path=config.GPDB_TF,
        output_dir=config.output_global(run),
        tissue='HSC',
        model_type='Global',
    )

    for split in config.SPLITS:
        gp_downstream.generate_gene_embeddings(
            gp_for_forward=gp,
            gp_for_downstream=gp,
            split=split,
            obs_key=config.OBS_CELLTYPE,
            obs_value=cell_types,
            genes_to_keep=gp_genes,
            precision='16-mixed',
            do_ensembl_conversion=False,
            return_gene_cosim='gene_to_gp',
        )

    # The cell_type column of the tokenized dataset is a plain string (not a ClassLabel),
    # so the list filter in tkDataset matches on exact strings. Had it been a ClassLabel
    # the filter would have matched nothing and produced empty h5ads with no error, so
    # check the row count before we commit to the rename.
    produced_files = [os.path.join(produced, f'gene_to_{gp}_cosine_similarity_{s}_set.h5ad')
                      for s in config.SPLITS]
    missing = [f for f in produced_files if not os.path.exists(f)]
    if missing:
        raise FileNotFoundError(f'{gp}/{pass_tag}/{run}: missing output(s) {missing}')

    n_cells = sum(ad.read_h5ad(f, backed='r').shape[0] for f in produced_files)
    if n_cells != expected_cells:
        raise ValueError(
            f'{gp}/{pass_tag}/{run}: got {n_cells} cells across splits, '
            f'expected {expected_cells} for {cell_types}'
        )
    print(f'  {n_cells} cells across {len(config.SPLITS)} splits (as expected)', flush=True)

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    shutil.rmtree(dest, ignore_errors=True)
    shutil.move(produced, dest)
    _prune_empty_parents(produced, config.output_global(run))
    print(f'  -> {dest}', flush=True)


def _prune_empty_parents(produced, root):
    """Remove directory levels left behind by a cell-type label containing '/'.

    '4_BFU-E/CFU-E' makes gene_dir_tag a two-segment path, so the output actually lands
    in `<gp>_gene_embeddings_4_BFU-E/CFU-E_3_MK/`. Moving that leaf away leaves an empty
    `<gp>_gene_embeddings_4_BFU-E/` sitting in output_global. Stops at the first
    non-empty directory, and never climbs past `root`.
    """
    root = os.path.abspath(root)
    parent = os.path.dirname(os.path.abspath(produced))
    while parent.startswith(root + os.sep) and not os.listdir(parent):
        os.rmdir(parent)
        parent = os.path.dirname(parent)


def main():
    runs = config.RUNS
    pass_tags = list(config.PASSES)

    if len(sys.argv) > 1 and sys.argv[1] != 'all':
        runs = [sys.argv[1]]
    if len(sys.argv) > 2:
        pass_tags = [sys.argv[2]]

    unknown = [t for t in pass_tags if t not in config.PASSES]
    if unknown:
        raise KeyError(f'unknown pass(es) {unknown}; known: {list(config.PASSES)}')
    unknown = [r for r in runs if r not in config.RUNS]
    if unknown:
        raise KeyError(f'unknown run(s) {unknown}; known: {config.RUNS}')

    gpdb = pd.read_csv(config.GPDB_TF)
    for tag in pass_tags:
        for gp in config.PASSES[tag]['gps']:
            if gp not in gpdb.columns:
                raise KeyError(f'{gp} is not a column of {config.GPDB_TF}')

    for run in runs:
        for tag in pass_tags:
            for gp in config.PASSES[tag]['gps']:
                print(f'=== {run} | {tag} | {gp} ===', flush=True)
                run_pass(run, tag, gp, gpdb)

    print(f'Finished MNC gene cosim: runs={runs} passes={pass_tags}', flush=True)


if __name__ == '__main__':
    main()
