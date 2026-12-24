import tripso
import os
import sys
import pandas as pd
import shutil

# Directory paths for loading/saving
# NOTE: everything here (checkpoints, data, gpdb) is a symlink back into
# 04.5_HSC_post_qc so we reuse the already-trained weights without duplicating
# data on disk and without writing anything into 04.5_HSC_post_qc.
revisions_dir = 'tripso_reproducibility/04.6_HSC_revisions'

# The three trained-model seeds live in the sibling run_*_by_study directories.
SEEDS = ['run_1', 'run_2', 'run_3']
PATHWAYS = ['WNT', 'GP_JUNB', 'GP_ATF3']

# Optional single-seed argument, e.g. `python generate_gene_cosim.py run_1`,
# to fan the work out over 3 parallel GPU jobs. Pass `all` to keep all 3 seeds.
if len(sys.argv) > 1 and sys.argv[1] != 'all':
    SEEDS = [sys.argv[1]]

# Optional pathway argument(s), e.g. `python generate_gene_cosim.py all GP_HOXA9`,
# to add a single GP without recomputing the ones already on disk.
if len(sys.argv) > 2:
    PATHWAYS = sys.argv[2:]

# Cell-state filters, identical to the PI3K analysis.
cd34_ct = ['1_LT-HSC', '2_ST-HSC', '3_MPP', '4_MEMP', '9_LMPP', '10_CLP', '21_GMP']
sakurai_ct = ['HSPC-HLF', 'HSPC-Cycling', 'HSPC']


def write_gene_embeddings(gp, gpdb, root_dir):
    output_dir = os.path.join(root_dir, "output_global")
    target_dir = os.path.join(output_dir, 'gene_embedding_analysis')
    gpdb_path = os.path.join(root_dir, '../gpdb_tf.csv')
    os.makedirs(target_dir, exist_ok=True)

    gp_genes = gpdb[gp].dropna().tolist()

    # (1) in vivo -- CD34 atlas
    data_dir = os.path.join(root_dir, '../data/processed/cd34')

    gp_downstream = tripso.gpEval(
        dataset_path=data_dir,
        gpdb_path=gpdb_path,
        output_dir=output_dir,
        tissue='HSC',
        model_type='Global',
    )

    for split in ['train', 'val', 'test']:
        gp_downstream.generate_gene_embeddings(
            gp_for_forward=gp,
            gp_for_downstream=gp,
            split=split,
            obs_key='cell_type',
            obs_value=cd34_ct,
            genes_to_keep=gp_genes,
            precision='16-mixed',
            do_ensembl_conversion=False,
            return_gene_cosim='gene_to_gp',
        )

    emb_file_name = f"{gp}_gene_embeddings_{'_'.join(cd34_ct)}"
    dest = os.path.join(target_dir, f'{gp}_cd34_hspc')
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.move(os.path.join(output_dir, emb_file_name), dest)

    # (2) in vitro -- Sakurai HSPC
    data_dir = os.path.join(root_dir, '../data/processed/sakurai_hsc')

    gp_downstream = tripso.gpEval(
        dataset_path=data_dir,
        gpdb_path=gpdb_path,
        output_dir=output_dir,
        tissue='HSC',
        model_type='Global',
    )

    for split in ['train', 'val', 'test']:
        gp_downstream.generate_gene_embeddings(
            gp_for_forward=gp,
            gp_for_downstream=gp,
            split=split,
            obs_key='cell_type',
            obs_value=sakurai_ct,
            genes_to_keep=gp_genes,
            precision='16-mixed',
            do_ensembl_conversion=False,
            return_gene_cosim='gene_to_gp',
        )

    emb_file_name = f"{gp}_gene_embeddings_{'_'.join(sakurai_ct)}"
    dest = os.path.join(target_dir, f'{gp}_sakurai_hspc')
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.move(os.path.join(output_dir, emb_file_name), dest)


for seed in SEEDS:
    root_dir = os.path.join(revisions_dir, f'{seed}_by_study')
    gpdb = pd.read_csv(os.path.join(root_dir, '../gpdb_tf.csv'))
    for gp in PATHWAYS:
        print(f'=== {seed} | {gp} ===', flush=True)
        write_gene_embeddings(gp, gpdb, root_dir)

print('Finished HSC gene cosim (WNT, GP_JUNB, GP_ATF3)', flush=True)
