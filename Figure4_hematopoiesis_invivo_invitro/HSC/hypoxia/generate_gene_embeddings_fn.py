import tripso
import os
import pandas as pd
import numpy as np
from datasets import load_from_disk
from tripso.Utils.utils import dataset_pivot_longer

# Directory paths for loading/saving 
root_dir = 'tripso_reproducibility/04.5_HSC_post_qc/run_1_by_study' 
output_dir = os.path.join(root_dir, "output_base")
gpdb_path = os.path.join(root_dir, '../gpdb_tf.csv')


gpdb = pd.read_csv(gpdb_path)

def write_gene_embeddings(gp):
    gp_genes = gpdb[gp].dropna().tolist()

    # (1) in CD34 atlas
    data_dir = os.path.join(root_dir, '../data/processed/cd34')

    gp_downstream = tripso.gpEval(
        dataset_path=data_dir,
        gpdb_path=gpdb_path,
        output_dir=output_dir,
        tissue='HSC',
        model_type='Base',
    )
    
    for t in ['train', 'val', 'test']:
        gp_downstream.generate_gene_embeddings(
            pathway = gp,
            split=t,
            obs_key='cell_type',
            obs_value=['1_LT-HSC', '2_ST-HSC', '3_MPP', '4_MEMP', '9_LMPP', '10_CLP', '21_GMP'],
            genes_to_keep=gp_genes,
            precision = '16-mixed',
            do_ensembl_conversion=False,
            return_gene_cosim='gene_to_gp',
            )


    # # (2) in vitro
    # data_dir = os.path.join(root_dir, '../data/processed/sakurai_hsc')

    # gp_downstream = tripso.gpEval(
    #     dataset_path=data_dir,
    #     gpdb_path=gpdb_path,
    #     output_dir=output_dir,
    #     tissue='HSC',
    #     model_type='Base',
    # )

    # for t in ['train', 'val', 'test']:
    #     gp_downstream.generate_gene_embeddings(
    #         pathway = gp,
    #         split=t,
    #         obs_key='cell_type',
    #         obs_value=['HSPC-HLF',  'HSPC-Cycling', 'HSPC', 'CD34+GATA2+ Prog',],
    #         genes_to_keep=gp_genes,
    #         precision = '16-mixed',
    #         do_ensembl_conversion=False,
    #         return_gene_cosim='gene_to_gp',
    #         )

    
# for gp in ['GP_HOXA9', 'PI3K', 'WNT']: 
for gp in ['Hypoxia']:
    write_gene_embeddings(gp)