"""Extract per-gene importance scores (gene→GP cosine similarity) for a scenario.

For the given scenario's GP, tripso scores every GP member gene in every cell as
the cosine similarity between the gene's contextual embedding and the GP token
embedding (return_gene_cosim='gene_to_gp'). We run this over all cells belonging
to the scenario's query + ref groups. --run picks the weights: 'main' (default,
Global), 'no_freeze' (Global, Base unfrozen during the Global stage) or 'lite'
(Tripso Lite base model). All three were trained on the 'main' tokenization.

Usage:
    python scripts/09_gene_importance_cosim.py --scenario hoxa9_hsc_vs_myeloid --seed 0
    python scripts/09_gene_importance_cosim.py --scenario irf1_cdc_vs_pdc --seed 0 --run lite

Outputs (per split, moved out of the run dir into evaluations/):
    evaluations/gene_cosim/{run}/seed_{s}/{scenario}/
        gene_to_{GP}_cosine_similarity_{train,val,test}_set.h5ad
    (cells x genes; .X = cosine similarity, .obs['AuthorCellType_Broad'], .var_names = gene symbols)
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(__file__))
from config import (
    GPDB_PATH, SCENARIOS, IMPORTANCE_DEG_RUN, IMPORTANCE_DEG_CELLTYPE_COL,
    ROOT_DIR, get_gp_genes, get_tokenized_dir, get_global_model_dir, get_eval_dir,
)

import tripso

# run -> (gpEval model_type, model dir for a seed). 'lite' is not in TRAINING_RUNS
# (it lives in scripts_lite/config.py) and has only a Base-style output dir.
RUNS = {
    'main':      ('Global', lambda s: get_global_model_dir('main', s)),
    'no_freeze': ('Global', lambda s: get_global_model_dir('no_freeze', s)),
    'lite':      ('Lite',   lambda s: os.path.join(ROOT_DIR, 'runs', 'lite', f'seed_{s}', 'output_base')),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', required=True, choices=list(SCENARIOS.keys()))
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--run', default=IMPORTANCE_DEG_RUN, choices=list(RUNS))
    args = parser.parse_args()

    scenario = SCENARIOS[args.scenario]
    gp = scenario['gp']
    run_name = args.run
    model_type, model_dir_fn = RUNS[run_name]
    seed = args.seed

    gp_genes = get_gp_genes(gp)
    # All cells from both groups are scored; the query/ref split happens downstream.
    obs_value = scenario['query'] + scenario['ref']

    dataset_path = get_tokenized_dir('main')
    model_dir = model_dir_fn(seed)
    ckpt = os.path.join(model_dir, 'checkpoints', 'last.ckpt')
    if not os.path.exists(ckpt):
        raise FileNotFoundError(f"{model_type} model checkpoint not found: {ckpt}")

    out_dir = get_eval_dir('gene_cosim', run_name, seed)
    dest = os.path.join(out_dir, args.scenario)
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n=== gene importance (gene→GP cosim) | scenario={args.scenario} '
          f'| GP={gp} | run={run_name} ({model_type}) | seed={seed} ===')
    print(f'  groups: query={scenario["query"]}  ref={scenario["ref"]}')
    print(f'  {len(gp_genes)} genes in {gp}')

    ev = tripso.gpEval(
        dataset_path=dataset_path,
        gpdb_path=GPDB_PATH,
        output_dir=model_dir,   # gpEval discovers <output_dir>/checkpoints/last.ckpt
        tissue='zeng',
        model_type=model_type,
        seed=seed,
    )

    for split in ['train', 'val', 'test']:
        print(f'  Processing {split}...')
        ev.generate_gene_embeddings(
            gp_for_forward=gp,
            gp_for_downstream=gp,
            split=split,
            obs_key=IMPORTANCE_DEG_CELLTYPE_COL,
            obs_value=obs_value,
            genes_to_keep=gp_genes,
            return_gene_cosim='gene_to_gp',
            precision='16-mixed',
        )

    # generate_gene_embeddings writes to
    #   <model_dir>/{gp}_gene_embeddings_{obs_value joined by '_'}/
    # Move that whole folder to the clean evaluations location.
    produced = os.path.join(model_dir, f'{gp}_gene_embeddings_{"_".join(obs_value)}')
    if not os.path.isdir(produced):
        raise FileNotFoundError(f"Expected output folder not found: {produced}")
    if os.path.exists(dest):
        shutil.rmtree(dest)
    shutil.move(produced, dest)

    print(f'\nDone. gene cosim h5ads -> {dest}')


if __name__ == '__main__':
    main()
