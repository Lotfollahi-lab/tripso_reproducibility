Tahoe-100M benchmark (drug MoA subset)
======================================

Environment
-----------
* tripso_env_2026: Python environment with the tripso package installed.
* scfoundation_2026 (tripso_env_2026 + anndata 0.11.4 + local_attention): native-tokenization
  Geneformer and scFoundation gpMean baselines (see the job script headers).
* scarches-py310 (conda): EXPIMAP. Needs a V100 pin (torch 2.0.1 has no kernels for H100/H200).
* spectra_env: SPECTRA and the pseudobulk DESeq2 run.

Data
----
The input is a downsample of Tahoe-100M (built in preprocessing/fetch_and_preprocess/):
compounds are kept by drug MoA,

    drug_metadata[~drug_metadata['moa-fine'].isin(['unclear', 'Adrenoceptor agonist',
                                                   'Multi-TK inhibitor', 'Other TK inhibitor'])]

i.e. 147 of 379 compounds, plus the DMSO_TF vehicle controls, with a deterministic 10%
per-cell subsample -> tahoe_subset_moa147_dmso_10pct.h5ad (3,772,166 cells x 62,710 genes,
raw counts). gpdb_tahoe.csv holds the 17 gene programs (built in prepare_gpdb.ipynb and
prepare_gpdb/).

Order of steps
--------------
1. Preprocessing and reference model (preprocessing/, see README_pipeline.md):
   build the subset + HVGs, add n_counts / symbol var_names, tokenize, train Base + Global.
   The trained Global model can instead be downloaded from W&B with download_artefacts.py
   (-> TAHOE_global_model/).
2. Reference embeddings: python generate_embeddings_tahoe.py
   (-> TAHOE_global_model/embeddings/{train_set,test_set}; this split is reused by all baselines).
3. Gene-embedding ablation (geneformer / state_learned, frozen / trainable, seeds 0-2):
   bash job_scripts/submit_freeze_grid.sh   (train_tripso_with_gene_emb.py + generate_embeddings_tahoe.py,
   outputs under runs_gene_emb/{run}/seed_{N}/). All seeds share the data split (DATA_SEED = 0).
4. Baselines
   * EXPIMAP:  expimap/submit_gpu.sh (seed 0), job_scripts/submit_baseline_seeds.sh (seeds 1, 2),
               job_scripts/submit_expimap_extract.sh (val latents for linear probing).
   * SPECTRA:  spectra/submit_cpu.sh (seed 0, ~6.4 days on CPU), job_scripts/submit_baseline_seeds.sh.
   * gpMean foundation-model baselines (test split, written to runs/):
               job_scripts/submit_gpmean_geneformer.sh, submit_geneformer_native.sh,
               submit_geneformer_104m.sh, submit_{scgpt,state,tahoe}_fullgex.sh, submit_scfoundation.sh.
5. Evaluation
   * Linear probing: eval_linear_layer.py (single seed, all GPs);
     eval_linear_layer_seeds.py via job_scripts/submit_linear_probing_seeds.sh (seeds 0-2).
   * scGraph: evaluation_metrics/scgraph/run_scgraph_tahoe.py (4 GPs) and the random-reference
     null over all 17 GPs, run_scgraph_null_all_tahoe_gp.py (submit with submit_scgraph_null.sh).
6. Pseudobulk DEGs (pseudobulk_deg/): run_deseq_tahoe.py (submit_cpu.sh), then count_degs.py,
   lfc_sweep.py and gp_signal_vs_benchmark.py.

Training notes
--------------
* state_learned_h2048_update_emb seeds 1 and 2 did not complete the nominal 20 Base epochs:
  both runs were pre-empted on the cluster and stopped at ~19.6 / 20 epochs (seed 1: 19.61,
  seed 2: 19.56; val/loss 30.50 and 31.90). Their last.ckpt is used as the final checkpoint
  and their test_set embeddings are generated from it
      SEEDS="1 2" FREEZE=false STAGE=embed bash job_scripts/submit_freeze_grid.sh state_learned
  Seed 0 of that arm and all geneformer_h512_update_emb seeds completed 20 epochs.
* tripso's resume_training=True restores model weights only (optimizer, LR scheduler,
  warmup and epoch counter are reset and max_epochs restarts from 0), so it cannot be used
  to finish a truncated run.
