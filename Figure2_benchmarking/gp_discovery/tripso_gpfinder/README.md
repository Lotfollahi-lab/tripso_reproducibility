# Tripso GP discovery (Fig. 2F/G, Supp. Fig. S5A–D)

Tripso is trained with one PROGENy pathway as a known GP (`--gp_known`), and the GP discovery module
(GPFinder) learns attention over HVGs to recover the other pathway's response genes
(`--gp_of_interest`). Arm used in the figures: Geneformer gene embeddings, trainable
(`geneformer_trainable`), both directions (tgfb, tnfa), seeds 0, 1, 2.

## Run order

| Step | Script(s) | What it does |
|---|---|---|
| 1. Inputs | `submit_rebuild.sh` → `build_inputs.py`, `tokenize_arm.py` | Per direction: gene list (known GP + HVGs), GP databases and tokenized dataset (`rebuild/inputs/{arm}/`) |
| 2. Base model | `submit_gene_emb.sh` → `00_run_gpfinder_gene_emb.py` | Trains the Base model (gene encoder + known GP, 2 blocks, 20 epochs). Run with `FREEZE_EMB=false bash submit_gene_emb.sh geneformer`. The script also trains a 1-block GPFinder; that output is not used. |
| 3. Stage Base checkpoint | `prepare_base_epoch19.sh` | Copies each Base model's final checkpoint (`last.ckpt`, epoch 19) to `output_base_epoch19_{seed}/` |
| 4. GP discovery | `submit_gpfinder.sh` (farm22) or `submit_gpfinder_tiger.sh` (tiger22) → `00_run_gpfinder_2blocks.py`, then `01_run_eval_gene_emb.py` | Trains GPFinder on the epoch-19 Base with `n_blocks=2`, `use_flash=True` (matching the Base), then writes attention matrices and gene-to-GP cosine similarities |
| 5. Check | `check_ckpt_blocks.py` | Confirms the GPFinder checkpoints hold the 2-block Base weights and a trained discovery block |
| 6. Clustering and ranking | `submit_eval.sh` → `02_run_clustering.py`, `03_rank_genes.py` | GP clustering (K by silhouette) and genes ranked by attention |
| 7. Figures | `../../revision_figures/perturbseq/` | Run with `GPFINDER_REV=REVISIONS_2blocks` (and `EMB_NAME=geneformer_trainable` for the module scores) |

`stage_utils.py` holds the shared stage-completeness checks and run naming. Steps 2 and 4 skip runs
that are already complete.

## Settings

- GPFinder must be built with the same `n_blocks` as the Base model. tripso transfers only the
  Base weights that the GPFinder model has, so with tripso's default (`n_blocks=1`) block 1 of
  every Base GP encoder would be dropped.
- GPFinder starts from the Base model's final checkpoint. `00_run_gpfinder_2blocks.py` reads it
  from the staged `output_base_epoch19_{seed}/` folder and refuses to train unless that folder holds
  exactly the epoch-19 checkpoint.
- `submit_gpfinder.sh` trains on 1 GPU with `--batch_size 256` (the same 256 cells per step as
  2 GPUs × 128); `N_TRAIN_GPUS=2` runs 2 × 128.

Check that a finished GPFinder has two blocks (no torch needed):

```bash
unzip -p gene_emb/geneformer_trainable/tgfb/output_gpfinder_0/checkpoints/last.ckpt archive/data.pkl \
  | strings | grep -c 'multi_gp_encoder.encoder.0.blocks.1.'
```

`submit_eval.sh` also calls `rank_genes_by_cosim.py` and `04_calc_module_score_auc.py`, which are
not used for the figures and are not included.
