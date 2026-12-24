To reproduce results:
* Data: data_download/ (Zenodo 10520190) -> tripso/00_prepare_data.py -> tripso/01_tokenize_cells.py
  (submit_cpu.sh) -> tripso/add_hvg_to_gpdb.py; GPs from gpdb_progeny_200.csv (../get_progeny.R).
* Tripso (final, Fig. 2B-E, S4): tripso_gene_emb/train.py, arm geneformer_h512_update_emb
  (Geneformer-95M lookup table, hidden/GP latent size 512, trainable embeddings), seeds 0, 1, 2:
      bash tripso_gene_emb/job_scripts/submit_freeze_grid.sh geneformer false
  S4G arms: same script with tahoe_70m / state_learned / random and true/false; mean pooling:
  tripso_gene_emb/job_scripts/submit_gpmean_emb.sh.
* tripso/02_run_tripso.py: earlier run (--depth 2 --gp_latent_size 256 --n_epochs 20, seeds 0/2/3 via
  submit_hparam.sh). Only used to define the train/test split read by the baselines.
* Spectra: spectra/run_{1,2,3} (seeds 0, 2, 3); expiMap: expimap/run_{1,2,3} (seeds 2020, 2, 3).
* Baselines (S4B/C): baselines/ plus ../revision_figures/perturbseq/*_rerun_2509.
* Evaluation of Spectra/expiMap/log-expression: results/.
* Plots and tables: ../revision_figures/perturbseq (see top-level README).
