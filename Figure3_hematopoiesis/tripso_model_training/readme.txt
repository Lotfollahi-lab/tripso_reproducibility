To reproduce results (original folder: 04.5_HSC_post_qc):
* Inputs: annotated CITE-seq MNC and CD34+ objects (provided by collaborators; alignment and annotation
  code is not part of this repository) and public datasets, see 01_prepare_data_step1.py.
  Sakurai et al. (GSE192519): data_raw/download_sakurai.sh -> data_raw/do_conversion.sh (convert_sakurai.R).
* GPs: 00_make_gp_file.ipynb (-> gpdb_tf.csv; CollecTRI TF GPs gp_nw_all.csv + PROGENy, see
  ../../Figure2_benchmarking/get_progeny.R); make_gpdb_symbol.ipynb (-> gpdb_symbol.csv).
  gp_nw_all.csv (38 TF GPs, gene symbols) is the file used for the paper. Its creation script is
  ../../SuppNote_ablations/regulons/00.0_get_regulons.R: the shipped output of that script
  (gp_curated.csv) is byte-identical to gp_nw_all.csv. A rebuild fetches CollecTRI live and differs
  slightly (see the note at the top of that script). 00_make_gp_file.ipynb drops TF GPs with low expression in the
  six processed datasets, so gpdb_tf.csv keeps 31 of the 38.
* Data: 01_prepare_data_step1.py -> 01_prepare_data_step2.py -> tokenize_cells.py -> reprocess_mnc.py
  (stroma-removed MNC object, re-tokenised; run via submit_cpu.sh). audit_cell_numbers.ipynb counts cells.
* Model: 02_run_tripso.py (run_1_by_study), run_2_by_study/02_run_tripso.py, run_3_by_study/02_run_tripso.py;
  model seeds 0, 2, 3; data split seed 2; Base + Global training, embeddings and zero-vector GP ablation
  (gpAblationEval). Training blocks are commented out as in the original once runs were complete.
  Job scripts: submit_gpu*.sh.
* 03_get_embeddings.py (original run_1_by_study/get_eval.py) only runs a random baseline and is not used
  by any figure panel.
