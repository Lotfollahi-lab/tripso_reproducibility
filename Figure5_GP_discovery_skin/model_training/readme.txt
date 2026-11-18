Model training for Fig. 5 (original folder 05_gpfinder/skin). Downstream GP derivation, novelty,
dominance/specificity and spatial analyses are not included yet.
* GPs: gpdb_progeny_200.csv (PROGENy, see ../../Figure2_benchmarking/get_progeny.R);
  make_gpdb_with_xenium.ipynb -> gpdb_with_xenium.csv (adds the Xenium Prime 5K panel as GP "xenium5k").
* Data: run_prepare_and_tokenize.py (submit_cpu.sh); genes = PROGENy GP genes + Xenium 5K panel.
* Base model: run_1/run_base.py (submit_gpu.sh); PROGENy GPs, 20 epochs, seed 0.
* GP discovery: run_1_fixed/ (see its README.md). Starts from the Base model's final checkpoint
  (last.ckpt), passes n_blocks=2 / use_flash=True, and trains the xenium5k discovery block:
     bash run_1_fixed/submit_gpfinder_tiger.sh smoke ; bash run_1_fixed/submit_gpfinder_tiger.sh
  then 01_run_eval_attention.py exports CLS-to-gene attention for train/val/test.
  check_ckpt_blocks.py verifies the checkpoint (2 blocks, epoch-19 Base, trained discovery block).
  The checkpoint-loading and GP-unfreezing fixes this run depends on are in the main branch of tripso.
* Not included yet: retraining runs for Supp. S14A (condition-balanced), S14C (AD subsampling) and S16
  (full transcriptome), which are kept by other authors.
