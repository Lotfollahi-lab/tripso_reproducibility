# Skin GP discovery (run_1_fixed)

GP discovery (GPFinder) on the skin Xenium 5K data: the progeny_200 Base model in
`../run_1/output_base` is extended with a `xenium5k` discovery block, trained, and then used to
export CLS-to-gene attention for the train/val/test splits.

## Settings the GP-discovery run enforces
- **Base checkpoint:** the Base model's final checkpoint, `run_1/output_base/checkpoints/last.ckpt`
  (epoch 19).
- **2 blocks:** `n_blocks=2` and `use_flash=True` are passed, matching the Base, so every progeny
  encoder keeps both Base blocks.
- **Trained discovery block:** the 14 progeny encoders (`encoder.0`–`13`) are copied from the Base and
  frozen; the xenium5k discovery encoder (`encoder.14`) is trained.
- Reconstruction loss, finetune, weighted sampler by `Patient_status`, seed 0, data_seed 0, 5 epochs,
  lr 1e-4, 128 cells per optimizer step (2 GPUs × batch 8 × accumulate 8).

## Files
| file | what |
|---|---|
| `00_run_gpfinder.py` | GPFinder training: Base `last.ckpt`, `n_blocks=2`, `use_flash=True`, 2 GPUs × 8 × accumulate 8. Writes `output_gpfinder/`; refuses to start if `output_gpfinder/checkpoints` already exists |
| `check_ckpt_blocks.py` | verifies the trained checkpoint: the Base `last.ckpt` was loaded at epoch 19 with the expected GP sizes, `last.ckpt` is at the final epoch, `encoder.0`–`13` are bit-identical 2-block copies of the Base, and `encoder.14` has 2 blocks and was trained |
| `01_run_eval_attention.py` | xenium5k attention for one split (`--split train/val/test`) → `output_gpfinder/attention/xenium5k_attention_{split}_set.h5ad`. Refuses to run if `last.ckpt` is missing, if a `last-v*.ckpt` sits next to it, or if the checkpoint is not 2-block |
| `submit_gpfinder_tiger.sh` | LSF submission (run from a tiger22 head node): `smoke`, then train → `check_ckpt_blocks.py` → `CHECKS_PASSED` → eval train/val/test |

## How to run
From a tiger22 head node:

```bash
bash submit_gpfinder_tiger.sh smoke   # check the environment on a GPU node
bash submit_gpfinder_tiger.sh         # train (2 GPUs), check, then eval train/val/test (1 GPU each)
```

- The training job runs `00_run_gpfinder.py`, then `check_ckpt_blocks.py`; only if the check passes is
  `output_gpfinder/CHECKS_PASSED` written. The eval jobs wait for training to end and refuse to start
  without `CHECKS_PASSED`.
- wandb runs offline (`WANDB_MODE=offline`). In that mode the training script exits 1 after
  `trainer.fit`, because writing `training_metrics.csv` looks the run up through the wandb API. The
  check runs regardless and itself verifies that `last.ckpt` is at the final epoch.
  `training_metrics.csv` can be produced afterwards with `wandb sync` on the offline run in
  `output_gpfinder/wandb_logs/`.
- Eval jobs only (no dependency on training): `EVAL_ONLY=1 bash submit_gpfinder_tiger.sh`.
- The same evals on farm22 `-q gpu` (from a farm22 host; `gmem=40G` keeps them off V100s):
  ```bash
  EVAL_ONLY=1 GROUP=team361 EVAL_QUEUE=gpu EVAL_GPU="mode=exclusive_process:num=1:gmem=40G" TAG=farm22 bash submit_gpfinder_tiger.sh
  ```
  Both sets may be pending at once: `01_run_eval_attention.py` claims each split with an atomic
  `mkdir` of `output_gpfinder/attention/.claim_{split}`, and a duplicate that starts later exits 0
  without running.
- Training on the lab reservation (A100 80GB, training-normal):
  `TRAIN_QUEUE=training-normal RESERVATION=lotfollahi-training-normal bash submit_gpfinder_tiger.sh`
