# tripso_reproducibility

Code to reproduce the analyses and figures of the Tripso manuscript.

## Software

Tripso was previously named **gplearner**, and its GP discovery module **GPFinder**.

- Most analyses were run with [gplearner](https://github.com/Lotfollahi-lab/gplearner) at commit `f28237f` (this mainly matters for syntax changes)
- Analyses added during revision use the `main` branch of [tripso](https://github.com/Lotfollahi-lab/tripso).

Scripts in this repository import `tripso`. Older scripts were updated only for the package rename.

Baselines and single-cell foundation models (scFMs) were run in their own environments:
- Spectra, expiMap, MOFA+, cNMF
- AUCell, VIPER, scanpy, ssGSEA, scIB
- Geneformer, scGPT, scFoundation, STATE, Tahoe-X1

Each job script (`submit_*.sh`) shows the command, arguments and resources used for a run.

## Figure map

| Panels | Folder |
|---|---|
| Fig. 2A–E, Supp. Fig. S4, Supp. tables t1, t2 (Perturb-seq) | `Figure2_benchmarking/perturbseq` |
| Fig. 2F–G, Supp. Fig. S5A–D, Supp. table t3 (GP discovery) | `Figure2_benchmarking/gp_discovery` |
| Fig. 2H–J, Supp. tables t4, t5, t14 (CD4 T-cell Perturb-seq) | `Figure2_benchmarking/tcells` |
| Fig. 2K–M, Supp. tables t6–t8, t15, t16 (Tahoe-100M) | `Figure2_benchmarking/tahoe` |
| Fig. 2N–P, Supp. Fig. S5E, Supp. tables t9, t10 (endometrium) | `Figure2_benchmarking/endometrium` |
| Fig. 2 plots and supplementary tables | `Figure2_benchmarking/revision_figures` |
| scGraph metric and scFM GP-embedding wrappers used by several datasets | `Figure2_benchmarking/shared` |
| PROGENy GPs (Supp. table t13) | `Figure2_benchmarking/get_progeny.R` |
| Fig. 3, Supp. Figs. S6–S10 (hematopoiesis) | `Figure3_hematopoiesis` |
| Fig. 4, Supp. Figs. S11–S13 (in vivo–in vitro hematopoiesis) | `Figure4_hematopoiesis_invivo_invitro` |
| Fig. 5 (skin; model training) | `Figure5_GP_discovery_skin/model_training` |
| Supplementary Note, Supp. Figs. S1–S3 (model ablations) | `SuppNote_ablations` |

Panels 2A, 2H, 2K and 2N are schematics. Several folders contain a `readme.txt` or `README.md` with the run order.

## Main entry points

- **Perturb-seq:**
  - Tripso: `perturbseq/tripso_gene_emb/train.py`, run with `job_scripts/submit_freeze_grid.sh geneformer false`. This uses the Geneformer-95M gene embeddings, trainable, with seeds 0–2.
  - Gene-embedding variants (Supp. Fig. S4G): the same script with other embeddings.
  - Fig. 2D: `tripso_gene_emb/gene_f1_weighted`.
- **GP discovery:**
  - Inputs, Base models and GP discovery training: `gp_discovery/tripso_gpfinder` (see its README for the run order).
  - Plots: run with `GPFINDER_REV=REVISIONS_2blocks`.
- **T cells, Tahoe-100M, endometrium:** Tripso training, baselines and evaluation are in each dataset folder. scGraph runners are under `evaluation_metrics/scgraph` (`evaluations/scgraph` for T cells).
- **Hematopoiesis:**
  - Model training: `Figure3_hematopoiesis/tripso_model_training`, used for both Fig. 3 and Fig. 4. Seeds 0, 2, 3.
  - Fig. 4D OT: `Figure4_hematopoiesis_invivo_invitro/erythroid/OT`.
  - Fig. 4F Sinkhorn divergence: `Figure4_hematopoiesis_invivo_invitro/HSC/sinkhorn_divergence`.
- **Skin:** prep, Base model and GP discovery training are in `Figure5_GP_discovery_skin/model_training`.
- **Model ablations:** all run definitions are in `SuppNote_ablations/ablation_zeng/scripts/config.py`, and each panel has a script in `output_plots/`.

## Data

Data, model checkpoints and outputs are not included. File paths in the scripts point to the authors' compute
environment and need to be adapted.

| Data | Source |
|---|---|
| Perturb-seq (Jiang et al.) | Zenodo 10520190 (`Figure2_benchmarking/perturbseq/data_download`) |
| CD4 T-cell Perturb-seq (Zhu et al.) | CZI Virtual Cell Platform (`Figure2_benchmarking/tcells/data/README_download.txt`) |
| Tahoe-100M | Hugging Face Hub |
| Human Endometrial Cell Atlas | reproductivecellatlas.org |
| Model weights | Geneformer, scGPT, scFoundation, STATE, Tahoe-X1 |
| Gene programs | PROGENy, CollecTRI, Cytopus, MSigDB |
