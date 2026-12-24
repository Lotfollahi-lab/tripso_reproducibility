Marson CD4+ T-cell Perturb-seq (Zhu/Dann/Marson 2025) — download notes
=====================================================================

Source (public S3, no credentials needed):
    s3://genome-scale-tcell-perturb-seq/marson2025_data/

CZI Virtual Cells Platform:
    https://virtualcellmodels.cziscience.com/dataset/genome-scale-tcell-perturb-seq
Companion repo:
    https://github.com/emdann/GWT_perturbseq_analysis_2025

Cell-level files (one per donor x condition, raw UMI counts):
    D1_Rest.assigned_guide.h5ad         ~142 GB
    D1_Stim8hr.assigned_guide.h5ad      ~155 GB
    D1_Stim48hr.assigned_guide.h5ad     ~156 GB
    D2_Rest.assigned_guide.h5ad         ~141 GB
    D2_Stim8hr.assigned_guide.h5ad      ~173 GB
    D2_Stim48hr.assigned_guide.h5ad     ~138 GB
    D3_Rest.assigned_guide.h5ad         ~138 GB
    D3_Stim8hr.assigned_guide.h5ad      ~143 GB
    D3_Stim48hr.assigned_guide.h5ad     ~138 GB
    D4_Rest.assigned_guide.h5ad         ~119 GB
    D4_Stim8hr.assigned_guide.h5ad      ~135 GB
    D4_Stim48hr.assigned_guide.h5ad     ~159 GB
                                        ---------
                            TOTAL       ~1.7 TB  (all 12 files)

List the bucket to confirm names/sizes:
    aws s3 ls --no-sign-request s3://genome-scale-tcell-perturb-seq/marson2025_data/

Download a single file:
    aws s3 cp --no-sign-request \
        s3://genome-scale-tcell-perturb-seq/marson2025_data/D1_Rest.assigned_guide.h5ad \
        ./D1_Rest.assigned_guide.h5ad


Recommended: download-and-filter loop (peak disk ~= ONE raw file)
-----------------------------------------------------------------
Do NOT stage all 1.7 TB at once. After filtering (single guide + not low_quality) each
raw file collapses to a small subset, so we can download one file, filter it, keep only
the tiny filtered part, delete the raw, and move on. Peak disk stays ~= one raw file
(~170 GB) plus the accumulating filtered parts (orders of magnitude smaller).

    cd Figure2_benchmarking/tcells
    # activate the tripso_env_2026 environment
    BUCKET=s3://genome-scale-tcell-perturb-seq/marson2025_data
    for f in D1_Rest D1_Stim8hr D1_Stim48hr \
             D2_Rest D2_Stim8hr D2_Stim48hr \
             D3_Rest D3_Stim8hr D3_Stim48hr \
             D4_Rest D4_Stim8hr D4_Stim48hr ; do
        aws s3 cp --no-sign-request "$BUCKET/${f}.assigned_guide.h5ad" "data/${f}.assigned_guide.h5ad"
        python 00_preprocessing.py --file "data/${f}.assigned_guide.h5ad"   # -> data/filtered_parts/${f}.filtered.h5ad
        rm -f "data/${f}.assigned_guide.h5ad"                                # reclaim disk
    done
    python 00_preprocessing.py --concat-only    # -> data/zhu_tcells_filtered.h5ad

job_scripts/submit_download_filter.sh runs this loop as an LSF job array for the 8 files
the pipeline uses (4 donors x {Rest, Stim8hr}; Stim48hr is not used), followed by the
concat job.

If instead all raw files can be staged at once, plain `python 00_preprocessing.py`
processes every data/D*_*.assigned_guide.h5ad and concatenates in one go. The pipeline
works on any subset of the 12 files that are present in data/.
