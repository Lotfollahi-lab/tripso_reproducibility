#!/bin/bash
#BSUB -q inference
#BSUB -gpu 'mode=exclusive_process:num=1' # request for exclusive access to gpu
#BSUB -G s10396
#BSUB -o %J_mnc_cosim.out # output file
#BSUB -e %J_mnc_cosim.err # error file
#BSUB -M 50G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>50G] rusage[mem=50G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# Submit on a cluster that has the `inference` queue (80GB A100s). The 32GB cards on
# the `gpu` / `gpu-basement` queues run out of memory at the default batch_size=128. To
# run this on a 32GB card, swap the headers for `-q gpu` / `-G team292` and pass a
# smaller batch size via gpEval(batch_size=...) in generate_gene_cosim_mnc.py.

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# Only the bfue_mk pass: GP_GATA1/GATA2/TAL1/LMO2/FLI1 over 4_BFU-E/CFU-E + 3_MK,
# 5 GPs x 3 seeds x 3 splits over 8062 cells. The ery_mk, runx1 and irf1 passes are
# run separately (see "Everything" below); all passes write to
# run_*_by_study/output_global/gene_embedding_analysis/.
python generate_gene_cosim_mnc.py all bfue_mk

# Everything (all 4 passes, all 3 seeds):
# python generate_gene_cosim_mnc.py

# To fan bfue_mk out over 3 parallel GPU jobs, submit this script 3 times with one of:
# python generate_gene_cosim_mnc.py run_1 bfue_mk
# python generate_gene_cosim_mnc.py run_2 bfue_mk
# python generate_gene_cosim_mnc.py run_3 bfue_mk

echo "Finished MNC gene cosim"
