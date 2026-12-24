#!/bin/bash
#BSUB -q inference
#BSUB -gpu 'mode=exclusive_process:num=1' # request for exclusive access to gpu
#BSUB -G s10396
#BSUB -o %J_cosim_hoxa9.out # output file
#BSUB -e %J_cosim_hoxa9.err # error file
#BSUB -M 50G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>50G] rusage[mem=50G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

cd tripso_reproducibility/04.6_HSC_revisions

# GP_HOXA9 only, all 3 seeds x {cd34 in_vivo, sakurai in_vitro}
# (~3 min per seed, so no need to fan out over seeds here)
python generate_gene_cosim.py all GP_HOXA9

echo "Finished HSC gene cosim GP_HOXA9"
