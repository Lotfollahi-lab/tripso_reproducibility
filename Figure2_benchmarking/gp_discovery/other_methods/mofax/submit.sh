#!/bin/bash
#BSUB -q long
#BSUB -o %J_mofa.out # output file
#BSUB -e %J_mofa.err # error file
#BSUB -M 164G  # RAM memory part 2
#BSUB -R 'select[mem>164G] rusage[mem=164G] span[hosts=1]' # RAM memory part 1
#BSUB -n 8 # number of cores

# activate environment
source ~/.bashrc
newgrp team292
source /software/cellgen/team292/mm58/venvs/mofa_env/bin/activate

# let the linear-algebra backend use the requested cores
export OMP_NUM_THREADS=${LSB_DJOB_NUMPROC:-8}
export MKL_NUM_THREADS=${LSB_DJOB_NUMPROC:-8}
export OPENBLAS_NUM_THREADS=${LSB_DJOB_NUMPROC:-8}

cd tripso_reproducibility/05_gpfinder/REVISIONS_additional_methods/mofax

# run all 6 combinations: 2 configs (recover TGFb / TNFa) x 3 seeds
for holdout in TGFb TNFa; do
    for seed in 0 1 2; do
        echo "=== recover=${holdout} seed=${seed} ==="
        python run_mofa.py --holdout "${holdout}" --seed "${seed}"
    done
done

echo "Finished MOFA+"
