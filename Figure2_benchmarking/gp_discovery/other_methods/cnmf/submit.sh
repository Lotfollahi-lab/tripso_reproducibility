#!/bin/bash
#BSUB -q long
#BSUB -o %J_cnmf.out # output file
#BSUB -e %J_cnmf.err # error file
#BSUB -M 64G  # RAM memory part 2
#BSUB -R 'select[mem>64G] rusage[mem=64G] span[hosts=1]' # RAM memory part 1
#BSUB -n 16 # number of cores (NMF replicates use BLAS threads)

# activate environment
source ~/.bashrc
newgrp team292
source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# let the linear-algebra backend use all requested cores
export OMP_NUM_THREADS=${LSB_DJOB_NUMPROC:-16}
export MKL_NUM_THREADS=${LSB_DJOB_NUMPROC:-16}
export OPENBLAS_NUM_THREADS=${LSB_DJOB_NUMPROC:-16}

cd tripso_reproducibility/05_gpfinder/REVISIONS_additional_methods/cnmf

# run all 6 combinations: 2 configs (recover TGFb / TNFa) x 3 seeds
for holdout in TGFb TNFa; do
    for seed in 0 1 2; do
        echo "=== recover=${holdout} seed=${seed} ==="
        python run_cnmf.py --holdout "${holdout}" --seed "${seed}"
    done
done

echo "Finished cNMF"
