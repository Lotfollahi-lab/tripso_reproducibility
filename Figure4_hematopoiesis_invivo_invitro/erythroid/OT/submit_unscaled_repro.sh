#!/bin/bash
#BSUB -q normal
#BSUB -G team292
#BSUB -o %J_ot_unscaled.out
#BSUB -e %J_ot_unscaled.err
#BSUB -M 40G
#BSUB -R 'select[mem>40G] rusage[mem=40G]'
#BSUB -n 4

source ~/.bashrc
module load  cuda-12.1.1

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate

# Centroid-level OT with the unscaled cost: epsilon 1e-3, threshold 1e-9,
# num_cells 500. `--scale_cost None` uses tripso's own unscaled geometry.
python run_mapping_viz.py \
    --epsilon 1e-3 \
    --output_dir "viz_by_cell_type_epsilon_1e-3_n500_unscaled" \
    --threshold 1e-9 \
    --load_train True \
    --num_cells 500 \
    --scale_cost None

echo "Finished unscaled n=500 reproduction"
