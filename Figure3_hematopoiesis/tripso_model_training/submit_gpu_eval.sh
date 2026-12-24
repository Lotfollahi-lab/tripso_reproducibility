#!/bin/bash
#BSUB -q gpu-lotfollahi # name of the partition to run job on (options: gpu-normal, gpu-huge, gpu-cellgeni-a100)
#BSUB -gpu 'mode=exclusive_process:num=1' # request for exclusive access to gpu 
#BSUB -G team292 # groupname for billing
#BSUB -o %J_eval.out # output file
#BSUB -e %J_eval.err # error file
#BSUB -M 50G  # RAM memory part 2. Default: 100MB
#BSUB -R 'select[mem>50G] rusage[mem=50G]' # RAM memory part 1. Default: 100MB
#BSUB -n 4 # number of cores

# activate conda environment
source ~/.bashrc
module load  cuda-12.1.1 

source /software/cellgen/team292/mm58/venvs/lightning2/bin/activate
# source /software/cellgen/team292/mm58/venvs/tripso_env/bin/activate

# run main script
# python run_1_by_study/output_global/jakstat_genes/get_gene_importance.py
# python run_2_by_study/output_global/jakstat_genes/get_gene_importance.py
# python run_3_by_study/output_global/jakstat_genes/get_gene_importance.py
# python run_1_by_study/run_gplearner.py
# python run_2_by_study/run_gplearner.py
# python run_3_by_study/run_gplearner.py
python run_2_by_study/output_global/DCA_lymphoid/IKZF1_repeat/generate_gene_embeddings_fn.py
python run_3_by_study/output_global/DCA_lymphoid/IKZF1_repeat/generate_gene_embeddings_fn.py
# python run_3_by_study/output_base/generate_gene_embeddings_fn.py

echo "Finished HSC_eval1"
