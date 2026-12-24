module load cellgen/conda
conda activate conda_tf

module load ISG/R/4.4.0
export LD_LIBRARY_PATH=/software/isg/languages/R/4.4.0/exec/lib/R/lib:$LD_LIBRARY_PATH
export R_LIBS_USER=/nfs/users/nfs_m/mm58/R/x86_64-pc-linux-gnu-library/4.4

Rscript convert_sakurai.R