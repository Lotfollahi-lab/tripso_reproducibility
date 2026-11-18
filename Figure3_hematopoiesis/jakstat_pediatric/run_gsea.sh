source /software/cellgen/team292/mm58/venvs/venvs/spectra_env/bin/activate

# python run_gsea.py gene_attention_clusters_auto.csv \
#   --out_csv gp_enrichment_results.csv \
#   --out_fig gp_enrichment.png \
#   --top 10 --min_q 0.05 --organism human 

python run_gsea.py gene_attention_clusters_20.csv \
  --out_csv gp_enrichment_results_k20.csv \
  --out_fig gp_enrichment_k20.png \
  --top 10 --min_q 0.05 --organism human 

