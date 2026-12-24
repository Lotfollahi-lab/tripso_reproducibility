#!/bin/bash

# Redirect all output to extract_score_output.txt
exec > extract_score_output.txt 2>&1

base_path="tripso_reproducibility/05_gpfinder/spectra_repeat"

for gp in TNFa TGFb; do
    # Convert to lowercase for folder name
    gp_lower=$(echo "$gp" | tr '[:upper:]' '[:lower:]')
    
    for seed in 0 1 2; do
        output_folder="${base_path}/recover_${gp_lower}/seed_${seed}"
        
        echo "Processing GP: $gp, Seed: $seed"
        echo "Output folder: $output_folder"
        
        # Try to run the script, continue if it fails
        python extract_scores.py "$gp" "$seed" "$output_folder" || {
            echo "Failed for GP: $gp, Seed: $seed"
            continue
        }
        
        echo "Successfully processed GP: $gp, Seed: $seed"
        echo "---"
    done
done

echo "All processing complete!"