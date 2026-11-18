library(tidyverse)

gs <- read_rds('../resources/Pathway_genelist.rds')

# Function to pad lists
pad_list <- function(l, max_length) {
  `length<-`(l, max_length)
}

# Find the maximum length
max_length <- max(sapply(gs, length))

# Pad each sublist
padded_lists <- lapply(gs, pad_list, max_length = max_length)

# Create the dataframe
df <- as.data.frame(padded_lists)

# Loop through each pair of columns
for (i in 1:(ncol(df) - 1)) {
  for (j in (i + 1):ncol(df)) {
    # Get the unique non-NA values from both columns
    values_i <- unique(df[[i]][!is.na(df[[i]])])
    values_j <- unique(df[[j]][!is.na(df[[j]])])
    
    # Calculate the intersection of these values
    shared_values <- intersect(values_i, values_j)
    
    # Print the column names and the number of shared values
    cat(sprintf("Columns '%s' and '%s' share %d values.\n",
                names(df)[i], names(df)[j], length(shared_values)))
  }
}

# write_csv(df, '../resources/Pathway_genelists.csv')
write_csv(df, 'tripso_reproducibility/05_gpfinder/benchmark_repeat/Jiang_Pathway_full_genelists.csv')

    

# Pathway exclusive gene lists --------------------------------------------


gs <- read_rds('../resources/Pathway_Exclusive_genelist.rds')

# Function to pad lists
pad_list <- function(l, max_length) {
  `length<-`(l, max_length)
}

# Find the maximum length
max_length <- max(sapply(gs, length))

# Pad each sublist
padded_lists <- lapply(gs, pad_list, max_length = max_length)

# Create the dataframe
df <- as.data.frame(padded_lists)

# write_csv(df, '/lustre/scratch126/cellgen/team292/mm58/geneformer_endometrium/gplearner_reproducibility/N_perturbseq/Jiang_Pathway_exclusive_genelists.csv')
write_csv(df, 'tripso_reproducibility/05_gpfinder/benchmark_repeat/Jiang_Pathway_exclusive_genelists.csv')


names(df)
