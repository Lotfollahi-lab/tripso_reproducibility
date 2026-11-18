library(decoupleR)
library(tidyverse)

regulon_df <- decoupleR::get_collectri(organism='human', split_complexes=FALSE)

ra_tf <- c('RXRA', 'RXRB', 'RXRG',
           'RARB', 'RARG', 'RARA', 'PPARD',
           'RARA', 'RARB', 'RARG'	
          )

# Create reg_df by filtering rows where source is in the genes vector
reg_df <- regulon_df %>%
  filter(source %in% ra_tf)

length(unique(reg_df$source))

# Create summary_df by summarizing the number of unique targets per source
summary_df <- reg_df %>%
  group_by(source) %>%
  summarize(unique_targets = n_distinct(target))

print(summary_df %>%
        filter(unique_targets > 20),
      n = length(summary_df$source)
)

write_csv(reg_df, 'ra_tf.csv')


ar_tf <- c('AR')

# Create reg_df by filtering rows where source is in the genes vector
reg_df <- regulon_df %>%
  filter(source %in% ar_tf)

length(unique(reg_df$source))

# Create summary_df by summarizing the number of unique targets per source
summary_df <- reg_df %>%
  group_by(source) %>%
  summarize(unique_targets = n_distinct(target))

print(summary_df %>%
        filter(unique_targets > 20),
      n = length(summary_df$source)
)

write_csv(reg_df, 'androgen_receptor_tf.csv')
