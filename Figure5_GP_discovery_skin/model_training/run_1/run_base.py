import tripso
import os
import pandas as pd

# Directory paths for loading/saving 
root_dir = 'tripso_reproducibility/05_gpfinder/skin/run_1'
data_dir = 'tripso_reproducibility/05_gpfinder/skin/data/processed/input_dataset'

output_dir = os.path.join(root_dir, "output_base") 
gpdb_path = os.path.join(root_dir, '../gpdb_progeny_200.csv')


# define list of genes to use    
all_genes = pd.read_csv(os.path.join(root_dir, '../genes_to_keep.csv'))['genes_to_keep'].tolist()

# define model training arguments
tissue = "skin"
model_type = "Base"
n_heads = 8
n_blocks = 2
weight_decay = 1e-4
mgm = 0.25
n_epochs = 20 
batch_size = 32 
lr_scheduler = 'ReduceLROnPlateau'
lr = 1e-4


########################################################
# Base model
########################################################

# Configuration from the provided config file
config_dict = {
    'hidden_size' : 512,
    'num_hidden_layers' : 2,
    'num_attention_heads' : 8,
    'tokenization_input_size' : 4096,
    'mlm_masking_prob' : 0.25,
    'use_pos_emb' : 'sin_cos',
    'use_l2_norm' : False,
    'tokenization_vocab_size': 20275,
    'torch_dtype' : 'bf16',
    'use_flash' : True,
    'max_seq_len': len(all_genes),
}

# train model
tripso.train(
    dataset_path=data_dir,
    gpdb_path=gpdb_path,
    output_dir=output_dir,
    batch_size=batch_size,
    mgm=mgm,
    tissue=tissue,
    model_type=model_type,
    n_heads=n_heads,
    n_epochs=n_epochs,
    use_flash = True,
    n_blocks = n_blocks,
    weight_decay = weight_decay,
    lr_scheduler = lr_scheduler,
    precision = 'bf16-mixed',
    fm_encoder_pkg = 'from_scratch',
    bert_config = config_dict,
    lr = lr,
    use_l2_norm = False,
    seed = 0, 
    data_seed = 0,
    all_genes = all_genes,
    gp_latent_size = 256,
    use_gene_embeddings = 'gf-12L-95M-i4096',
    condition_on_length = False,
    use_pos_emb = 'sin_cos',  
    warmup = 10,    
    init_sparsity = 0,
    accumulate_grad_batches = 4,
)
