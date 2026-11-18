# tripso expects all _id columns to be numerical encodings, so the string guide_id /
# donor_id columns of the tokenized dataset are renamed to *_original (in place).

from datasets import load_from_disk
import os
import shutil

x = load_from_disk('data/processed/input_dataset')

x = x.rename_column('guide_id', 'guide_id_original')
x = x.rename_column('donor_id', 'donor_id_original')

x.save_to_disk('data/processed/input_dataset_corrected')

# delete old version
shutil.rmtree('data/processed/input_dataset')

# now rename correct version
shutil.move('data/processed/input_dataset_corrected', 'data/processed/input_dataset')
