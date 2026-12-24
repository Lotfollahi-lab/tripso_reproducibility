"""
Pre-draw the random gene-embedding lookup tables used by the `random` arm of the freeze grid.

Why a pre-drawn table rather than tripso's own random initialisation
--------------------------------------------------------------------
`freeze_word_embeddings` is honoured only on the *pretrained* branch of
`GeneWrapper.__init__` (tripso/Models/gp_model.py:185-214): a `.pt` / `.npy` / geneformer
spec goes through

    nn.Embedding.from_pretrained(emb, padding_idx=0, freeze=freeze_word_embeddings)

while `use_gene_embeddings is None` falls through to a plain
`nn.Embedding(vocab, hidden, padding_idx=0)` that is never frozen -- and the wrapper still
prints "Freeze word embeddings: True". So `--emb_name random --freeze_gene_emb true` cannot
produce a frozen arm without a table on disk; it silently trains the table.

Writing the random table to a `.pt` first routes `random` down the pretrained branch, where
the freeze flag works. Two wanted side effects: the frozen arm's table is stored as float16
(the `.half()` at gp_model.py:206-207, exactly as for frozen geneformer), and the frozen and
trainable arms of a given seed start from the *identical* table, so the comparison isolates
freezing alone.

One table per seed, so the random draw still varies across seeds the way tripso's in-model
init would have. Distribution: N(0, 1) -- PyTorch's own `nn.Embedding` default, i.e. what
tripso's random init does natively. Row 0 is zeroed to match `padding_idx=0`, which
`nn.Embedding` zeroes at init but `from_pretrained` does not.

Usage:
    python scripts/make_random_gene_emb.py                  # seeds 0 1 2, skip existing
    python scripts/make_random_gene_emb.py --seeds 3 4
    python scripts/make_random_gene_emb.py --overwrite
"""

import argparse
import pickle
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).parent.parent.resolve()
OUT_DIR = ROOT_DIR / "gene_embeddings" / "tripso"

# The tokenizer tripso selects for tokenization_input_size=4096 (tripso/__init__.py:11-13).
# Row index of the lookup table == geneformer token id, so the table must have exactly one
# row per vocab entry; len() of this dict is the 20275 hardcoded as tokenization_vocab_size
# in train.py / train_tripso.py.
TOKEN_DICT = Path(
    "/nfs/team361/mm58/RENAMING/tripso/tripso/Utils/geneformer_token_dictionary_may2025.pkl"
)

HIDDEN_SIZE = 512
SEEDS = [0, 1, 2]


def vocab_size() -> int:
    with open(TOKEN_DICT, "rb") as fh:
        tok = pickle.load(fh)
    return len(tok)


def make_table(vocab: int, seed: int) -> torch.Tensor:
    # An explicit generator rather than torch.manual_seed: reproducible regardless of what
    # else has touched the global RNG.
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(vocab, HIDDEN_SIZE, generator=gen, dtype=torch.float32)
    w[0].zero_()  # padding_idx
    return w


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--overwrite", action="store_true",
                   help="Redraw tables that already exist (changes what a re-run trains on).")
    args = p.parse_args()

    vocab = vocab_size()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for seed in args.seeds:
        out = OUT_DIR / f"random_s{seed}.pt"
        if out.exists() and not args.overwrite:
            w = torch.load(out, map_location="cpu")
            print(f"seed {seed}: exists, skipping -> {out} {tuple(w.shape)}")
            continue
        w = make_table(vocab, seed)
        torch.save(w, out)
        print(f"seed {seed}: wrote {out} {tuple(w.shape)} "
              f"std {w[1:].std():.4f} mean_row_norm {w[1:].norm(dim=1).mean():.3f} "
              f"row0_norm {w[0].norm():.1f}")


if __name__ == "__main__":
    main()
