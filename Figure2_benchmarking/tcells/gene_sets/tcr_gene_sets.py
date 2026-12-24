"""Loader for the curated TCR-activation perturbation gene sets.

The one import surface both benchmarks use, so the linear-probing panel and the scGraph
panel can never drift apart on which perturbations they score.

The CSVs are produced by ``build_gene_sets.py`` in this directory; see ``README.md`` for
provenance and ``EXCLUDED_GENES.txt`` for why some curated genes are absent.

Named ``tcr_gene_sets`` rather than ``gene_sets`` so that ``import`` cannot resolve to the
containing directory as an implicit namespace package.

Usage:
    import sys; sys.path.insert(0, '<repo>/Figure2_benchmarking/tcells/gene_sets')
    from tcr_gene_sets import GENE_SET_NAMES, load_gene_set
    genes = load_gene_set('tcr_paper_top5')
"""

import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# Ordered strongest-first, which is also the order the CSVs are written in.
GENE_SET_NAMES = ('tcr_paper_all', 'tcr_paper_top10', 'tcr_paper_top5')

# Sentinel meaning "use the default 47-gene biorxiv whitelist from run_scgraph_zhu.py".
# Selecting it keeps the default code paths and output locations.
LEGACY_SET = 'scgraph'

CHOICES = (LEGACY_SET,) + GENE_SET_NAMES

_cache = {}


def gene_set_path(name):
    return os.path.join(HERE, f'{name}.csv')


def load_gene_set(name):
    """Ordered gene symbols for one set. Raises if the set is unknown or unbuilt."""
    if name not in GENE_SET_NAMES:
        raise KeyError(f'unknown gene set {name!r}; have {list(GENE_SET_NAMES)}')
    if name in _cache:
        return list(_cache[name])

    path = gene_set_path(name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'{path} does not exist. Build the gene sets first:\n'
            f'    python {os.path.join(HERE, "build_gene_sets.py")}')

    genes = pd.read_csv(path)['gene'].astype(str).tolist()
    if not genes:
        raise RuntimeError(f'{path} is empty')
    if len(set(genes)) != len(genes):
        raise RuntimeError(f'{path} contains duplicate genes')
    _cache[name] = genes
    return list(genes)


def load_gene_set_table(name):
    """The full CSV for one set: gene, category, rank, DE metrics, cell counts."""
    if name not in GENE_SET_NAMES:
        raise KeyError(f'unknown gene set {name!r}; have {list(GENE_SET_NAMES)}')
    return pd.read_csv(gene_set_path(name))


def describe(name):
    """One-line summary for logs."""
    genes = load_gene_set(name)
    return f'{name}: {len(genes)} genes ({", ".join(genes[:10])}' \
           f'{", ..." if len(genes) > 10 else ""})'
