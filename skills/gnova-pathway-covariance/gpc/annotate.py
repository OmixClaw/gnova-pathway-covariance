"""Gene-set SNP annotations through disjoint "units".

Each SNP is assigned to the unit = the unique combination of genes whose window (gene body +/- pad) covers it, or -1
if none. Units are disjoint, so for any gene set P the binary SNP annotation is
    a_P(s) = 1[ genes(unit(s)) intersect P is non-empty ]
and the LD score of P is the sum of its units' LD scores. Gene sets may overlap freely; nothing is made exclusive.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp


def read_gene_loc(path):
    """MAGMA-style gene location file: ID CHR START STOP [STRAND [SYMBOL]] (whitespace separated, no header)."""
    g = pd.read_csv(path, sep=r"\s+", header=None, dtype=str)
    g = g.iloc[:, :6] if g.shape[1] >= 6 else g
    cols = ["GENE", "CHR", "START", "STOP", "STRAND", "SYMBOL"][:g.shape[1]]
    g.columns = cols
    g["START"] = g.START.astype(int); g["STOP"] = g.STOP.astype(int)
    return g


def read_gmt(path):
    """GMT gene sets -> dict name -> list of gene IDs (tab separated: name, description, genes...)."""
    out = {}
    with open(path) as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                out[p[0]] = [x for x in p[2:] if x]
    return out


def build_units(chrom, bp, genes, pad, seed=20261217):
    """Assign SNPs to gene-combination units.

    chrom, bp: per-SNP arrays (sorted by chrom then bp within each chromosome). genes: DataFrame from read_gene_loc.
    Returns unit (int per SNP, -1 none), unit_genes (list of arrays of gene row indices, one per unit)."""
    chrom = np.asarray(chrom).astype(str); bp = np.asarray(bp)
    gchr = genes.CHR.astype(str).values
    rng = np.random.default_rng(seed)
    gkey = rng.integers(1, 2 ** 63 - 1, size=len(genes), dtype=np.uint64)
    unit = np.full(len(bp), -1, dtype=np.int64); unit_genes = []; nxt = 0
    for c in pd.unique(chrom):
        sel = np.flatnonzero(chrom == c); pos = bp[sel]
        if np.any(np.diff(pos) < 0):
            raise ValueError(f"SNPs on chromosome {c} are not sorted by position")
        gi_all = np.flatnonzero(gchr == c)
        if not len(gi_all):
            continue
        lo = np.searchsorted(pos, genes.START.values[gi_all] - pad, "left")
        hi = np.searchsorted(pos, genes.STOP.values[gi_all] + pad, "right")
        h = np.zeros(len(pos) + 1, dtype=np.uint64); cnt = np.zeros(len(pos) + 1, dtype=np.int64)
        with np.errstate(over="ignore"):                                   # uint64 wrap-around sums are exact
            for a, b, key in zip(lo, hi, gkey[gi_all]):
                if b > a:
                    h[a] += key; h[b] -= key; cnt[a] += 1; cnt[b] -= 1
            h = np.cumsum(h)[:-1]
        cnt = np.cumsum(cnt)[:-1]
        cov = cnt > 0
        if not cov.any():
            continue
        uh, inv = np.unique(h[cov], return_inverse=True)
        unit[sel[cov]] = nxt + inv
        rep = np.flatnonzero(cov)[np.unique(inv, return_index=True)[1]]
        for r in rep:
            unit_genes.append(gi_all[(lo <= r) & (hi > r)])
        nxt += len(uh)
    return unit, unit_genes


def membership(unit_genes, genes, gene_sets, id_column="GENE"):
    """Sparse (n_units x n_sets) 0/1 membership, plus a table of gene counts per set.

    gene_sets: dict name -> gene IDs, matched to genes[id_column]."""
    gidx = {g: i for i, g in enumerate(genes[id_column].astype(str))}
    names = list(gene_sets)
    rows, cols, n_in = [], [], []
    for k, nm in enumerate(names):
        ids = [gidx[g] for g in dict.fromkeys(map(str, gene_sets[nm])) if g in gidx]
        n_in.append(len(ids)); rows += ids; cols += [k] * len(ids)
    PG = sp.csr_matrix((np.ones(len(rows)), (cols, rows)), shape=(len(names), len(genes)))
    gu_r = np.concatenate([g for g in unit_genes]) if unit_genes else np.zeros(0, int)
    gu_c = np.concatenate([np.full(len(g), u) for u, g in enumerate(unit_genes)]) if unit_genes else np.zeros(0, int)
    GU = sp.csr_matrix((np.ones(len(gu_r)), (gu_r, gu_c)), shape=(len(genes), len(unit_genes)))
    M = (PG @ GU).T.tocsr(); M.data[:] = 1
    info = pd.DataFrame({"gene_set": names, "n_genes_in_set": [len(gene_sets[n]) for n in names],
                         "n_genes_in_universe": n_in})
    return M, info


def set_mask(unit, M, k):
    """Per-SNP boolean annotation of gene set k (used for per-SNP validation and LOBO)."""
    m = np.asarray(M[:, k].todense()).ravel() > 0
    a = np.zeros(len(unit), bool); a[unit >= 0] = m[unit[unit >= 0]]
    return a
