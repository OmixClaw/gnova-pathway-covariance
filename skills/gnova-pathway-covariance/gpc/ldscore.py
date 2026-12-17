"""PLINK reading/writing and LD scores computed exactly as ldsc / GNOVA do (ldscore.py __corSumVarBlocks__).

  - genotypes: missing -> SNP mean; standardised with the population SD (ddof 0); r = X_i'X_j / n
  - unbiased r2: r2 - (1 - r2) / (n - 2)
  - window: SNPs within ld_wind_cm (default 1 cM, |d| > window excluded), visited in chunks of 50 SNPs; the pair set is
    the one ldsc's chunked algorithm visits (window edges rounded to chunk multiples), including each SNP with itself.
Validated against official ldsc --l2 (max |diff| 0.0005, the 3-decimal rounding of ldsc output) and against GNOVA's
own LD scores (max |diff| 7.7e-12) on 1000 Genomes data.

Besides dense annotation LD scores, compute_ld_scores returns LD scores to "units" (disjoint SNP groups, see
gpc.annotate): the LD score of any union of units is the sum of their unit LD scores, which lets thousands of
overlapping gene sets share one LD pass.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

CHUNK = 50
_LUT = np.array([[{0: 0, 1: -9, 2: 1, 3: 2}[(b >> (2 * k)) & 3] for k in range(4)] for b in range(256)], dtype=np.int8)


def read_bim(prefix):
    return pd.read_csv(prefix + ".bim", sep=r"\s+", header=None, names=["CHR", "SNP", "CM", "BP", "A1", "A2"],
                       dtype={"CHR": str, "SNP": str, "A1": str, "A2": str})


def read_bed(prefix, rows=None):
    """int8 genotype matrix (m x n) of PLINK SNP-major .bed: copies of A1... coded 0/1/2, -9 missing.

    rows: optional sorted integer index of SNPs (bim rows) to keep."""
    n = sum(1 for _ in open(prefix + ".fam")); m = sum(1 for _ in open(prefix + ".bim"))
    nb = (n + 3) // 4
    raw = np.fromfile(prefix + ".bed", dtype=np.uint8)
    if not (raw[0] == 0x6C and raw[1] == 0x1B and raw[2] == 0x01):
        raise ValueError(f"{prefix}.bed is not a SNP-major PLINK 1 bed file")
    if len(raw) != 3 + m * nb:
        raise ValueError(f"{prefix}.bed size does not match .bim/.fam ({m} SNPs x {n} samples)")
    raw = raw[3:].reshape(m, nb)
    if rows is not None:
        raw = raw[rows]
    return _LUT[raw].reshape(raw.shape[0], nb * 4)[:, :n]


def write_plink(prefix, G, chrom, snp_ids, cm, bp, a1, a2):
    """Write a PLINK 1 bed/bim/fam from an (m x n) 0/1/2 genotype matrix (-9 = missing). For tests and demos."""
    G = np.asarray(G); m, n = G.shape
    code = np.where(G == -9, 1, np.where(G == 0, 0, np.where(G == 1, 2, 3))).astype(np.uint8)
    pad = (-n) % 4
    code = np.concatenate([code, np.zeros((m, pad), np.uint8)], axis=1).reshape(m, -1, 4)
    by = (code[:, :, 0] | (code[:, :, 1] << 2) | (code[:, :, 2] << 4) | (code[:, :, 3] << 6)).astype(np.uint8)
    with open(prefix + ".bed", "wb") as f:
        f.write(bytes([0x6C, 0x1B, 0x01])); f.write(by.tobytes())
    pd.DataFrame({"c": chrom, "s": snp_ids, "cm": cm, "bp": bp, "a1": a1, "a2": a2}).to_csv(
        prefix + ".bim", sep="\t", header=False, index=False)
    pd.DataFrame({"f": [f"i{i}" for i in range(n)], "i": [f"i{i}" for i in range(n)], "p": 0, "m": 0, "s": 0,
                  "y": -9}).to_csv(prefix + ".fam", sep=" ", header=False, index=False)


def block_lefts(coord, max_dist=1.0):
    """For each SNP, index of the leftmost SNP within max_dist (ldsc getBlockLefts)."""
    j = 0; out = np.zeros(len(coord), dtype=np.int64)
    for i in range(len(coord)):
        while j < len(coord) and abs(coord[j] - coord[i]) > max_dist:
            j += 1
        out[i] = j
    return out


def ldsc_left(block_left, m, c=CHUNK):
    """Leftmost partner visited by ldsc's chunked algorithm for each SNP j (pairs i <= j with i >= left[j])."""
    b = np.nonzero(block_left > 0)[0]
    b = b[0] if len(b) else m
    b0 = min(int(np.ceil(b / c) * c), m)
    bsz = np.ceil((np.arange(m) - block_left) / c) * c
    j = np.arange(m); lB = (j // c) * c
    left = np.zeros(m, dtype=np.int64)
    after = j >= b0
    left[after] = (lB[after] - bsz[lB[after]]).astype(np.int64)
    return np.maximum(left, 0)


def maf_from_genotypes(X8):
    miss = X8 == -9
    mu = np.where(miss, 0, X8).sum(1) / (~miss).sum(1)
    f = mu / 2
    return np.minimum(f, 1 - f)


def compute_ld_scores(X8, cm, dense=None, units=None, ld_wind_cm=1.0, rows=1000):
    """LD scores for one chromosome.

    X8: (m x n) int8 genotypes (read_bed). cm: (m,) genetic positions, sorted. dense: (m x k) annotation matrix or None
    (an all-ones column is always computed first). units: (m,) int unit id per SNP (-1 = none) or None.
    Returns (L (m x (1+k)), unit_ld csr (m x n_units_local) or None, unit_labels (n_units_local,) or None)."""
    m, n = X8.shape
    miss = X8 == -9; has_miss = miss.any(1)
    mu = np.where(miss, 0, X8).sum(1) / (~miss).sum(1)

    def filled(i, j):                                 # float slice with missing set to the SNP mean (memory-safe)
        x = X8[i:j].astype(np.float64)
        return np.where(miss[i:j], mu[i:j, None], x) if has_miss[i:j].any() else x
    sd = np.concatenate([np.sqrt(((filled(i, min(m, i + 5000)) - mu[i:i + 5000, None]) ** 2).mean(1))
                         for i in range(0, m, 5000)])
    sd[sd == 0] = 1

    def Z(i, j):
        return ((filled(i, j) - mu[i:j, None]) / sd[i:j, None]).T
    D = np.ones((m, 1)) if dense is None else np.column_stack([np.ones(m), np.asarray(dense, float)])
    left = ldsc_left(block_lefts(np.asarray(cm, float), ld_wind_cm), m)
    if np.any(np.diff(left) < 0):
        raise ValueError("genetic positions are not sorted")
    right = np.searchsorted(left, np.arange(m), side="right") - 1
    L = np.zeros((m, D.shape[1]))
    if units is not None:
        units = np.asarray(units); labels = np.unique(units[units >= 0]); loc = np.full(m, -1)
        loc[units >= 0] = np.searchsorted(labels, units[units >= 0]); coo = ([], [], [])
    for a in range(0, m, rows):
        b = min(m, a + rows); lo = left[a]; hi = right[b - 1] + 1
        Zw = Z(lo, hi); R = Zw[:, a - lo:b - lo].T @ Zw / n
        R2 = R * R; R2 -= (1 - R2) / (n - 2)
        cols = np.arange(lo, hi)
        R2 *= (cols[None, :] >= left[a:b, None]) & (cols[None, :] <= right[a:b, None])
        L[a:b] = R2 @ D[lo:hi]
        if units is not None:
            u = loc[lo:hi]; keep = u >= 0
            if keep.any():
                uu, inv = np.unique(u[keep], return_inverse=True)
                ind = sp.csr_matrix((np.ones(keep.sum()), (np.flatnonzero(keep), inv)), shape=(hi - lo, len(uu)))
                Sx = np.asarray(ind.T.dot(R2.T).T)
                r, cc = np.nonzero(Sx)
                coo[0].append(r + a); coo[1].append(uu[cc]); coo[2].append(Sx[r, cc])
    if units is None:
        return L, None, None
    if coo[0]:
        r, c, v = (np.concatenate(x) for x in coo)
    else:
        r = c = np.zeros(0, int); v = np.zeros(0)
    U = sp.csr_matrix((v, (r, c)), shape=(m, len(labels))); U.sum_duplicates()
    return L, U, labels
