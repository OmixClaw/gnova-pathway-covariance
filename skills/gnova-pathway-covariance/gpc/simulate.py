"""Synthetic data for tests and the demo (no real individuals).

Haplotypes follow a copying Markov chain along each chromosome, which gives local LD that decays with distance.
Two GWAS are run on separate simulated samples (no overlap). SNP effects are independent between traits everywhere,
except in the SNPs of one planted gene set, where they are correlated (effect correlation `planted_r`).
The LD reference panel is a third, independent sample, as in practice.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .ldscore import write_plink


def _haplotypes(rng, n, freq, stay):
    m = len(freq); H = np.empty((n, m), np.int8)
    H[:, 0] = rng.random(n) < freq[0]
    for j in range(1, m):
        fresh = rng.random(n) < freq[j]
        copy = rng.random(n) < stay[j]
        H[:, j] = np.where(copy, H[:, j - 1], fresh)
    return H


def _genotypes(rng, n, freq, stay):
    return (_haplotypes(rng, n, freq, stay) + _haplotypes(rng, n, freq, stay)).astype(np.int8)


def simulate(out, seed=1, n_chr=2, m_per_chr=2000, n_ref=300, n_gwas=(4000, 4000), n_genes_per_chr=80,
             n_sets=30, h2=(0.5, 0.5), planted_r=0.9, planted_share=0.5):
    """Write ref_chr{c}.bed/bim/fam, sumstats.tsv.gz, genes.loc, sets.gmt, ld_blocks.tsv, truth.json into out."""
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    snps, refG, gw = [], [], [[], []]
    freqs, stays = [], []
    for c in range(1, n_chr + 1):
        bp = np.sort(rng.choice(np.arange(10_000, 10_000 + m_per_chr * 1000), m_per_chr, replace=False))
        freq = rng.uniform(0.08, 0.5, m_per_chr); stay = np.r_[0, 1 - np.exp(-np.diff(bp) / 8000.0)] * 0.98
        freqs.append(freq); stays.append(stay)
        snps.append(pd.DataFrame({"SNP": [f"rs{c}_{i}" for i in range(m_per_chr)], "CHR": c, "BP": bp,
                                  "CM": bp / 1e6 * 3.0, "A1": "A", "A2": "G"}))
    snps = pd.concat(snps, ignore_index=True); m = len(snps)
    # genes and gene sets
    genes = []
    for c in range(1, n_chr + 1):
        s = snps[snps.CHR == c]; lo, hi = s.BP.min(), s.BP.max()
        st = np.sort(rng.integers(lo, hi - 30_000, n_genes_per_chr)); ln = rng.integers(3_000, 30_000, n_genes_per_chr)
        for i, (a, l) in enumerate(zip(st, ln)):
            genes.append((f"{c}{i:04d}", c, int(a), int(a + l), "+", f"G{c}_{i}"))
    genes = pd.DataFrame(genes, columns=["GENE", "CHR", "START", "STOP", "STRAND", "SYMBOL"])
    sets = {}
    for k in range(n_sets):
        size = int(rng.integers(15, 30)); sets[f"SET_{k:02d}"] = list(rng.choice(genes.GENE, size, replace=False))
    planted = "SET_00"
    # SNPs in the planted set (gene +/- 10 kb)
    inset = np.zeros(m, bool)
    for g in genes[genes.GENE.isin(sets[planted])].itertuples():
        inset |= (snps.CHR.values == g.CHR) & (snps.BP.values >= g.START - 10_000) & (snps.BP.values <= g.STOP + 10_000)
    # effects: per-SNP variance so that the planted set carries planted_share of each trait's h2
    b = rng.standard_normal((m, 2))
    cor = rng.standard_normal(m)
    b[inset, 0] = cor[inset]
    b[inset, 1] = planted_r * cor[inset] + np.sqrt(1 - planted_r ** 2) * rng.standard_normal(inset.sum())
    for t in range(2):
        v_in = planted_share * h2[t] / inset.sum(); v_out = (1 - planted_share) * h2[t] / (~inset).sum()
        b[:, t] *= np.sqrt(np.where(inset, v_in, v_out))
    # reference panel and GWAS samples (chromosome by chromosome; genotype variance-standardised)
    Z = np.zeros((m, 2)); offs = 0
    gws = [np.zeros(n) for n in n_gwas]                       # genetic values per GWAS sample
    stds = {}
    for ci, c in enumerate(range(1, n_chr + 1)):
        sel = np.arange(offs, offs + m_per_chr)
        R = _genotypes(rng, n_ref, freqs[ci], stays[ci])
        write_plink(str(out / f"ref_chr{c}"), R.T, c, snps.SNP.values[sel], snps.CM.values[sel], snps.BP.values[sel],
                    snps.A1.values[sel], snps.A2.values[sel])
        for t, n in enumerate(n_gwas):
            X = _genotypes(rng, n, freqs[ci], stays[ci]).astype(np.float32)
            X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
            stds[(t, c)] = X
            gws[t] += X @ b[sel, t]
        offs += m_per_chr
    for t, n in enumerate(n_gwas):
        y = gws[t] + rng.standard_normal(n) * np.sqrt(max(1e-6, 1 - h2[t]))
        y = (y - y.mean()) / y.std()
        offs = 0
        for c in range(1, n_chr + 1):
            X = stds[(t, c)]; r = X.T @ y / n
            Z[offs:offs + m_per_chr, t] = r * np.sqrt(n - 2) / np.sqrt(np.maximum(1 - r ** 2, 1e-12))
            offs += m_per_chr
    snps.assign(Z1=Z[:, 0], Z2=Z[:, 1])[["SNP", "CHR", "BP", "A1", "A2", "Z1", "Z2"]].to_csv(
        out / "sumstats.tsv.gz", sep="\t", index=False, float_format="%.6g")
    genes.to_csv(out / "genes.loc", sep="\t", header=False, index=False)
    with open(out / "sets.gmt", "w") as f:
        for k, v in sets.items():
            f.write(k + "\tsimulated\t" + "\t".join(v) + "\n")
    blocks = []
    for c in range(1, n_chr + 1):
        s = snps[snps.CHR == c]; edges = np.linspace(s.BP.min(), s.BP.max() + 1, 21).astype(int)
        blocks += [(c, edges[i], edges[i + 1] - 1) for i in range(20)]
    pd.DataFrame(blocks, columns=["CHR", "START", "STOP"]).assign(LOC=lambda d: np.arange(len(d)) + 1).to_csv(
        out / "ld_blocks.tsv", sep="\t", index=False)
    truth = {"planted_set": planted, "planted_effect_correlation": planted_r, "planted_share_of_h2": planted_share,
             "planted_snps": int(inset.sum()), "N1": n_gwas[0], "N2": n_gwas[1], "h2": list(h2), "seed": seed}
    (out / "truth.json").write_text(json.dumps(truth, indent=1))
    return truth
