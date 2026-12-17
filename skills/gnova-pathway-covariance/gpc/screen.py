"""Gene-set screen: every gene set is fitted in its own GNOVA model {background} + {set} ('fixed' mode).

Sufficient statistics are aggregated per unit, so each set costs O(units in the set) instead of a pass over all SNPs.
This reproduces the per-SNP computation exactly, except that GNOVA clips negative per-SNP LD scores of an annotation
at 0; validate_against_snp_level() measures that difference (|dz| <= ~1e-5 in practice).

Circular-shift null: Zy is rotated along the genome by a random offset (5-95% of the SNPs). This keeps each trait's
LD-induced correlation, heritability and the gene-set overlap structure, and removes true cross-trait covariance.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import core


class Screen:
    """Precomputed state for one analysis (one SNP set, one background model, one window)."""

    def __init__(self, zx, zy, N1, N2, Lall, background, unit, unit_ld, M, nblock=200):
        """zx, zy: Z scores (n,); Lall: all-SNP LD score (n,); background: list of (name, mask (n,), LD (n,)) with BASE
        first; unit: (n,) unit id (-1 none); unit_ld: csr (n x U) unit LD scores; M: csr (U x S) membership."""
        self.zx, self.zy, self.N1, self.N2 = np.asarray(zx, float), np.asarray(zy, float), N1, N2
        n = len(self.zx); self.n = n; self.Lall = Lall
        self.names = [b[0] for b in background]
        self.AB = np.column_stack([b[1] for b in background]).astype(bool)
        self.LB = np.column_stack([b[2] for b in background]).astype(float)
        self.unit = unit; self.Lu = unit_ld.tocsr(); self.M = M.tocsc().astype(float); U = self.M.shape[0]
        self.nb = nblock; self.blk = core.contiguous_blocks(n, nblock)
        ins = unit >= 0; self.ins = ins
        self.Uind = sp.csr_matrix((np.ones(ins.sum()), (np.flatnonzero(ins), unit[ins])), shape=(n, U))
        self.usize = np.bincount(unit[ins], minlength=U).astype(float)
        self.UL_B = np.asarray(self.Uind.T @ self.LB)                  # sum over unit SNPs of background LD
        self.LU_B = np.asarray(self.Lu.T @ self.AB.astype(float))      # sum over background SNPs of unit LD
        self.UU = (self.Uind.T @ self.Lu).tocsr()                     # unit x unit LD sums
        self.Ucnt_B = np.asarray(self.Uind.T @ self.AB.astype(float))
        self.PB = self.AB.sum(0).astype(float)
        self.S_BB = (self.AB.T.astype(float) @ self.LB) / np.outer(self.PB, self.PB)
        self.W_BB = (self.AB.T.astype(float) @ self.AB.astype(float)) / self.PB[None, :]
        self.cp = core.overlap_intercept(self.zx, self.zy, Lall)
        self._stats(self.zy)

    def _ublock(self, v):
        U = self.M.shape[0]; u = self.unit[self.ins]
        return np.bincount(u * self.nb + self.blk[self.ins], weights=v[self.ins], minlength=U * self.nb).reshape(U, self.nb)

    def _bblock(self, v):
        return np.stack([np.bincount(self.blk[self.AB[:, j]], weights=v[self.AB[:, j]], minlength=self.nb)
                         for j in range(self.AB.shape[1])])

    def _stats(self, zy):
        zx = self.zx
        self.Ub = {"cnt": self._ublock(np.ones(self.n)), "zz": self._ublock(zx * zy), "x2": self._ublock(zx ** 2),
                   "y2": self._ublock(zy ** 2)}
        self.Bb = {"cnt": self._bblock(np.ones(self.n)), "zz": self._bblock(zx * zy), "x2": self._bblock(zx ** 2),
                   "y2": self._bblock(zy ** 2)}

    def genomewide(self):
        Bb = self.Bb
        g0 = core.estimate_stats(self.PB[:1], self.S_BB[:1, :1], self.W_BB[:1, :1], Bb["cnt"][:1], Bb["zz"][:1],
                                 Bb["x2"][:1], Bb["y2"][:1], self.N1, self.N2, self.cp)
        gb = core.estimate_stats(self.PB, self.S_BB, self.W_BB, Bb["cnt"], Bb["zz"], Bb["x2"], Bb["y2"],
                                 self.N1, self.N2, self.cp)
        drop = ("rho_blocks", "cond_S")
        return {"n_snps": self.n, "N1": self.N1, "N2": self.N2, "overlap_term_corr_pheno": float(self.cp),
                "genomewide": {k: float(v[0]) for k, v in g0.items() if k not in drop},
                "background_model": {nm: {k: float(v[i]) for k, v in gb.items() if k not in drop}
                                     for i, nm in enumerate(self.names)},
                "background_cond_S": float(gb["cond_S"])}

    def _models(self, idx, chunk=400):
        """Yield (k, P, S, W, per-block stats) for gene sets idx."""
        Kb = len(self.names)
        for b0 in range(0, len(idx), chunk):
            ii = idx[b0:b0 + chunk]; Mb = self.M[:, ii]
            Pp = Mb.T @ self.usize; SBP = Mb.T @ self.LU_B; SPB = Mb.T @ self.UL_B
            SPP = np.asarray((self.UU @ Mb).multiply(Mb).sum(0)).ravel()
            cBP = Mb.T @ self.Ucnt_B; pb = {k: Mb.T @ v for k, v in self.Ub.items()}
            for j, k in enumerate(ii):
                if Pp[j] < 1:
                    yield k, None, None, None, None; continue
                P = np.append(self.PB, Pp[j]); K = Kb + 1
                S = np.zeros((K, K)); S[:Kb, :Kb] = self.S_BB
                S[:Kb, Kb] = SBP[j] / (self.PB * Pp[j]); S[Kb, :Kb] = SPB[j] / (Pp[j] * self.PB)
                S[Kb, Kb] = SPP[j] / Pp[j] ** 2
                W = np.zeros((K, K)); W[:Kb, :Kb] = self.W_BB
                W[:Kb, Kb] = cBP[j] / Pp[j]; W[Kb, :Kb] = cBP[j] / self.PB; W[Kb, Kb] = 1
                st = {key: np.vstack([self.Bb[key], pb[key][j]]) for key in self.Bb}
                yield k, P, S, W, st

    def run(self, names, idx=None):
        """Estimate every gene set. names: list of set names (columns of M). Returns (DataFrame, rho_blocks dict)."""
        idx = np.arange(self.M.shape[1]) if idx is None else np.asarray(idx)
        rows, blocks = [], {}
        for k, P, S, W, st in self._models(idx):
            if P is None:
                rows.append({"gene_set": names[k], "n_snps_analysed": 0, "status": "no SNPs"}); continue
            r = core.estimate_stats(P, S, W, st["cnt"], st["zz"], st["x2"], st["y2"], self.N1, self.N2, self.cp)
            blocks[names[k]] = r["rho_blocks"][-1]
            rows.append({"gene_set": names[k], "n_snps_analysed": int(P[-1]), "prop_snps": P[-1] / self.n,
                         "rho": r["rho"][-1], "se_rho": r["se_rho"][-1], "p_rho": r["p"][-1],
                         "rho_overlap_corrected": r["rho_corrected"][-1],
                         "beta_conditional": r["beta"][-1], "se_beta": r["se_beta"][-1], "p_beta": r["p_beta"][-1],
                         "h2_1": r["h2_1"][-1], "se_h2_1": r["se_h2_1"][-1], "h2_2": r["h2_2"][-1],
                         "se_h2_2": r["se_h2_2"][-1], "rg_raw": r["corr"][-1], "se_rg_raw": r["se_corr"][-1],
                         "cond_S": r["cond_S"], "n_jackknife_blocks_with_snps": int((st["cnt"][-1] > 0).sum()),
                         "status": "estimated"})
        return pd.DataFrame(rows), blocks

    def null(self, names, idx, n_shifts, seed, progress=None):
        """Circular-shift null: returns DataFrame (shift_id, shift_snps, gene_set, rho, se_rho, p_rho)."""
        rng = np.random.default_rng(seed)
        shifts = rng.integers(int(0.05 * self.n), int(0.95 * self.n), size=n_shifts)
        saved = (self.Ub, self.Bb, self.cp); out = []
        try:
            for si, sh in enumerate(shifts):
                zys = np.roll(self.zy, sh)
                self._stats(zys); self.cp = core.overlap_intercept(self.zx, zys, self.Lall)
                for k, P, S, W, st in self._models(np.asarray(idx)):
                    if P is None:
                        continue
                    r = core.estimate_stats(P, S, W, st["cnt"], st["zz"], st["x2"], st["y2"], self.N1, self.N2, self.cp)
                    out.append((si, int(sh), names[k], r["rho"][-1], r["se_rho"][-1], r["p"][-1]))
                if progress:
                    progress(si + 1, n_shifts)
        finally:
            self.Ub, self.Bb, self.cp = saved
        return pd.DataFrame(out, columns=["shift_id", "shift_snps", "gene_set", "rho", "se_rho", "p_rho"])

    def snp_level(self, k, clip=True):
        """Per-SNP GNOVA (core.estimate, 'fixed') for gene set k: the reference the aggregated screen must match."""
        m = np.asarray(self.M[:, k].todense()).ravel()
        aP = np.zeros(self.n, bool); aP[self.ins] = m[self.unit[self.ins]] > 0
        LP = self.Lu @ m
        L = np.column_stack([self.LB, LP.clip(min=0) if clip else LP])
        A = np.column_stack([self.AB, aP])
        return core.estimate(self.zx, self.zy, A, L, self.Lall, self.N1, self.N2, mode="fixed", blocks=self.blk)


def validate_against_snp_level(scr, names, res, n, seed):
    """Compare aggregated estimates with the per-SNP computation for n random estimated gene sets."""
    est = res[res.status == "estimated"]
    rng = np.random.default_rng(seed)
    pick = rng.choice(est.index.values, size=min(n, len(est)), replace=False)
    rows = []
    for i in pick:
        k = names.index(res.gene_set[i])
        for clip in (False, True):
            r = scr.snp_level(k, clip=clip)
            rows.append({"gene_set": res.gene_set[i], "clipped_LD": clip, "z_snp_level": r["rho"][-1] / r["se_rho"][-1],
                         "z_aggregated": res.rho[i] / res.se_rho[i]})
    v = pd.DataFrame(rows); v["abs_dz"] = (v.z_snp_level - v.z_aggregated).abs()
    return v
