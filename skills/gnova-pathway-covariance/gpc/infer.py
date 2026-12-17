"""Inference on screen results: eligibility rules, multiple testing, rg rule, empirical-null calibration, power, LOBO.

All thresholds are arguments (set them before looking at results). Defaults are the ones used in the PD x ASD analysis
that this skill was built from: 15-500 genes, >= 2,000 SNPs, cond(S) < 1e4, rg only if both h2 > 0 with h2/SE >= 2.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2, false_discovery_control, norm

from . import core


def assemble(res, info, min_genes=15, max_genes=500, min_snps=2000, max_cond=1e4, rg_min_h2_z=2.0):
    """Add eligibility, CI, direction, BH FDR, Bonferroni and the rg reporting rule. Keeps ineligible sets (reasons)."""
    r = info.rename(columns={"gene_set": "gene_set"}).merge(res, on="gene_set", how="left")
    reason = np.full(len(r), "", dtype=object)
    ng = r.n_genes_in_universe
    reason[(ng < min_genes) | (ng > max_genes)] = f"outside {min_genes}-{max_genes} genes"
    reason[(reason == "") & (r.n_snps_analysed.fillna(0) < min_snps)] = f"< {min_snps:,} SNPs"
    reason[(reason == "") & ~(r.cond_S < max_cond)] = f"cond(S) >= {max_cond:g}"
    reason[(reason == "") & ~np.isfinite(r.p_rho.astype(float))] = "estimate failed"
    r["eligible"] = reason == ""; r["exclusion_reason"] = reason
    r["ci95_lo"] = r.rho - norm.isf(0.025) * r.se_rho; r["ci95_hi"] = r.rho + norm.isf(0.025) * r.se_rho
    r["direction"] = np.where(r.rho > 0, "positive", np.where(r.rho < 0, "negative", ""))
    e = r.eligible
    r["fdr_bh"] = np.nan; r["p_bonferroni"] = np.nan
    if e.any():
        r.loc[e, "fdr_bh"] = false_discovery_control(r.loc[e, "p_rho"].values, method="bh")
        r.loc[e, "p_bonferroni"] = np.minimum(1, r.loc[e, "p_rho"] * e.sum())
    ok = (r.h2_1 > 0) & (r.h2_2 > 0) & (r.h2_1 / r.se_h2_1 >= rg_min_h2_z) & (r.h2_2 / r.se_h2_2 >= rg_min_h2_z)
    r["rg"] = np.where(e & ok, r.rg_raw, np.nan); r["se_rg"] = np.where(e & ok, r.se_rg_raw, np.nan)
    r["rg_status"] = np.where(~e, "not eligible", np.where(ok, "reported", "not reported: h2 unreliable"))
    return r


def empirical_fdr(p_obs, p_null, n_shifts):
    """Permutation FDR: [(#null P <= p) + 1] / (n_shifts + 1) / #(observed P <= p), capped at 1, monotone in p."""
    p_obs = np.asarray(p_obs, float); nullp = np.sort(np.asarray(p_null, float)); obsp = np.sort(p_obs)
    n_null = np.searchsorted(nullp, p_obs, side="right"); n_obs = np.searchsorted(obsp, p_obs, side="right")
    fe = np.minimum(1.0, (n_null + 1) / (n_shifts + 1) / n_obs)
    o = np.argsort(-p_obs); fe[o] = np.minimum.accumulate(fe[o])
    return fe


def calibrate(r, null):
    """Calibration table and per-set empirical FDR on eligible sets. null: Screen.null() output."""
    e = r[r.eligible].copy(); nl = null[null.gene_set.isin(e.gene_set)]; ns = nl.shift_id.nunique()

    def lam(p):
        return float(np.median(chi2.isf(p, 1)) / chi2.isf(0.5, 1))
    e["block_bin"] = pd.cut(e.n_jackknife_blocks_with_snps, [0, 9, 24, 49, 10 ** 9],
                            labels=["<10", "10-24", "25-49", ">=50"]).astype(str)
    nl = nl.merge(e[["gene_set", "block_bin"]], on="gene_set")
    rows = []
    for g, o, n_ in [("all", e, nl)] + [(b, e[e.block_bin == b], nl[nl.block_bin == b]) for b in ["<10", "10-24", "25-49", ">=50"]]:
        if len(o) == 0:
            continue
        rows.append({"group": g, "n_sets": len(o), "lambda_observed": lam(o.p_rho), "lambda_null": lam(n_.p_rho),
                     "prop_p_lt_1e-3_observed": float(np.mean(o.p_rho < 1e-3)),
                     "prop_p_lt_1e-3_null": float(np.mean(n_.p_rho < 1e-3)),
                     "null_sd_z": float(np.std(n_.rho / n_.se_rho))})
    cal = pd.DataFrame(rows); cal.insert(0, "n_shifts", ns)
    e["fdr_empirical"] = empirical_fdr(e.p_rho.values, nl.p_rho.values, ns)
    return cal, e[["gene_set", "block_bin", "fdr_empirical"]]


def power(r, h2_1_genome, h2_2_genome, power_=0.8, alpha=0.05):
    """Minimum detectable covariance (two-sided alpha, given power) from each set's SE; also as rg under
    h2_set = h2_genome * prop_snps. Bonferroni alpha = alpha / n_eligible."""
    e = r.eligible; ne = int(e.sum()); zb = norm.isf(1 - power_)
    out = pd.DataFrame({"gene_set": r.gene_set})
    out["mdc_nominal"] = (norm.isf(alpha / 2) + zb) * r.se_rho
    out["mdc_bonferroni"] = (norm.isf(alpha / 2 / max(ne, 1)) + zb) * r.se_rho
    hp = np.sqrt(h2_1_genome * r.prop_snps * h2_2_genome * r.prop_snps)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["mdc_nominal_as_rg"] = np.where(hp > 0, out.mdc_nominal / hp, np.nan)
        out["mdc_bonferroni_as_rg"] = np.where(hp > 0, out.mdc_bonferroni / hp, np.nan)
    return out


def lobo(scr, k, block_of_snp):
    """Leave-one-LD-block-out for gene set k: drop each block that holds >= 1 SNP of the set (regression SNPs only;
    LD scores not recomputed; jackknife labels kept). Returns DataFrame (dropped_block, n_set_snps_dropped, rho, se, p)."""
    m = np.asarray(scr.M[:, k].todense()).ravel()
    aP = np.zeros(scr.n, bool); aP[scr.ins] = m[scr.unit[scr.ins]] > 0
    A = np.column_stack([scr.AB, aP]); L = np.column_stack([scr.LB, (scr.Lu @ m).clip(min=0)])
    rows = []
    full = core.estimate(scr.zx, scr.zy, A, L, scr.Lall, scr.N1, scr.N2, blocks=scr.blk)
    rows.append(("none", 0, full["rho"][-1], full["se_rho"][-1], full["p"][-1]))
    for b in np.unique(block_of_snp[aP]):
        if b < 0:
            continue
        keep = block_of_snp != b
        r = core.estimate(scr.zx[keep], scr.zy[keep], A[keep], L[keep], scr.Lall[keep], scr.N1, scr.N2, blocks=scr.blk[keep])
        rows.append((int(b), int((aP & ~keep).sum()), r["rho"][-1], r["se_rho"][-1], r["p"][-1]))
    return pd.DataFrame(rows, columns=["dropped_block", "n_set_snps_dropped", "rho", "se_rho", "p_rho"])
