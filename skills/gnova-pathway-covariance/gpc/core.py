"""GNOVA estimator (Lu et al. 2017, Am J Hum Genet 101:939).

Model: binary annotation matrix A (p0 x K, columns may overlap; column 0 is normally BASE = all ones) and annotation
LD scores L (p0 x K, negative values set to 0 as GNOVA does).
    S_ij = sum_{s in i} L_j(s) / (P_i P_j)     W_ij = |i & j| / |j|     q_i = mean_{s in i} Zx Zy / sqrt(N1 N2)
    beta = S^-1 q   (conditional per-annotation coefficient)
    rho  = W beta   (total genetic covariance carried by the SNPs of annotation i)

Two modes, same point-estimate formulas:
  mode="official" reproduces GNOVA v1 (xtonyjiang/GNOVA calculate.py, commit 5e0c460) exactly, including its
      per-annotation jackknife (each annotation's own SNPs cut into 200 chunks), its use of inv(S) (not inv(S).T)
      in the sandwich, the corr_pheno term in the block denominator, and its weighted-regression heritability.
      Use it only to reproduce published GNOVA output.
  mode="fixed" (default, used by the screen): one set of contiguous genomic blocks shared by all annotations, so the
      jackknife covariance between annotations is valid; the block denominator is (n - n_block) as in GNOVA-2.0; the
      heritability is the GNOVA-2.0 moment estimator (mean Z^2 - 1)/N mapped with W S^-1 on the same blocks; rg is the
      jackknifed ratio rho / sqrt(h2_1 h2_2).
"""
import numpy as np
from scipy.stats import norm


def _wls(X, y, w):
    """Weighted least squares with intercept (equivalent to sklearn LinearRegression with sample_weight)."""
    Xc = np.column_stack([np.ones(len(y)), X])
    sw = np.sqrt(w)
    coef, *_ = np.linalg.lstsq(Xc * sw[:, None], y * sw, rcond=None)
    return coef[0], coef[1:]


def matrices(A, L):
    """P (SNPs per annotation), S and W of the GNOVA model."""
    A = np.asarray(A, bool)
    P = A.sum(0).astype(float)
    S = (A.T.astype(float) @ L) / np.outer(P, P)
    W = (A.T.astype(float) @ A.astype(float)) / P[None, :]
    return P, S, W


def overlap_intercept(Zx, Zy, Lall):
    """GNOVA's sample-overlap term corr_pheno: weighted regression of Zx*Zy on the all-SNP LD score (stratified weights)."""
    p0 = len(Zx)
    w1 = 1 + p0 * (np.mean(Zx ** 2) - 1) / np.mean(Lall) * Lall / p0
    w2 = 1 + p0 * (np.mean(Zy ** 2) - 1) / np.mean(Lall) * Lall / p0
    w3 = np.mean(Zx * Zy) * Lall
    return _wls(Lall[:, None], Zx * Zy, 1 / (w1 * w2 + w3 * w3))[0]


def contiguous_blocks(n, nblock=200):
    """Block label for each of n SNPs (sorted by position): nblock contiguous blocks of near-equal SNP count."""
    return (np.arange(n) * nblock) // n


def estimate(Zx, Zy, A, L, Lall, N1, N2, mode="fixed", blocks=None, nblock=200):
    """GNOVA from per-SNP data. Returns a dict of arrays (one value per annotation column)."""
    A = np.asarray(A, bool); L = np.asarray(L, float); p0, K = A.shape
    P, S, W = matrices(A, L)
    Si = np.linalg.inv(S)
    zz = Zx * Zy; sq = np.sqrt(N1 * N2)
    if K == 1 and A.all():
        h2a = p0 * (np.mean(Zx ** 2) - 1) / (N1 * np.mean(Lall)); h2b = p0 * (np.mean(Zy ** 2) - 1) / (N2 * np.mean(Lall))
        w1 = 1 + N1 * (h2a * Lall / len(Lall)); w2 = 1 + N2 * (h2b * Lall / len(Lall))
        w3 = np.mean(zz) * Lall
        corr_pheno = _wls(Lall[:, None], zz, 1 / (w1 * w2 + w3 * w3))[0]
    else:
        corr_pheno = overlap_intercept(Zx, Zy, Lall)
    out = {"P": P, "p0": p0, "cond_S": np.linalg.cond(S), "corr_pheno": corr_pheno}
    if mode == "official":
        qb = np.empty((K, nblock))
        for i in range(K):
            dx, dy = Zx[A[:, i]], Zy[A[:, i]]; tot = dx @ dy
            for j, (bx, by) in enumerate(zip(np.array_split(dx, nblock), np.array_split(dy, nblock))):
                qb[i, j] = (tot - bx @ by) / ((len(dx) - len(bx) - corr_pheno) * sq)
        q = qb.mean(1); cov_q = np.atleast_2d(np.cov(qb, bias=True)) * (nblock - 1)
        rho = W @ Si @ q; rho_c = W @ Si @ (q - corr_pheno / sq)
        cov_rho = W @ Si @ cov_q @ Si @ W.T            # as in the official code
        if K == 1 and A.all():
            h1 = np.array([p0 * (np.mean(Zx ** 2) - 1) / (N1 * np.mean(Lall))])
            h2 = np.array([p0 * (np.mean(Zy ** 2) - 1) / (N2 * np.mean(Lall))])
        else:
            t1 = (np.mean(Zx ** 2) - 1) / (N1 * np.mean(Lall)); t2 = (np.mean(Zy ** 2) - 1) / (N2 * np.mean(Lall))
            ww1 = 1 / (Lall * (1 + N1 * t1 * Lall) ** 2); ww2 = 1 / (Lall * (1 + N2 * t2 * Lall) ** 2)
            ww1[~np.isfinite(ww1) | (ww1 < 0)] = 0; ww2[~np.isfinite(ww2) | (ww2 < 0)] = 0
            _, c1 = _wls(L, Zx ** 2, ww1); _, c2 = _wls(L, Zy ** 2, ww2)
            h1 = W @ (c1 * P / N1); h2 = W @ (c2 * P / N2)
        se = np.sqrt(np.diag(cov_rho))
        with np.errstate(invalid="ignore"):
            corr = rho / np.sqrt(h1 * h2)
        out.update(rho=rho, rho_corrected=rho_c, se_rho=se, p=2 * norm.sf(np.abs(rho / se)),
                   p_corrected=2 * norm.sf(np.abs(rho_c / se)), corr=corr, h2_1=h1, h2_2=h2)
        return out
    if blocks is None:
        blocks = contiguous_blocks(p0, nblock)
    nb = int(blocks.max()) + 1

    def per_block(v):
        return np.stack([np.bincount(blocks[A[:, i]], weights=v[A[:, i]], minlength=nb) for i in range(K)])
    r = estimate_stats(P, S, W, per_block(np.ones(p0)), per_block(zz), per_block(Zx ** 2), per_block(Zy ** 2),
                       N1, N2, corr_pheno)
    out.update(r)
    return out


def estimate_stats(P, S, W, cnt_b, zz_b, x2_b, y2_b, N1, N2, corr_pheno):
    """'fixed'-mode GNOVA from sufficient statistics.

    P (K,), S (K,K), W (K,K); cnt_b, zz_b, x2_b, y2_b (K, nb): per-block sums over each annotation's SNPs of
    1, Zx*Zy, Zx^2 and Zy^2. Identical algebra to estimate(mode='fixed')."""
    nb = cnt_b.shape[1]; sq = np.sqrt(N1 * N2)
    Si = np.linalg.inv(S); M = W @ Si
    Pt = cnt_b.sum(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        qb = (zz_b.sum(1, keepdims=True) - zz_b) / ((Pt - cnt_b) * sq)
        hb1 = (x2_b.sum(1, keepdims=True) - x2_b) / ((Pt - cnt_b) * N1) - 1 / N1
        hb2 = (y2_b.sum(1, keepdims=True) - y2_b) / ((Pt - cnt_b) * N2) - 1 / N2
    q = zz_b.sum(1) / (P * sq); qh1 = x2_b.sum(1) / (P * N1) - 1 / N1; qh2 = y2_b.sum(1) / (P * N2) - 1 / N2

    def jk(x):                                        # delete-one jackknife SE
        return np.sqrt(np.var(x, axis=1) * (nb - 1))
    rb, bb, h1b, h2b = M @ qb, Si @ qb, M @ hb1, M @ hb2
    rho, beta, h1, h2 = M @ q, Si @ q, M @ qh1, M @ qh2
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = rho / np.sqrt(h1 * h2); se_corr = jk(rb / np.sqrt(h1b * h2b))
    se_rho = jk(rb); se_beta = jk(bb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(rho=rho, se_rho=se_rho, p=2 * norm.sf(np.abs(rho / se_rho)),
                    rho_corrected=M @ (q - corr_pheno / sq), beta=beta, se_beta=se_beta,
                    p_beta=2 * norm.sf(np.abs(beta / se_beta)), h2_1=h1, se_h2_1=jk(h1b), h2_2=h2, se_h2_2=jk(h2b),
                    corr=corr, se_corr=se_corr, cond_S=np.linalg.cond(S), rho_blocks=rb)
