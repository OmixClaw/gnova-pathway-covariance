"""Unit tests on small synthetic data: PLINK I/O, LD-score engine, unit aggregation, estimator algebra, inference."""
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.stats import false_discovery_control

from gpc import annotate, core, infer, ldscore
from gpc.screen import Screen


def test_plink_roundtrip(tmp_path):
    rng = np.random.default_rng(0); G = rng.integers(0, 3, (37, 11)).astype(np.int8); G[3, 4] = -9
    ldscore.write_plink(str(tmp_path / "x"), G, 1, [f"s{i}" for i in range(37)], np.arange(37) / 100, np.arange(37) + 1,
                        ["A"] * 37, ["G"] * 37)
    assert (ldscore.read_bed(str(tmp_path / "x")) == G).all()
    assert (ldscore.read_bed(str(tmp_path / "x"), rows=np.array([2, 5])) == G[[2, 5]]).all()


def test_ld_scores_equal_brute_force_when_window_spans_chromosome():
    rng = np.random.default_rng(1); m, n = 180, 90
    X = rng.integers(0, 3, (m, n)).astype(np.int8); X[:, ::7] = X[:, 1::7][:, :X[:, ::7].shape[1]]  # some LD
    D = (rng.random((m, 2)) < 0.3).astype(float)
    L, _, _ = ldscore.compute_ld_scores(X, np.zeros(m), dense=D, rows=37)
    Zs = (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
    R = Zs @ Zs.T / n; R2 = R ** 2 - (1 - R ** 2) / (n - 2)
    assert np.allclose(L, R2 @ np.column_stack([np.ones(m), D]), atol=1e-10)


def test_unit_ld_sums_to_set_ld_and_units_are_exact():
    rng = np.random.default_rng(2); m = 400
    bp = np.sort(rng.choice(np.arange(1, 400_000), m, replace=False))
    genes = pd.DataFrame({"GENE": [str(i) for i in range(12)], "CHR": "1", "START": rng.integers(0, 380_000, 12)})
    genes["STOP"] = genes.START + rng.integers(1_000, 20_000, 12)
    unit, ug = annotate.build_units(np.full(m, "1"), bp, genes, 5_000)
    sets = {"a": ["0", "1", "2"], "b": ["2", "5", "7", "11"], "c": ["99"]}
    M, info = annotate.membership(ug, genes, sets)
    assert info.n_genes_in_universe.tolist() == [3, 4, 0]
    for k, nm in enumerate(sets):                          # per-SNP membership by direct interval check
        direct = np.zeros(m, bool)
        for g in genes[genes.GENE.isin(sets[nm])].itertuples():
            direct |= (bp >= g.START - 5_000) & (bp <= g.STOP + 5_000)
        assert (annotate.set_mask(unit, M, k) == direct).all(), nm
    X = rng.integers(0, 3, (m, 60)).astype(np.int8)
    L, U, lab = ldscore.compute_ld_scores(X, bp / 1e5, dense=np.column_stack([annotate.set_mask(unit, M, k)
                                                                               for k in range(2)]), units=unit)
    full = sp.csr_matrix((U.data, U.indices, U.indptr), shape=U.shape)
    for k in range(2):
        mem = np.asarray(M[:, k].todense()).ravel()[lab]
        assert np.allclose(full @ mem, L[:, 1 + k], atol=1e-10)


def test_estimate_stats_equals_per_snp_fixed_mode():
    rng = np.random.default_rng(3); n = 3000
    A = np.column_stack([np.ones(n, bool), rng.random(n) < 0.4, rng.random(n) < 0.1])
    L = np.abs(rng.normal(1, 0.3, (n, 3))) * A.mean(0) * 3
    zx, zy = rng.standard_normal(n), rng.standard_normal(n)
    r = core.estimate(zx, zy, A, L, L[:, 0], 5e4, 4e4, mode="fixed", nblock=50)
    P, S, W = core.matrices(A, L); blk = core.contiguous_blocks(n, 50)

    def pb(v):
        return np.stack([np.bincount(blk[A[:, i]], weights=v[A[:, i]], minlength=50) for i in range(3)])
    s = core.estimate_stats(P, S, W, pb(np.ones(n)), pb(zx * zy), pb(zx ** 2), pb(zy ** 2), 5e4, 4e4, r["corr_pheno"])
    for k in ("rho", "se_rho", "beta", "se_beta", "h2_1", "h2_2"):
        assert np.allclose(r[k], s[k], rtol=1e-12), k


def test_screen_aggregation_equals_per_snp():
    rng = np.random.default_rng(4); m = 1500
    bp = np.arange(m) * 700 + 1000
    genes = pd.DataFrame({"GENE": [str(i) for i in range(40)], "CHR": "1", "START": np.sort(rng.integers(0, m * 700, 40))})
    genes["STOP"] = genes.START + 8_000
    unit, ug = annotate.build_units(np.full(m, "1"), bp, genes, 10_000)
    sets = {f"s{k}": list(rng.choice(genes.GENE, 8, replace=False)) for k in range(6)}
    M, _ = annotate.membership(ug, genes, sets)
    X = rng.integers(0, 3, (m, 80)).astype(np.int8)
    L, U, lab = ldscore.compute_ld_scores(X, bp / 1e5, dense=(unit >= 0)[:, None].astype(float), units=unit)
    L = L.clip(min=0)
    zx, zy = rng.standard_normal(m) * 1.2, rng.standard_normal(m) * 1.1
    scr = Screen(zx, zy, 1e4, 1e4, L[:, 0], [("BASE", np.ones(m, bool), L[:, 0]), ("GENIC", unit >= 0, L[:, 1])],
                 unit, U, M, nblock=40)
    res, _ = scr.run(list(sets))
    for k in range(len(sets)):
        r = scr.snp_level(k, clip=False)
        assert res.rho[k] == pytest.approx(r["rho"][-1], rel=1e-9)
        assert res.se_rho[k] == pytest.approx(r["se_rho"][-1], rel=1e-9)
        assert res.p_beta[k] == pytest.approx(r["p_beta"][-1], rel=1e-7)


def test_empirical_fdr_hand_example():
    obs = np.array([0.001, 0.01, 0.2, 0.5])
    null = np.array([0.0005, 0.02, 0.3, 0.6, 0.9, 0.05, 0.7, 0.001])   # 4 shifts x 2 sets
    fe = infer.empirical_fdr(obs, null, 4)
    # p=0.001: null<=: 2 -> (2+1)/5/1 = 0.6; p=0.01: 2 -> 3/5/2 = 0.3; monotone -> 0.3 for both
    # p=0.2: 4 -> 5/5/3 = 0.333; p=0.5: 5 -> 6/5/4 = 0.3 -> monotone min from the top: 0.3
    assert np.allclose(fe, [0.3, 0.3, 0.3, 0.3])


def test_assemble_rules_and_bh():
    res = pd.DataFrame({"gene_set": list("abcde"), "n_snps_analysed": [5000, 5000, 100, 5000, 5000],
                        "prop_snps": 0.01, "rho": [1e-3, -2e-3, 1e-3, 5e-4, 1e-4], "se_rho": [2e-4, 1e-3, 1e-4, 4e-4, 1e-3],
                        "p_rho": [1e-6, 0.04, 1e-9, 0.2, 0.9], "cond_S": [10, 10, 10, 1e6, 10],
                        "h2_1": [0.01, 0.01, 0.01, 0.01, -0.01], "se_h2_1": [0.002, 0.01, 0.002, 0.002, 0.002],
                        "h2_2": [0.01, 0.01, 0.01, 0.01, 0.01], "se_h2_2": [0.002, 0.002, 0.002, 0.002, 0.002],
                        "rg_raw": [0.5, -0.2, 0.3, 0.1, 0.0], "se_rg_raw": 0.1, "status": "estimated"})
    info = pd.DataFrame({"gene_set": list("abcde"), "n_genes_in_set": 20, "n_genes_in_universe": [20, 20, 20, 20, 600]})
    r = infer.assemble(res, info).set_index("gene_set")
    assert r.eligible.tolist() == [True, True, False, False, False]
    assert r.loc["c", "exclusion_reason"].startswith("<") and r.loc["d", "exclusion_reason"].startswith("cond")
    assert r.loc["e", "exclusion_reason"].startswith("outside")
    assert np.allclose(r.loc[["a", "b"], "fdr_bh"], false_discovery_control([1e-6, 0.04]))
    assert r.loc["a", "rg_status"] == "reported" and r.loc["b", "rg_status"].startswith("not reported")
    assert np.isnan(r.loc["b", "rg"])


def test_power_formula():
    r = pd.DataFrame({"gene_set": ["a"], "eligible": [True], "se_rho": [1e-3], "prop_snps": [0.01]})
    p = infer.power(r, 0.1, 0.2)
    assert p.mdc_nominal[0] == pytest.approx((1.959964 + 0.841621) * 1e-3, rel=1e-5)
    assert p.mdc_nominal_as_rg[0] == pytest.approx(p.mdc_nominal[0] / np.sqrt(0.1 * 0.01 * 0.2 * 0.01))
