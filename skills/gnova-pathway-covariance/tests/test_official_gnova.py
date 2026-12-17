"""Agreement with the official GNOVA v1 code (xtonyjiang/GNOVA 5e0c460), using its stored output on synthetic data
(tests/fixtures/official_gnova, built by scripts/make_official_fixture.py)."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gpc import core, ldscore

F = Path(__file__).parent / "fixtures/official_gnova"


@pytest.fixture(scope="module")
def data():
    off_ld = pd.read_csv(F / "official_ld.csv.gz", sep=" ")
    ann = pd.read_csv(F / "annot.txt", sep=" ")
    z1 = pd.read_csv(F / "T1.sumstats.gz", sep="\t"); z2 = pd.read_csv(F / "T2.sumstats.gz", sep="\t")
    assert (z1.SNP.values == off_ld.SNP.values).all() and (z2.SNP.values == off_ld.SNP.values).all()
    bim = ldscore.read_bim(str(F / "sim/ref_chr1"))
    X8 = ldscore.read_bed(str(F / "sim/ref_chr1"))
    L, _, _ = ldscore.compute_ld_scores(X8, bim.CM.values, dense=ann[["GENIC", "SET00", "SET01"]].values)
    return off_ld, ann, z1, z2, L


def test_ld_scores_match_official(data):
    off_ld, _, _, _, L = data
    mine = np.clip(L, 0, None)
    for j, col in enumerate(["ALL_L2", "GENICL2", "SET00L2", "SET01L2"]):
        assert np.max(np.abs(off_ld[col].values - mine[:, j])) < 1e-9, col


def test_stratified_estimates_match_official(data):
    off_ld, ann, z1, z2, _ = data
    o = pd.read_csv(F / "official_strat.txt", sep=" ").set_index("annot_name")
    A = ann[["BASE", "GENIC", "SET00", "SET01"]].values.astype(bool)
    L = off_ld[["BASEL2", "GENICL2", "SET00L2", "SET01L2"]].values
    r = core.estimate(z1.Z.values, z2.Z.values, A, L, off_ld.ALL_L2.values, z1.N[0], z2.N[0], mode="official")
    for k, nm in enumerate(["GENIC", "SET00", "SET01"], start=1):
        for f, mine in (("rho", "rho"), ("rho_corrected", "rho_corrected"), ("se_rho", "se_rho"), ("pvalue", "p"),
                        ("h2_1", "h2_1"), ("h2_2", "h2_2")):
            assert r[mine][k] == pytest.approx(o.loc[nm, f], rel=1e-6, abs=1e-12), (nm, f)


def test_genomewide_matches_official(data):
    off_ld, _, z1, z2, _ = data
    o = pd.read_csv(F / "official_nostrat.txt", sep=" ").iloc[0]
    A = np.ones((len(z1), 1), bool); L = off_ld[["ALL_L2"]].values
    r = core.estimate(z1.Z.values, z2.Z.values, A, L, off_ld.ALL_L2.values, z1.N[0], z2.N[0], mode="official")
    for f, mine in (("rho", "rho"), ("se_rho", "se_rho"), ("pvalue", "p"), ("corr", "corr"), ("h2_1", "h2_1"),
                    ("h2_2", "h2_2"), ("rho_corrected", "rho_corrected")):
        assert r[mine][0] == pytest.approx(o[f], rel=1e-6), f


def test_fixed_mode_point_estimate_equals_official_for_genomewide(data):
    """With one all-SNP annotation the 'fixed' point estimate equals the official one (only the SE method differs)."""
    off_ld, _, z1, z2, _ = data
    o = pd.read_csv(F / "official_nostrat.txt", sep=" ").iloc[0]
    A = np.ones((len(z1), 1), bool); L = off_ld[["ALL_L2"]].values
    r = core.estimate(z1.Z.values, z2.Z.values, A, L, off_ld.ALL_L2.values, z1.N[0], z2.N[0], mode="fixed")
    assert r["rho"][0] == pytest.approx(o["rho"], rel=1e-3)
