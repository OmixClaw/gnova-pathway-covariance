"""End-to-end runs of the CLI on simulated data: a planted gene set is recovered, and a no-covariance world is
calibrated (no calibrated hits)."""
import json

import pandas as pd
import pytest

import gnova_pathway_covariance as cli
from gpc.simulate import simulate


@pytest.mark.slow
def test_demo_recovers_planted_set(tmp_path):
    s = cli.run(cli.parse_args(["--demo", "--output", str(tmp_path / "demo")]))
    r = pd.read_csv(tmp_path / "demo/gene_set_results.tsv", sep="\t")
    truth = json.loads((tmp_path / "demo/demo_input/truth.json").read_text())
    e = r[r.eligible]
    assert e.sort_values("p_rho").gene_set.iloc[0] == truth["planted_set"]
    assert e.sort_values("p_beta").gene_set.iloc[0] == truth["planted_set"]
    top = e.set_index("gene_set").loc[truth["planted_set"]]
    assert top.rg == pytest.approx(truth["planted_effect_correlation"], abs=0.2)
    assert s["counts"]["validation_max_abs_dz_unclipped"] < 1e-8
    for f in ("gene_set_results.tsv", "genomewide.json", "null_shifts.tsv.gz", "calibration.tsv", "lobo.tsv",
              "report.md", "result.json", "run.log"):
        assert (tmp_path / "demo" / f).exists(), f


@pytest.mark.slow
def test_no_covariance_world_has_no_calibrated_hits(tmp_path):
    d = tmp_path / "null_world"
    truth = simulate(d, seed=11, planted_r=0.0)
    s = cli.run(cli.parse_args([
        "--sumstats", str(d / "sumstats.tsv.gz"), "--N1", str(truth["N1"]), "--N2", str(truth["N2"]),
        "--bfile", str(d / "ref_chr{chr}"), "--gene-loc", str(d / "genes.loc"), "--gmt", str(d / "sets.gmt"),
        "--chromosomes", "1-2", "--min-snps", "50", "--jackknife-blocks", "100", "--null", "40",
        "--output", str(tmp_path / "out")]))
    assert s["n_calibrated"] == 0
    assert s["counts"]["dropped_allele_mismatch"] == 0


def test_cli_requires_inputs():
    with pytest.raises(SystemExit):
        cli.parse_args(["--output", "x"])
