#!/usr/bin/env python3
"""Build tests/fixtures/official_gnova: synthetic inputs and the output of the official GNOVA v1 code on them.

Needs a Python 2.7 environment that runs GNOVA (numpy, scipy, pandas, scikit-learn, bitarray) and a checkout of
https://github.com/xtonyjiang/GNOVA. Only GNOVA's *outputs* are stored in the fixture; its code is not redistributed.

  python scripts/make_official_fixture.py --py27 /path/to/py27/bin/python --gnova /path/to/GNOVA/gnova.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from gpc import annotate  # noqa: E402
from gpc.simulate import simulate  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--py27", required=True); ap.add_argument("--gnova", required=True)
a = ap.parse_args()
F = HERE / "tests/fixtures/official_gnova"; F.mkdir(parents=True, exist_ok=True)
truth = simulate(F / "sim", seed=7, n_chr=1, m_per_chr=1500, n_ref=200, n_gwas=(3000, 3000), n_genes_per_chr=60,
                 n_sets=4)
ss = pd.read_csv(F / "sim/sumstats.tsv.gz", sep="\t")
for t, z, n in (("T1", "Z1", truth["N1"]), ("T2", "Z2", truth["N2"])):
    ss.assign(Z=ss[z], N=n)[["SNP", "A1", "A2", "Z", "N"]].to_csv(F / f"{t}.sumstats.gz", sep="\t", index=False,
                                                                 float_format="%.6g")
genes = annotate.read_gene_loc(F / "sim/genes.loc"); sets = annotate.read_gmt(F / "sim/sets.gmt")
unit, ug = annotate.build_units(ss.CHR.astype(str).values, ss.BP.values, genes, 10_000)
M, _ = annotate.membership(ug, genes, sets)
ann = pd.DataFrame({"BASE": 1, "GENIC": (unit >= 0).astype(int),
                    "SET00": annotate.set_mask(unit, M, 0).astype(int), "SET01": annotate.set_mask(unit, M, 1).astype(int)})
ann.to_csv(F / "annot.txt", sep=" ", index=False)
common = [a.py27, a.gnova, str(F / "T1.sumstats.gz"), str(F / "T2.sumstats.gz"), "--N1", str(truth["N1"]),
          "--N2", str(truth["N2"]), "--bfile", str(F / "sim/ref_chr1")]
subprocess.run(common + ["--annot", str(F / "annot.txt"), "--save-ld", str(F / "official_ld"),
                         "--out", str(F / "official_strat.txt")], cwd=F, check=True)
subprocess.run(common + ["--out", str(F / "official_nostrat.txt")], cwd=F, check=True)
for junk in ("sim/demo", "sim/ld_blocks.tsv"):
    p = F / junk
    if p.exists():
        p.unlink()
print("fixture written to", F)
