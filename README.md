# gnova-pathway-covariance

An OmixClaw / ClawBio skill for **gene-set (pathway) stratified genetic covariance between two GWAS** with GNOVA (Lu et al. 2017). It runs locally from summary statistics and a PLINK LD panel, needs no network and no external binaries, and is calibrated with an empirical circular-shift null.

See [`skills/gnova-pathway-covariance/SKILL.md`](skills/gnova-pathway-covariance/SKILL.md) for:
- inputs, outputs and the reporting rules;
- validation;
- the differences from the official GNOVA code.

```bash
pip install -r skills/gnova-pathway-covariance/requirements.txt
python skills/gnova-pathway-covariance/gnova_pathway_covariance.py --demo --output /tmp/gpc_demo   # ~5 s
python -m pytest -q                                                                                 # 15 tests, ~30 s
```

The demo simulates an LD panel, genes, gene sets and two GWAS run on separate simulated samples, with covariance planted in one gene set. It then runs the full pipeline. All tests use synthetic data.

`tests/fixtures/official_gnova/` holds the output of the official GNOVA v1 code (https://github.com/xtonyjiang/GNOVA, commit 5e0c460) on synthetic inputs, built by `scripts/make_official_fixture.py`. The tests check this skill against it. The official code itself is not included.

Licence: GPL-3.0, the same as GNOVA and ldsc, whose LD-score windowing this skill reproduces.
