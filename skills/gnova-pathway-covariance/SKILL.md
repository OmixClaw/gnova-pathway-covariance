---
name: gnova-pathway-covariance
description: >-
  Gene-set (pathway) stratified genetic covariance between two GWAS with GNOVA, run locally from summary statistics
  and a PLINK LD panel: one model per gene set (all-SNP + genic background + set), a corrected genomic block jackknife
  shared by all annotations, total and conditional covariance, per-set heritabilities and rg only when both are
  reliable, an empirical circular-shift null with permutation FDR, minimum detectable covariance (power), and
  leave-one-LD-block-out for hits. LD scores reproduce ldsc/GNOVA exactly; estimates reproduce the official GNOVA code.
  Use when asked whether two traits share genetic covariance concentrated in particular pathways, gene sets or
  gene-based annotations, or to calibrate such a screen.
license: GPL-3.0
compatibility: "Python >= 3.10 with numpy, scipy, pandas; no network access; no external binaries"
metadata:
  version: "0.1.0"
  author: OmixClaw
  domain: statistical-genetics
  tags: [gwas, genetic-covariance, gnova, pathway, gene-set, cross-trait, ldsc]
  inputs:
    - name: sumstats
      type: file
      format: [tsv, gz]
      description: One file with SNP, CHR, BP, A1, A2, Z1, Z2 (both Z aligned to A1), same genome build as the panel
      required: true
    - name: bfile
      type: file
      format: [plink-bed]
      description: PLINK 1 LD panel of the GWAS ancestry, per chromosome ('{chr}' placeholder), cM in bim column 3
      required: true
    - name: gene_loc
      type: file
      format: [tsv]
      description: Gene locations (MAGMA gene.loc layout ID CHR START STOP ...), same build and gene IDs as the GMT
      required: true
    - name: gmt
      type: file
      format: [gmt]
      description: One or more gene-set files
      required: true
  outputs:
    - {name: gene_set_results, type: file, format: [tsv], description: every gene set including ineligible ones with the reason}
    - {name: genomewide, type: file, format: [json], description: genome-wide and background-model estimates}
    - {name: calibration, type: file, format: [tsv], description: observed vs circular-shift null by jackknife-block bin}
    - {name: null_shifts, type: file, format: [tsv.gz], description: per-shift null estimates}
    - {name: lobo, type: file, format: [tsv], description: leave-one-LD-block-out for BH-FDR hits}
    - {name: report, type: file, format: [md], description: summary and how to read it}
---

# gnova-pathway-covariance

## What it does
For each gene set P it fits GNOVA (Lu et al. 2017) in its own model {BASE, GENIC, P} and reports:

- **rho**: total genetic covariance carried by the SNPs in P's gene windows (observed scale). It includes the share expected from the genome-wide background, so when the traits correlate genome-wide most sets show non-zero rho.
- **beta_conditional / p_beta**: whether P carries more per-SNP covariance than the background predicts. This is the set-specific test.
- **h2_1, h2_2, rg**: rg is reported only when both set heritabilities are > 0 with h2/SE ≥ 2 (`--rg-min-h2-z`).
- BH FDR across eligible sets, Bonferroni, and minimum detectable covariance at 80% power (also expressed as rg).
- With `--null N`: N circular shifts of Z2 along the genome. These keep LD, heritability and gene-set overlap but remove true cross-trait covariance. The output gives a calibration table and a permutation FDR (`fdr_empirical`). `flag_calibrated` requires both BH FDR and empirical FDR below `--fdr`.
- With `--lobo-blocks`: leave-one-LD-block-out for BH-FDR hits, to show when one locus drives a set.

## How to run
```bash
python skills/gnova-pathway-covariance/gnova_pathway_covariance.py --demo --output /tmp/gpc_demo
python skills/gnova-pathway-covariance/gnova_pathway_covariance.py \
  --sumstats traits.tsv.gz --N1 76147 --N2 44368 --bfile 'ref/1000G.EUR.{chr}' \
  --gene-loc NCBI37.3.gene.loc --gmt h.all.v2026.1.Hs.entrez.gmt --gmt c5.go.bp.v2026.1.Hs.entrez.gmt \
  --null 200 --lobo-blocks ld_blocks.tsv --output runs/traitA_traitB
```

Gene IDs in the GMT must match column 1 of the gene-location file; the example uses Entrez IDs for both.

Settings are flags, and their defaults are the ones the method was validated with: ±10 kb windows, 15–500 genes, ≥ 2,000 SNPs, cond(S) < 1e4, 200 jackknife blocks, reference MAF ≥ 0.05, 1 cM LD window and seed 20261217. Choose them before you look at results.

## Rules the agent must follow
1. Do not interpret significant covariance as shared causal variants, genes or mechanisms.
2. Claims need `flag_calibrated`: run with `--null` of at least 200. The smallest attainable empirical FDR is 1/(n_shifts + 1) divided by the number of hits, so with 20 shifts a single top hit cannot get below 0.048.
3. Do not report rg when `rg_status` is not `reported`.
4. Report every gene set, including ineligible ones, and give the exclusion reason.
5. Look at the LOBO output for every hit. If dropping one LD block removes the signal, the result reflects that locus rather than the gene set.
6. Region exclusion (`--exclude-region`) removes regression SNPs only; LD scores are not recomputed. Say so when you report it.
7. When power is low, say so. Report the median `mdc_nominal_as_rg`: if it is above 1, a null result does not exclude sharing.

## Validation
- **Tests.** `python -m pytest -q` runs 15 tests on synthetic data only:
  - LD scores: equal to a brute-force calculation, and to the official GNOVA LD output within 1e-9.
  - Stratified and genome-wide estimates in `mode="official"`: equal to the stored output of the official GNOVA v1 code (xtonyjiang/GNOVA 5e0c460) within a relative difference of 1e-6.
  - Unit aggregation: equal to the per-SNP computation within 1e-9.
  - Unit membership: equal to direct interval checks.
  - BH, empirical FDR, eligibility, rg rule and power formula: checked by hand.
  - Simulation, planted set: the planted gene set ranks first by both rho and beta, and its rg is recovered.
  - Simulation, no covariance: no calibrated hits.
- **Real data** (PD × ASD, 1000G EUR, 4.27 M SNPs; recorded in the analysis that produced this skill):
  - Official GNOVA estimates: matched within a relative difference of 4.3e-13 given the same LD scores, and within 1.3e-7 with this engine's LD scores.
  - Official `ldsc --l2`: maximum difference 0.0005, which is ldsc's 3-decimal rounding.
  - Aggregated against per-SNP GNOVA: maximum |dz| 1.3e-15 (6.6e-6 with GNOVA's per-SNP clipping of negative LD).

## Differences from the official GNOVA code
The official v1 code cuts each annotation's own SNPs into 200 chunks. That gives no valid jackknife covariance between annotations. It also uses inv(S) where inv(S)ᵀ is needed, and its weighted-regression h² can come out negative or produce rg > 1 (see `tests/fixtures/official_gnova/official_strat.txt`). The default `fixed` mode instead uses:
- genomic blocks shared by every annotation;
- the GNOVA-2.0 moment h²;
- a jackknifed rg.

`core.estimate(mode="official")` reproduces the official numbers exactly when needed.

## Known limits
- Observed scale, with N supplied by the user.
- The overlap term `rho_overlap_corrected` is reported as a sensitivity analysis only.
- MAF ≥ 0.05 SNPs only.
- A small panel adds noise to the LD scores of small sets.
- Jackknife P values are anti-conservative in the tail under the circular-shift null. In the PD × ASD data, null P < 1e-3 occurred in 0.29% of sets overall (0.1% expected), and the excess was largest for sets whose SNPs fall in few jackknife blocks (0.56% in 10–24 blocks, 0.14% in ≥ 50). Use the empirical FDR.

## References
Lu Q, et al. A powerful approach to estimating annotation-stratified genetic covariance via GWAS summary statistics. *Am J Hum Genet* 2017;101:939–964.
