#!/usr/bin/env python3
"""gnova-pathway-covariance: gene-set-stratified genetic covariance between two GWAS (GNOVA), with an empirical
circular-shift null, power, and leave-one-LD-block-out.

  python gnova_pathway_covariance.py --demo --output /tmp/gpc_demo
  python gnova_pathway_covariance.py --sumstats both.tsv.gz --N1 76147 --N2 44368 \
      --bfile 'ref/eur_chr{chr}' --gene-loc NCBI37.3.gene.loc --gmt h.all.gmt --gmt c5.go.bp.gmt \
      --null 200 --output runs/pd_asd

Input sumstats: one tab-separated file with SNP, CHR, BP, A1, A2, Z1, Z2, where Z1 and Z2 are already aligned to the
same effect allele (A1). Only Z1*Z2 and Z^2 enter GNOVA, so the orientation relative to the reference panel does not
matter, but SNPs whose alleles disagree with the panel are dropped. The panel must have genetic positions (cM, bim
column 3) unless --ld-wind-kb is given.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from gpc import annotate, infer, ldscore  # noqa: E402
from gpc.screen import Screen, validate_against_snp_level  # noqa: E402

VERSION = "0.1.0"
AMBIG = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", action="store_true", help="simulate data with one planted gene set and run on it")
    ap.add_argument("--sumstats"); ap.add_argument("--N1", type=float); ap.add_argument("--N2", type=float)
    ap.add_argument("--bfile", help="PLINK prefix; '{chr}' is replaced by the chromosome number")
    ap.add_argument("--gene-loc"); ap.add_argument("--gmt", action="append", default=[])
    ap.add_argument("--chromosomes", default="1-22")
    ap.add_argument("--window-kb", type=float, default=10.0, help="gene window +/- kb (0 = gene body)")
    ap.add_argument("--background", choices=["M1", "M0"], default="M1",
                    help="M1 = all SNPs + all genic SNPs (same window) + set (default); M0 = all SNPs + set")
    ap.add_argument("--maf", type=float, default=0.05, help="reference MAF threshold (GNOVA default 0.05)")
    ap.add_argument("--keep-ambiguous", action="store_true", help="keep A/T and C/G SNPs (dropped by default)")
    ap.add_argument("--ld-wind-cm", type=float, default=1.0); ap.add_argument("--ld-wind-kb", type=float)
    ap.add_argument("--jackknife-blocks", type=int, default=200)
    ap.add_argument("--min-genes", type=int, default=15); ap.add_argument("--max-genes", type=int, default=500)
    ap.add_argument("--min-snps", type=int, default=2000); ap.add_argument("--max-cond", type=float, default=1e4)
    ap.add_argument("--rg-min-h2-z", type=float, default=2.0)
    ap.add_argument("--fdr", type=float, default=0.05, help="FDR threshold for flagging (BH and empirical)")
    ap.add_argument("--exclude-region", action="append", default=[], help="CHR:START-END, repeatable")
    ap.add_argument("--null", type=int, default=0, help="number of circular shifts for the empirical null")
    ap.add_argument("--validate", type=int, default=5, help="gene sets checked against the per-SNP computation")
    ap.add_argument("--lobo-blocks", help="LD block file (CHR START STOP [LOC]); LOBO for BH-FDR hits")
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    if not a.demo:
        miss = [k for k in ("sumstats", "N1", "N2", "bfile", "gene_loc") if getattr(a, k) is None]
        if miss or not a.gmt:
            ap.error("missing: " + ", ".join(["--" + k.replace("_", "-") for k in miss] + ([] if a.gmt else ["--gmt"])))
    return a


def chroms(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-"); out += list(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def log(msg, fh):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"; print(line, flush=True); fh.write(line + "\n"); fh.flush()


def run(a):
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    fh = open(out / "run.log", "w"); t0 = time.time()
    if a.demo:
        from gpc.simulate import simulate
        truth = simulate(out / "demo_input", seed=1)
        a.sumstats = str(out / "demo_input/sumstats.tsv.gz"); a.N1, a.N2 = truth["N1"], truth["N2"]
        a.bfile = str(out / "demo_input/ref_chr{chr}"); a.gene_loc = str(out / "demo_input/genes.loc")
        a.gmt = [str(out / "demo_input/sets.gmt")]; a.chromosomes = "1-2"; a.min_snps = 50; a.jackknife_blocks = 100
        a.lobo_blocks = str(out / "demo_input/ld_blocks.tsv"); a.null = a.null or 50
        log(f"demo: simulated data in {out / 'demo_input'}; planted set {truth['planted_set']}", fh)
    params = {k: v for k, v in vars(a).items()}
    ss = pd.read_csv(a.sumstats, sep="\t", dtype={"SNP": str, "A1": str, "A2": str})
    need = {"SNP", "CHR", "BP", "A1", "A2", "Z1", "Z2"}
    if not need <= set(ss.columns):
        sys.exit(f"sumstats needs columns {sorted(need)}; found {list(ss.columns)}")
    ss = ss.drop_duplicates("SNP", keep=False)
    counts = {"sumstats_rows": int(len(ss))}
    ss = ss[np.isfinite(ss.Z1) & np.isfinite(ss.Z2)]
    ss["CHR"] = ss.CHR.astype(str).str.replace("chr", "", regex=False)
    genes = annotate.read_gene_loc(a.gene_loc)
    sets = {}
    for g in a.gmt:
        sets.update(annotate.read_gmt(g))
    log(f"{len(sets):,} gene sets from {len(a.gmt)} GMT file(s); {len(genes):,} genes in {a.gene_loc}", fh)
    pad = int(a.window_kb * 1000)
    # ---- per chromosome: match to panel, LD scores
    keep_rows, Ls, ULs, unit_all, labels_off = [], [], [], [], 0
    n_dropped = {"not_in_panel": 0, "allele_mismatch": 0, "ambiguous": 0, "maf": 0}
    for c in chroms(a.chromosomes):
        pref = a.bfile.replace("{chr}", str(c))
        if not Path(pref + ".bed").exists():
            log(f"chr{c}: no panel file {pref}.bed, skipped", fh); continue
        bim = ldscore.read_bim(pref); bim["row"] = np.arange(len(bim))
        s = ss[ss.CHR == str(c)].merge(bim[["SNP", "CM", "BP", "A1", "A2", "row"]], on="SNP", suffixes=("", "_ref"))
        n_dropped["not_in_panel"] += int((ss.CHR == str(c)).sum() - len(s))
        same = ((s.A1.str.upper() == s.A1_ref.str.upper()) & (s.A2.str.upper() == s.A2_ref.str.upper())) | \
               ((s.A1.str.upper() == s.A2_ref.str.upper()) & (s.A2.str.upper() == s.A1_ref.str.upper()))
        n_dropped["allele_mismatch"] += int((~same).sum()); s = s[same]
        if not a.keep_ambiguous:
            amb = [(x.upper(), y.upper()) in AMBIG for x, y in zip(s.A1, s.A2)]
            n_dropped["ambiguous"] += int(np.sum(amb)); s = s[~np.array(amb, bool)]
        s = s.sort_values("row")
        X8 = ldscore.read_bed(pref, rows=s.row.values)
        maf = ldscore.maf_from_genotypes(X8); ok = maf >= a.maf
        n_dropped["maf"] += int((~ok).sum()); s = s[ok]; X8 = X8[ok]
        if len(s) == 0:
            continue
        if a.ld_wind_kb is None and not (s.CM.values > 0).any():
            sys.exit(f"chr{c}: the panel has no genetic positions (bim column 3 is 0); add cM or pass --ld-wind-kb")
        coord = s.BP_ref.values / 1000.0 if a.ld_wind_kb is not None else s.CM.values
        wind = a.ld_wind_kb if a.ld_wind_kb is not None else a.ld_wind_cm
        unit, ugenes = annotate.build_units(np.full(len(s), str(c)), s.BP_ref.values, genes, pad)
        genic = (unit >= 0).astype(float)[:, None]
        L, U, lab = ldscore.compute_ld_scores(X8, coord, dense=genic, units=unit, ld_wind_cm=wind)
        unit_all.append((unit, ugenes, labels_off))
        Ls.append(L); ULs.append((U, labels_off)); keep_rows.append(s); labels_off += len(ugenes)
        log(f"chr{c}: {len(s):,} SNPs, {len(ugenes):,} gene units, LD done", fh)
    if not keep_rows:
        sys.exit("no SNPs left after matching to the panel")
    S = pd.concat(keep_rows, ignore_index=True); n = len(S)
    unit = np.concatenate([np.where(u >= 0, u + off, -1) for u, _, off in unit_all])
    ugenes = [g for _, gl, _ in unit_all for g in gl]
    import scipy.sparse as sp
    blocks_ = []
    for U, off in ULs:
        Uc = U.tocoo(); blocks_.append(sp.csr_matrix((Uc.data, (Uc.row, Uc.col + off)), shape=(U.shape[0], labels_off)))
    Lu = sp.vstack(blocks_).tocsr(); L = np.vstack(Ls).clip(min=0)
    M, info = annotate.membership(ugenes, genes, sets)
    names = list(sets)
    counts.update({"snps_analysed_before_exclusion": n, **{f"dropped_{k}": v for k, v in n_dropped.items()},
                   "gene_units": int(labels_off), "gene_sets": len(names),
                   "prop_snps_genic": float((unit >= 0).mean())})
    # ---- region exclusion (regression SNPs only)
    mask = np.ones(n, bool)
    for reg in a.exclude_region:
        cc, rng_ = reg.split(":"); lo, hi = (int(x) for x in rng_.replace(",", "").split("-"))
        mask &= ~((S.CHR.values == cc.replace("chr", "")) & (S.BP_ref.values >= lo) & (S.BP_ref.values <= hi))
    counts["snps_regression"] = int(mask.sum())
    zx, zy = S.Z1.values[mask].astype(float), S.Z2.values[mask].astype(float)
    bg = [("BASE", np.ones(mask.sum(), bool), L[mask, 0])]
    if a.background == "M1":
        bg.append(("GENIC", unit[mask] >= 0, L[mask, 1]))
    scr = Screen(zx, zy, a.N1, a.N2, L[mask, 0], bg, unit[mask], Lu[mask], M, nblock=a.jackknife_blocks)
    gw = scr.genomewide(); gw["params"] = {k: v for k, v in params.items() if k != "demo"}
    res, rho_blocks = scr.run(names)
    log(f"screen: {len(res):,} gene sets estimated; genome-wide rho {gw['genomewide']['rho']:.4g} "
        f"(SE {gw['genomewide']['se_rho']:.3g}, P {gw['genomewide']['p']:.3g})", fh)
    r = infer.assemble(res, info, a.min_genes, a.max_genes, a.min_snps, a.max_cond, a.rg_min_h2_z)
    if a.validate:
        v = validate_against_snp_level(scr, names, r[r.eligible].reset_index(drop=True), a.validate, a.seed)
        v.to_csv(out / "validation_aggregated_vs_snp_level.tsv", sep="\t", index=False)
        counts["validation_max_abs_dz_unclipped"] = float(v[~v.clipped_LD].abs_dz.max()) if len(v) else None
        counts["validation_max_abs_dz_clipped"] = float(v[v.clipped_LD].abs_dz.max()) if len(v) else None
        log(f"validation vs per-SNP GNOVA ({len(v) // 2} sets): max |dz| unclipped "
            f"{counts['validation_max_abs_dz_unclipped']:.2g}, clipped {counts['validation_max_abs_dz_clipped']:.2g}", fh)
    pw = infer.power(r, gw["genomewide"]["h2_1"], gw["genomewide"]["h2_2"])
    r = r.merge(pw, on="gene_set", how="left")
    status = {"screen": "PRODUCED", "calibration": "SKIPPED (--null 0)", "lobo": "SKIPPED (no --lobo-blocks)"}
    if a.null:
        idx = [names.index(g) for g in r[r.eligible].gene_set]
        nl = scr.null(names, idx, a.null, a.seed + 1, progress=lambda i, k: log(f"null shift {i}/{k}", fh) if i % 10 == 0 or i == k else None)
        nl.to_csv(out / "null_shifts.tsv.gz", sep="\t", index=False, float_format="%.6g")
        cal, pc = infer.calibrate(r, nl)
        cal.to_csv(out / "calibration.tsv", sep="\t", index=False)
        r = r.merge(pc, on="gene_set", how="left"); status["calibration"] = "PRODUCED"
    else:
        r["fdr_empirical"] = np.nan
    r["flag_bh"] = r.fdr_bh < a.fdr
    r["flag_calibrated"] = r.flag_bh & (r.fdr_empirical < a.fdr)
    if a.lobo_blocks:
        hits = r[r.flag_bh]
        if len(hits):
            lb = pd.read_csv(a.lobo_blocks, sep=r"\s+"); lb["CHR"] = lb.CHR.astype(str).str.replace("chr", "", regex=False)
            if "LOC" not in lb:
                lb["LOC"] = np.arange(len(lb)) + 1
            bos = np.full(n, -1)
            for b in lb.itertuples():
                bos[(S.CHR.values == b.CHR) & (S.BP_ref.values >= b.START) & (S.BP_ref.values <= b.STOP)] = b.LOC
            parts = []
            for g in hits.gene_set:
                d = infer.lobo(scr, names.index(g), bos[mask]); d.insert(0, "gene_set", g); parts.append(d)
            pd.concat(parts).to_csv(out / "lobo.tsv", sep="\t", index=False)
            status["lobo"] = f"PRODUCED ({len(hits)} BH-FDR hits)"
        else:
            status["lobo"] = "SKIPPED (no BH-FDR hit)"
    cols = ["gene_set", "n_genes_in_set", "n_genes_in_universe", "n_snps_analysed", "prop_snps", "eligible",
            "exclusion_reason", "rho", "se_rho", "ci95_lo", "ci95_hi", "p_rho", "fdr_bh", "p_bonferroni", "fdr_empirical",
            "flag_bh", "flag_calibrated", "direction", "beta_conditional", "se_beta", "p_beta", "rho_overlap_corrected",
            "h2_1", "se_h2_1", "h2_2", "se_h2_2", "rg", "se_rg", "rg_status", "cond_S", "n_jackknife_blocks_with_snps",
            "mdc_nominal", "mdc_bonferroni", "mdc_nominal_as_rg", "mdc_bonferroni_as_rg", "status"]
    r = r[[c for c in cols if c in r.columns]].sort_values("p_rho")
    r.to_csv(out / "gene_set_results.tsv", sep="\t", index=False)
    (out / "genomewide.json").write_text(json.dumps(gw, indent=1, default=float))
    np.savez_compressed(out / "rho_jackknife_blocks.npz", names=np.array(list(rho_blocks)),
                        blocks=np.array(list(rho_blocks.values())))
    e = r[r.eligible]
    summary = {"version": VERSION, "counts": counts, "status": status,
               "n_eligible": int(len(e)), "n_bh_fdr": int(e.flag_bh.sum()), "n_bonferroni": int((e.p_bonferroni < 0.05).sum()),
               "n_calibrated": int(e.flag_calibrated.sum()) if a.null else None,
               "min_p": float(e.p_rho.min()) if len(e) else None,
               "median_mdc_nominal_as_rg": float(np.nanmedian(e.mdc_nominal_as_rg)) if len(e) else None,
               "runtime_s": round(time.time() - t0, 1)}
    (out / "result.json").write_text(json.dumps(summary, indent=1, default=float))
    write_report(out, gw, e, r, summary, a)
    log(f"done: {summary['n_eligible']} eligible, {summary['n_bh_fdr']} BH-FDR, calibrated {summary['n_calibrated']}; "
        f"{summary['runtime_s']} s", fh)
    return summary


def write_report(out, gw, e, r, s, a):
    g = gw["genomewide"]
    lines = [f"# Gene-set genetic covariance (GNOVA) - gnova-pathway-covariance {VERSION}", "",
             f"- SNPs in regression: {s['counts']['snps_regression']:,}; gene sets: {len(r):,}; eligible: {s['n_eligible']:,}",
             f"- Genome-wide: rho = {g['rho']:.4g} (SE {g['se_rho']:.3g}, P = {g['p']:.3g}); rg = {g['corr']:.3g} "
             f"(SE {g['se_corr']:.3g}); h2: {g['h2_1']:.3g} / {g['h2_2']:.3g}",
             f"- BH FDR < {a.fdr}: {s['n_bh_fdr']}; Bonferroni: {s['n_bonferroni']}; "
             f"BH and empirical FDR < {a.fdr}: {s['n_calibrated'] if s['n_calibrated'] is not None else 'not run (--null 0)'}",
             f"- Median minimum detectable rg (80% power, nominal alpha): {s['median_mdc_nominal_as_rg']:.3g}", "",
             "Sections: " + "; ".join(f"{k}: {v}" for k, v in s["status"].items()), "",
             "## Top 15 eligible gene sets", "",
             "| gene set | SNPs | rho | SE | P | BH FDR | empirical FDR | rg |", "|---|---|---|---|---|---|---|---|"]
    for x in e.head(15).itertuples():
        lines.append(f"| {x.gene_set} | {x.n_snps_analysed:,} | {x.rho:.3g} | {x.se_rho:.3g} | {x.p_rho:.3g} | "
                     f"{x.fdr_bh:.3g} | {x.fdr_empirical:.3g} | {'' if pd.isna(x.rg) else f'{x.rg:.3g}'} |")
    lines += ["", "## How to read this", "",
              "- rho (total covariance) is the covariance carried by all SNPs in the set's gene windows, including the "
              "share expected from the genome-wide background. When the genome-wide covariance is non-zero, most sets will "
              "show non-zero rho in proportion to their size. beta_conditional / p_beta tests whether the set carries more "
              "per-SNP covariance than the background model predicts (set-specific concentration).",
              "- rho is carried by the SNPs within the gene window of the set, on the observed "
              "scale; it is not evidence of shared causal variants or genes.",
              "- Without an empirical null (--null), jackknife P values can be anti-conservative for sets whose SNPs fall in "
              "few jackknife blocks. Use the empirical FDR for claims.",
              "- rg is shown only when both set heritabilities are positive with h2/SE >= the --rg-min-h2-z threshold.",
              "- Region exclusion removes regression SNPs; LD scores are not recomputed."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run(parse_args())
