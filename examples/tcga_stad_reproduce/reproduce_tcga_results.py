#!/usr/bin/env python3
"""Reproduce the TCGA-STAD results reported in the TMAplex manuscript from processed cohort tables.

Reads only de-identified, open-access TCGA-STAD processed tables in ``examples/tcga_stad_reproduce/data/``:
* ``tcga_stad_patient_readouts.csv`` — patient-level virtual spatial proteomic readouts (n = 375)
* ``tcga_stad_clinical.csv``         — public TCGA-STAD clinicomolecular annotations and fixed 5-fold split
* ``tcga_stad_he_summary.npz``       — patient-level MUSK H&E summary embeddings (for low-dim H&E baselines)

Reproduces:
1. Fig. 2d — Diffuse vs intestinal Lauren histology: virtual E-cadherin & beta-catenin (n = 221)
2. Supplementary Table 3e — MSI-H cytotoxic T-cell enrichment: virtual CD8a logistic OR (n = 236)
3. Supplementary Fig. 4d & Table 4f — 5-fold CV classification of MSI-H (n = 246) & 4 molecular subtypes (n = 322)
4. Supplementary Fig. 4b & Table 4d — 5-fold CV low-dimensional Cox survival for OS (n = 363), DSS (n = 351), PFI (n = 364)
5. Fig. 3c — TileFuse out-of-fold risk tertile Kaplan-Meier OS stratification (n = 363, low vs mid-high)
6. Fig. 4e — Spatial niche 3-4 interface fraction with OS (n = 363 unadjusted; n = 359 stage-adjusted) and pN+ (n = 341)
7. Fig. 4f — Epithelial adhesion (virtual E-cadherin & beta-catenin) with heavy nodal burden pN2-3 (n = 341)
8. Fig. 5c & Supplementary Table 7 — T-cell spatial axis: log(FOXP3/CD8a) and virtual CD8a with pN2-3 (n = 341)
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
SUBTYPE_CLASSES = ["EBV", "MSI", "GS", "CIN"]


# ------------------------------------------------ low-dimensional CV primitives (Methods)

@dataclass
class FoldTransform:
    median: np.ndarray
    scaler: StandardScaler
    pca: PCA | None = None

    @classmethod
    def fit(cls, x: np.ndarray, n_components: int | None = None):
        x = np.asarray(x, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(np.isfinite(x), x, np.nan), axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        a = np.where(np.isfinite(x), x, med)
        scaler = StandardScaler().fit(a)
        pca = None
        if n_components is not None:
            nc = max(1, min(n_components, len(x) - 1, x.shape[1]))
            pca = PCA(n_components=nc, svd_solver="randomized", random_state=0).fit(scaler.transform(a))
        return cls(med, scaler, pca)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, float)
        a = self.scaler.transform(np.where(np.isfinite(x), x, self.median))
        return self.pca.transform(a) if self.pca is not None else a


class RidgeCox:
    """Breslow partial-likelihood Cox model with L2 penalty (lambda = 0.1)."""

    def __init__(self, penalty: float = 0.1):
        self.penalty = float(penalty)

    def fit(self, x: np.ndarray, t: np.ndarray, e: np.ndarray):
        order = np.argsort(-np.asarray(t, float), kind="stable")
        xs = np.asarray(x, float)[order]
        ts = np.asarray(t, float)[order]
        es = np.asarray(e, int)[order]
        ends = np.r_[np.flatnonzero(ts[:-1] != ts[1:]), len(ts) - 1]
        starts = np.r_[0, ends[:-1] + 1]
        rep_ends = np.repeat(ends, ends - starts + 1)
        n_ev = float(es.sum())

        def obj(beta):
            eta = xs @ beta
            shift = float(eta.max())
            w = np.exp(eta - shift)
            cum = w.cumsum()
            den = np.maximum(cum[rep_ends], np.finfo(float).tiny)
            logden = shift + np.log(den)
            wx = (w[:, None] * xs).cumsum(axis=0)[rep_ends] / den[:, None]
            loss = -np.sum(es * (eta - logden)) / n_ev + 0.5 * self.penalty * float(beta @ beta)
            grad = -(es[:, None] * (xs - wx)).sum(axis=0) / n_ev + self.penalty * beta
            return float(loss), grad

        opt = minimize(obj, np.zeros(xs.shape[1]), jac=True, method="L-BFGS-B",
                       options={"maxiter": 400, "ftol": 1e-10, "gtol": 1e-7})
        if not opt.success:
            raise RuntimeError(f"RidgeCox did not converge: {opt.message}")
        self.coef_ = opt.x
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, float) @ self.coef_


def harrell_c(time: np.ndarray, risk: np.ndarray, event: np.ndarray) -> float:
    from lifelines.utils import concordance_index

    return float(concordance_index(time, -np.asarray(risk, float), event))


def logit_univariate(y: np.ndarray, x: np.ndarray, unit: float, folds: np.ndarray | None = None) -> dict:
    import statsmodels.api as sm

    xs = np.asarray(x, float) / unit
    cols = [xs, np.ones(len(xs))]
    if folds is not None:
        f = np.asarray(folds, int)
        cols += [(f == v).astype(float) for v in sorted(set(f))[1:]]
    X = np.column_stack(cols)
    fit = sm.GLM(np.asarray(y, int), X, family=sm.families.Binomial()).fit(maxiter=300, tol=1e-10)
    b = float(fit.params[0])
    se = float(np.sqrt(fit.cov_params()[0, 0]))
    return {
        "n": int(len(y)),
        "events": int(np.sum(y)),
        "or": float(np.exp(b)),
        "ci_low": float(np.exp(b - 1.96 * se)),
        "ci_high": float(np.exp(b + 1.96 * se)),
        "p": float(fit.pvalues[0]),
    }


def cox_efron(time: np.ndarray, event: np.ndarray, x: np.ndarray, unit: float,
              stage: np.ndarray | None = None) -> dict:
    from statsmodels.duration.hazard_regression import PHReg

    xs = np.asarray(x, float) / unit
    X = xs[:, None]
    if stage is not None:
        obs = sorted(set(stage))
        X = np.column_stack([X] + [(stage == s).astype(float) for s in obs[1:]])
    m = PHReg(np.asarray(time, float), X, status=np.asarray(event, int), ties="efron")
    fit = m.fit(disp=0, maxiter=100)
    b, se, p = float(fit.params[0]), float(fit.bse[0]), float(fit.pvalues[0])
    z = 1.959963984540054
    return {
        "n": int(len(time)),
        "events": int(np.sum(event)),
        "hr": float(np.exp(b)),
        "ci_low": float(np.exp(b - z * se)),
        "ci_high": float(np.exp(b + z * se)),
        "p": p,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(HERE / "outputs"))
    a = ap.parse_args()

    ddir = Path(a.data_dir)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    readouts = pd.read_csv(ddir / "tcga_stad_patient_readouts.csv")
    clin = pd.read_csv(ddir / "tcga_stad_clinical.csv")
    with np.load(ddir / "tcga_stad_he_summary.npz", allow_pickle=False) as z:
        he_cases = z["case_id"].astype(str).tolist()
        he_mat = z["he_mean_sd"].astype(np.float64)
    he_map = {c: he_mat[i] for i, c in enumerate(he_cases)}

    df = clin.merge(readouts, on="case_id", how="inner").sort_values("case_id").reset_index(drop=True)
    he_all = np.stack([he_map[c] for c in df["case_id"]])
    markers = [c[:-6] for c in readouts.columns if c.endswith("__mean") and not c.startswith("immune_score")]
    ab_cols = [f"{mk}__{st}" for mk in markers for st in ("mean", "p90", "sd")]
    prot_all = df[ab_cols].to_numpy(np.float64)

    results: dict = {}
    table_rows: list[dict] = []

    # 1. Fig. 2d — Lauren diffuse vs intestinal
    laur = df[df["lauren"].isin(["Diffuse", "Intestinal"])]
    dif = laur[laur["lauren"] == "Diffuse"]
    inte = laur[laur["lauren"] == "Intestinal"]
    p_ecad = float(mannwhitneyu(dif["E-Cadherin__mean"], inte["E-Cadherin__mean"], alternative="two-sided").pvalue)
    p_bcat = float(mannwhitneyu(dif["B-Catenin1__mean"], inte["B-Catenin1__mean"], alternative="two-sided").pvalue)
    results["fig2d_lauren"] = {"n": int(len(laur)), "n_diffuse": int(len(dif)), "n_intestinal": int(len(inte)),
                               "ecad_p": p_ecad, "bcat_p": p_bcat}
    table_rows.append({"panel": "Fig. 2d", "analysis": "Lauren Diffuse vs Intestinal: virtual E-cadherin",
                       "n": int(len(laur)), "reproduced": f"P = {p_ecad:.2e}", "manuscript": "P = 1.7e-12"})
    table_rows.append({"panel": "Fig. 2d", "analysis": "Lauren Diffuse vs Intestinal: virtual beta-catenin",
                       "n": int(len(laur)), "reproduced": f"P = {p_bcat:.2e}", "manuscript": "P = 1.7e-10"})

    # 2. Supplementary Table 3e — MSI-H virtual CD8a fold-stratified logistic OR (n = 236 OS-evaluable MSI subset)
    msi_236 = df[df["msi_os_evaluable"].astype(bool)]
    r_cd8_msi = logit_univariate(msi_236["msi_status"].to_numpy(int), msi_236["CD8a__mean"].to_numpy(float),
                                 0.1, folds=msi_236["fold"].to_numpy(int))
    results["supp_table3e_msi_cd8a"] = r_cd8_msi
    table_rows.append({"panel": "Supp. Table 3e", "analysis": "MSI-H enrichment: virtual CD8a (OR per 0.1)",
                       "n": r_cd8_msi["n"],
                       "reproduced": f"OR = {r_cd8_msi['or']:.2f} ({r_cd8_msi['ci_low']:.2f}-{r_cd8_msi['ci_high']:.2f}), P = {r_cd8_msi['p']:.2e}",
                       "manuscript": "OR = 3.48 (2.03-5.99), P = 6.5e-06"})

    # 3. Supplementary Fig. 4d & Table 4f — MSI-H (n = 246) & 4 molecular subtypes (n = 322) 5-fold CV
    for task_name, mask, is_multiclass, ms_he, ms_vp in [
        ("msi_h", df["msi_status"].isin([0, 1]).to_numpy(), False, "0.723 / 0.730", "0.818 / 0.827"),
        ("molecular_subtype", df["molecular_subtype"].isin(SUBTYPE_CLASSES).to_numpy(), True, "0.740 / 0.723", "0.794 / 0.784"),
    ]:
        sub = df[mask].reset_index(drop=True)
        h_sub, p_sub = he_all[mask], prot_all[mask]
        folds = sub["fold"].to_numpy(int)
        y = (sub["molecular_subtype"].map({c: i for i, c in enumerate(SUBTYPE_CLASSES)}).to_numpy(int)
             if is_multiclass else sub["msi_status"].to_numpy(int))
        arm_res = {}
        for arm_name, x_raw, n_pca in [("he_only", h_sub, 16), ("virtual_proteins", p_sub, None)]:
            oof = np.zeros((len(y), 4) if is_multiclass else len(y), float)
            f_scores = []
            for k in range(5):
                tr, te = folds != k, folds == k
                tf = FoldTransform.fit(x_raw[tr], n_pca)
                clf = LogisticRegression(C=1.0, class_weight="balanced", solver="lbfgs",
                                         max_iter=2000, tol=1e-7, random_state=0).fit(tf.transform(x_raw[tr]), y[tr])
                prob = clf.predict_proba(tf.transform(x_raw[te]))
                oof[te] = prob if is_multiclass else prob[:, 1]
                if is_multiclass:
                    f_scores.append(float(np.mean([roc_auc_score(y[te] == c, prob[:, c]) for c in range(4)])))
                else:
                    f_scores.append(float(roc_auc_score(y[te], oof[te])))
            pooled = (float(np.mean([roc_auc_score(y == c, oof[:, c]) for c in range(4)]))
                      if is_multiclass else float(roc_auc_score(y, oof)))
            arm_res[arm_name] = {"fold_mean_auc": float(np.mean(f_scores)), "pooled_oof_auc": pooled}
        results[f"sfig4d_{task_name}"] = {"n": int(len(y)), **arm_res}
        table_rows.append({
            "panel": "Supp. Fig. 4d",
            "analysis": f"{task_name} 5-fold CV (mean / pooled AUC): H&E -> Virtual",
            "n": int(len(y)),
            "reproduced": (f"H&E {arm_res['he_only']['fold_mean_auc']:.3f} / {arm_res['he_only']['pooled_oof_auc']:.3f} -> "
                           f"Virtual {arm_res['virtual_proteins']['fold_mean_auc']:.3f} / {arm_res['virtual_proteins']['pooled_oof_auc']:.3f}"),
            "manuscript": f"H&E {ms_he} -> Virtual {ms_vp}",
        })

    # 4. Supplementary Fig. 4b & Table 4d — Low-dimensional Cox 5-fold CV (OS, DSS, PFI)
    surv_specs = [
        ("os", "OS", "0.585 -> 0.607 (virtual 0.608)"),
        ("dss", "DSS", "0.645 -> 0.655 (virtual 0.668)"),
        ("pfi", "PFI", "0.579 -> 0.580 (virtual 0.595)"),
    ]
    for ep, label, ms_txt in surv_specs:
        mask = df[f"{ep}_eligible"].astype(bool).to_numpy()
        sub = df[mask].reset_index(drop=True)
        h_sub, p_sub = he_all[mask], prot_all[mask]
        folds = sub["fold"].to_numpy(int)
        t_days = sub[f"{ep}_days"].to_numpy(float)
        ev = sub[f"{ep}_event"].to_numpy(int)
        oof_arms = {k: np.zeros(len(sub)) for k in ("he_only", "he_plus_virtual", "virtual_only")}
        for k in range(5):
            tr, te = folds != k, folds == k
            th = FoldTransform.fit(h_sub[tr], 16)
            tp = FoldTransform.fit(p_sub[tr], None)
            Htr, Hte = th.transform(h_sub[tr]), th.transform(h_sub[te])
            Ptr, Pte = tp.transform(p_sub[tr]), tp.transform(p_sub[te])
            for arm_name, Xtr, Xte in [
                ("he_only", Htr, Hte),
                ("he_plus_virtual", np.c_[Htr, Ptr], np.c_[Hte, Pte]),
                ("virtual_only", Ptr, Pte),
            ]:
                oof_arms[arm_name][te] = RidgeCox(0.1).fit(Xtr, t_days[tr], ev[tr]).predict(Xte)
        ep_res = {}
        for arm_name, pred in oof_arms.items():
            f_c = [harrell_c(t_days[folds == k], pred[folds == k], ev[folds == k]) for k in range(5)]
            ep_res[arm_name] = {"fold_mean_c": float(np.mean(f_c)), "pooled_oof_c": harrell_c(t_days, pred, ev)}
        results[f"sfig4b_{ep}"] = {"n": int(len(sub)), "events": int(ev.sum()), **ep_res}
        table_rows.append({
            "panel": "Supp. Fig. 4b",
            "analysis": f"Low-dim Cox 5-fold mean C-index ({label})",
            "n": int(len(sub)),
            "reproduced": (f"{ep_res['he_only']['fold_mean_c']:.3f} -> {ep_res['he_plus_virtual']['fold_mean_c']:.3f} "
                           f"(virtual {ep_res['virtual_only']['fold_mean_c']:.3f})"),
            "manuscript": ms_txt,
        })

    # 5. Fig. 3c — TileFuse OOF risk tertiles (low vs mid-high, log-rank test)
    if "tilefuse_os_low_risk" in df.columns:
        from lifelines.statistics import logrank_test

        os_sub = df[df["os_eligible"].astype(bool) & df["tilefuse_os_low_risk"].notna()].copy()
        t_os = os_sub["os_months"].to_numpy(float)
        e_os = os_sub["os_event"].to_numpy(int)
        low_m = os_sub["tilefuse_os_low_risk"].astype(int).to_numpy() == 1
        lr_p = float(logrank_test(t_os[low_m], t_os[~low_m], e_os[low_m], e_os[~low_m]).p_value)
        results["fig3c_tilefuse_km"] = {"n": int(len(os_sub)), "n_low_risk": int(low_m.sum()),
                                        "n_mid_high_risk": int((~low_m).sum()), "logrank_p": lr_p}
        table_rows.append({"panel": "Fig. 3c", "analysis": "TileFuse OOF OS risk tertiles (low vs mid-high, log-rank)",
                           "n": int(len(os_sub)), "reproduced": f"P = {lr_p:.2e}", "manuscript": "P = 1.1e-04"})

    # 6. Fig. 4e — Niche 3-4 interface with OS (unadjusted n=363, stage-adjusted n=359) & pN+ (n=341)
    os_sub = df[df["os_eligible"].astype(bool)].copy()
    r_n34_os = cox_efron(os_sub["os_months"].to_numpy(float), os_sub["os_event"].to_numpy(int),
                         os_sub["niche3__edge__niche4"].to_numpy(float), 0.1)
    st_sub = os_sub[os_sub["ajcc_stage"].isin([1, 2, 3, 4])].copy()
    r_n34_os_adj = cox_efron(st_sub["os_months"].to_numpy(float), st_sub["os_event"].to_numpy(int),
                             st_sub["niche3__edge__niche4"].to_numpy(float), 0.1,
                             stage=st_sub["ajcc_stage"].to_numpy(int))
    nod = df[df["base_pn_eligible"].astype(bool)].copy()
    r_n34_pn = logit_univariate(nod["pn_pos"].to_numpy(int), nod["niche3__edge__niche4"].to_numpy(float), 0.1)
    results["fig4e_niche34"] = {"os_unadjusted": r_n34_os, "os_stage_adjusted": r_n34_os_adj, "pn_pos": r_n34_pn}
    table_rows.append({"panel": "Fig. 4e", "analysis": "Niche 3-4 interface -> OS (unadjusted / stage-adjusted HR per 0.1)",
                       "n": r_n34_os["n"],
                       "reproduced": f"HR = {r_n34_os['hr']:.2f} (P = {r_n34_os['p']:.4f}) / adj HR = {r_n34_os_adj['hr']:.2f} (P = {r_n34_os_adj['p']:.4f})",
                       "manuscript": "HR = 1.86 (P = 0.0031) / adj HR = 1.62 (P = 0.022)"})
    table_rows.append({"panel": "Fig. 4e", "analysis": "Niche 3-4 interface -> pN+ (OR per 0.1)",
                       "n": r_n34_pn["n"],
                       "reproduced": f"OR = {r_n34_pn['or']:.2f} ({r_n34_pn['ci_low']:.2f}-{r_n34_pn['ci_high']:.2f}), P = {r_n34_pn['p']:.4f}",
                       "manuscript": "OR = 3.04 (1.50-6.14), P = 0.0020"})

    # 7. Fig. 4f — Epithelial adhesion (E-cadherin & beta-catenin) with pN2-3 (n = 341)
    r_ecad_pn23 = logit_univariate(nod["pn2_pos"].to_numpy(int), nod["E-Cadherin__mean"].to_numpy(float), 0.1)
    r_bcat_pn23 = logit_univariate(nod["pn2_pos"].to_numpy(int), nod["B-Catenin1__mean"].to_numpy(float), 0.1)
    results["fig4f_adhesion_pn23"] = {"ecadherin": r_ecad_pn23, "beta_catenin": r_bcat_pn23}
    table_rows.append({"panel": "Fig. 4f", "analysis": "Virtual E-cadherin -> pN2-3 (OR per 0.1)",
                       "n": r_ecad_pn23["n"],
                       "reproduced": f"OR = {r_ecad_pn23['or']:.2f} ({r_ecad_pn23['ci_low']:.2f}-{r_ecad_pn23['ci_high']:.2f}), P = {r_ecad_pn23['p']:.4f}",
                       "manuscript": "OR = 0.55 (0.38-0.79), P = 0.0013"})
    table_rows.append({"panel": "Fig. 4f", "analysis": "Virtual beta-catenin -> pN2-3 (OR per 0.1)",
                       "n": r_bcat_pn23["n"],
                       "reproduced": f"OR = {r_bcat_pn23['or']:.2f} ({r_bcat_pn23['ci_low']:.2f}-{r_bcat_pn23['ci_high']:.2f}), P = {r_bcat_pn23['p']:.4f}",
                       "manuscript": "OR = 0.63 (0.48-0.85), P = 0.0020"})

    # 8. Fig. 5c & Table 7 — T-cell spatial axis: log(FOXP3/CD8a) & virtual CD8a with pN2-3 (n = 341)
    r_fox_pn23 = logit_univariate(nod["pn2_pos"].to_numpy(int), nod["FOXP3_CD8a__log_ratio"].to_numpy(float), 1.0)
    r_cd8_pn23 = logit_univariate(nod["pn2_pos"].to_numpy(int), nod["CD8a__mean"].to_numpy(float), 0.1)
    results["fig5c_tcell_pn23"] = {"log_foxp3_cd8a_per1": r_fox_pn23, "cd8a_per0.1": r_cd8_pn23}
    table_rows.append({"panel": "Fig. 5c", "analysis": "log(FOXP3/CD8a) -> pN2-3 (OR per 1.0 log unit)",
                       "n": r_fox_pn23["n"],
                       "reproduced": f"OR = {r_fox_pn23['or']:.2f} ({r_fox_pn23['ci_low']:.2f}-{r_fox_pn23['ci_high']:.2f}), P = {r_fox_pn23['p']:.4f}",
                       "manuscript": "OR = 6.32 (1.97-20.25), P = 0.0019"})
    table_rows.append({"panel": "Fig. 5c", "analysis": "Virtual CD8a -> pN2-3 (OR per 0.1)",
                       "n": r_cd8_pn23["n"],
                       "reproduced": f"OR = {r_cd8_pn23['or']:.2f} ({r_cd8_pn23['ci_low']:.2f}-{r_cd8_pn23['ci_high']:.2f}), P = {r_cd8_pn23['p']:.4f}",
                       "manuscript": "OR = 0.57 (0.40-0.82), P = 0.0023"})

    summary_df = pd.DataFrame(table_rows)
    summary_df.to_csv(out_dir / "tcga_reproduced_summary.csv", index=False)
    (out_dir / "tcga_reproduced_metrics.json").write_text(json.dumps(results, indent=2) + "\n")

    print("\n=== TCGA-STAD Manuscript Reproducibility Report ===")
    print(summary_df.to_string(index=False))
    print(f"\nSaved detailed results to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
