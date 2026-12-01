# Reproducing TCGA-STAD Results from Processed Cohort Tables

This folder provides de-identified, open-access processed TMAplex spatial readouts and public
clinicomolecular annotations for the **TCGA-STAD** cohort (`n = 375` patients across `400` diagnostic
slides) to directly reproduce the external cohort analyses presented in the TMAplex manuscript.

## Included files (`data/`)

| File | Description |
|---|---|
| `tcga_stad_patient_readouts.csv` | Patient-level CODEX-calibrated virtual spatial proteomic readouts (`n = 375` patients; region-weighted across slides per patient) |
| `tcga_stad_clinical.csv` | Public TCGA-STAD survival (`OS`, `DSS`, `PFI` from TCGA-CDR), pathological nodal stage, Lauren histology, molecular subtype (`CIN`, `EBV`, `GS`, `MSI`), `MSI` status (`cBioPortal stad_tcga_pub`), and the fixed 5-fold patient split |
| `tcga_stad_he_summary.npz` | Patient-level MUSK H&E window embedding means and s.d. (`375 × 2048`) used for the matched low-dimensional H&E baselines |
| `tcga_stad_slides.csv` | GDC manifest of the `400` open-access diagnostic `.svs` slides (`file_id`, `file_name`, `case_id`, `md5sum`, `file_size`) |

## Run (CPU only, ~3 seconds)

```bash
python examples/tcga_stad_reproduce/reproduce_tcga_results.py
```

## Reproduced manuscript analyses

| Manuscript panel / table | Analysis (`TCGA-STAD`) | Sample size | Manuscript value |
|---|---|---|---|
| **Fig. 2d** | Diffuse vs intestinal Lauren histology: virtual E-cadherin & β-catenin | `n = 221` (`58` diffuse, `163` intestinal) | `P = 1.7 × 10⁻¹²`, `P = 1.7 × 10⁻¹⁰` |
| **Supplementary Table 3e** | MSI-H cytotoxic T-cell enrichment: virtual CD8a (`OR` per `0.1`) | `n = 236` (`43` MSI-H) | `OR = 3.48 (2.03–5.99), P = 6.5 × 10⁻⁶` |
| **Supplementary Fig. 4d & Table 4f** | 5-fold CV **MSI-H** classification (`mean / pooled OOF AUC`) | `n = 246` (`45` MSI-H) | H&E `0.723 / 0.730` → Virtual `0.818 / 0.827` |
| **Supplementary Fig. 4d & Table 4f** | 5-fold CV **4-subtype** classification (`macro OVR mean / pooled AUC`) | `n = 322` | H&E `0.740 / 0.723` → Virtual `0.794 / 0.784` |
| **Supplementary Fig. 4b & Table 4d** | 5-fold CV low-dimensional Cox survival (`OS` / `DSS` / `PFI` mean C-index) | `n = 363 / 351 / 364` | Virtual `0.608 / 0.668 / 0.595` vs H&E `0.585 / 0.645 / 0.579` |
| **Fig. 3c** | TileFuse out-of-fold risk tertiles (`low` vs `mid–high`, 60-month log-rank) | `n = 363` | `P = 1.1 × 10⁻⁴` |
| **Fig. 4e** | Spatial **niche 3–4 interface** (`per 0.1`) with `OS` & `pN+` | `n = 363` (`359` stage-adj.) / `n = 341` | `OS HR = 1.86` (stage-adj. `1.62`); `pN+ OR = 3.04` |
| **Fig. 4f** | Virtual **E-cadherin** & **β-catenin** (`per 0.1`) with heavy nodal burden `pN2–3` | `n = 341` (`154` `pN2–3`) | E-cadherin `OR = 0.55`; β-catenin `OR = 0.63` |
| **Fig. 5c & Table 7** | **`log(FOXP3/CD8a)`** (`per 1.0`) & virtual **CD8a** (`per 0.1`) with `pN2–3` | `n = 341` (`154` `pN2–3`) | `log(FOXP3/CD8a) OR = 6.32`; `CD8a OR = 0.57` |

Summary tables and JSON metrics are saved to `examples/tcga_stad_reproduce/outputs/`.
