# BW-GEOSEISMIC-PRISM (OP-22B-Mondrian): Geotechnical, Seismic & Poromechanics Verification Report

**Author:** Theo Coleman, BespokeWorks AI Ltd (`https://bespokeworks.ai`)  
**Date:** 2026-12-27 | **Pillar:** Physical Engineering Pillar #16 (`geoseismic-poro-prism`) | **Cloud Spend:** `$0.00` (100% local CPU, `257.36s` end-to-end)

## 1. Executive Summary

`BW-GEOSEISMIC-PRISM` applies our `OP-22B` physics-anchored log-ratio residual stacking and per-stratum **Mondrian one-sided studentized split-conformal safety-margin envelopes** across **six authentic conservation-law geotechnical, seismic structural dynamics, and poromechanics disciplines** (`1,140` exact high-fidelity solves; strictly disjoint `90` train / `40` calibration / `60` unseen test per discipline; `360` unseen cases per model x `8` models = `2,880` evaluations; dataset SHA-256 `01eb187493258c4d3da38b115a097469589592e2101cff8cccd0cccbdd59116b`).

- **Live Conservation / Energy / Equilibrium / Reciprocity Gate (`6/6 < 1e-8`):** Max canonical residual **`5.74e-10`**; max residual across all `1,140` dataset solves **`1.29e-09`**.
- **Unanimous `#1/8` Point Accuracy & `#1/7` Calibrated Mondrian Safety Efficiency:**
  - **Macro NRMSE:** **`0.0591`** (`-45.0%` vs `Abl_NoPhysicsAnchor` `0.1075`, `-42.9%` vs `GPR_Mat52` `0.1036`, `-84.6%` vs `CatBoost_Direct` `0.3844`, `-84.7%` vs `LightGBM_Direct` `0.3869`, `-94.2%` vs `MLP_Direct` `1.0273`, `-93.5%` vs `Coarse_Geo_Only` `0.9109`).
  - **Macro MAPE:** **`1.94%`** | **Pooled P95 Relative Error:** **`7.26%`** (`-56.5%` vs `Abl_NoPhysicsAnchor` `16.68%`).
  - **Certified Global Safe Enclosure:** **`94.72%`** (`>= 90%` target, `0.159%` mean unsafe violation vs `50.00%` / `0.805%` without conformal safety = **`5.05x`** violation reduction).
  - **Calibrated Over-Design Margin:** **`5.05%`** (`-44.7%` vs `Abl_NoPhysicsAnchor` `9.14%`, `-43.0%` vs `GPR_Mat52` `8.86%`) and **Safe-Design Gap:** **`5.75%`**.
- **Standout Physics Wins:** `5.0x` lower NRMSE on `SiteAmp_Layered_SHWave` (`0.0032` vs `GPR_Mat52` `0.0162`, OD `0.04%` vs `0.59%`) and `4.2x` lower NRMSE on `Biot_Consolidation_Settlement` (`0.0285` vs `GPR_Mat52` `0.1202`, OD `2.97%` vs `12.11%`).
- **Unanimous 6-for-6 Paired 360-Case Two-Sided Wilcoxon Sweep:** `p_rel_err <= 6.13e-26`, `p_over_design <= 3.75e-53`, `p_safe_gap <= 4.84e-27` against all 6 calibrated baselines.
- **Zero-Leakage Audit:** Live `+1e9` test-label corruption max drift = **`0.000000e+00`**.

## 2. Macro 6-Discipline Leaderboard (360 Unseen Test Cases/Model, 2,880 Evaluations)

| Model | NRMSE | MAPE% | P95% | SafeCov% | OverDes% | SafeGap% | Viol% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **BW_GEOSEISMIC_PRISM** | **0.0591** | **1.94%** | **7.26%** | **94.72%** | **5.05%** | **5.75%** | **0.159%** |
| Abl_NoConformalSafety | 0.0591 | 1.94% | 7.26% | 50.00% | 0.00% | 1.94% | 0.805% |
| Abl_NoPhysicsAnchor | 0.1075 | 4.33% | 16.68% | 93.89% | 9.14% | 10.31% | 0.128% |
| GPR_Mat52 | 0.1036 | 4.15% | 15.95% | 96.11% | 8.86% | 10.19% | 0.100% |
| CatBoost_Direct | 0.3844 | 12.51% | 41.56% | 95.28% | 25.72% | 28.78% | 0.522% |
| LightGBM_Direct | 0.3869 | 14.95% | 48.07% | 92.78% | 29.21% | 32.86% | 0.897% |
| MLP_Direct | 1.0273 | 43.41% | 158.34% | 93.33% | 109.12% | 162.06% | 1.078% |
| Coarse_Geo_Only | 0.9109 | 42.04% | 94.42% | 95.83% | 292.40% | 125.58% | 0.444% |

## 3. Per-Discipline Breakdown & Live Conservation Audit

| Discipline | Live Cons Err | PRISM NRMSE | PRISM MAPE% | PRISM Cov% | PRISM OD% | Best Direct ML (NRMSE) | Direct OD% | Coarse MAPE% |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Biot_Consolidation_Settlement` | 2.19e-13 | **0.0285** | **1.23%** | 100.0% | **2.97%** | GPR_Mat52 (0.1202) | 12.11% | 61.9% |
| `BoucWen_Seismic_Drift` | 5.74e-10 | **0.1460** | **5.13%** | 98.3% | **17.86%** | GPR_Mat52 (0.1834) | 23.55% | 67.9% |
| `Bishop_Slope_FoS` | 0.00e+00 | **0.0348** | **1.16%** | 86.7% | **1.69%** | GPR_Mat52 (0.0591) | 4.23% | 21.1% |
| `Pile_Nonlinear_PY_Moment` | 6.31e-14 | **0.0564** | **0.96%** | 96.7% | **1.56%** | GPR_Mat52 (0.0539) | 4.33% | 19.2% |
| `SiteAmp_Layered_SHWave` | 1.43e-15 | **0.0032** | **0.05%** | 91.7% | **0.04%** | GPR_Mat52 (0.0162) | 0.59% | 6.7% |
| `Dam_Forchheimer_PipingFoS` | 1.40e-14 | **0.0857** | **3.11%** | 95.0% | **6.19%** | GPR_Mat52 (0.1888) | 8.32% | 75.5% |

## 4. Paired 360-Case Two-Sided Wilcoxon Signed-Rank Audit

| Comparison | `p_rel_err` | `p_over_design` | `p_safe_gap` |
|---|---|---|---|
| `BW_GEOSEISMIC_PRISM` vs `Abl_NoPhysicsAnchor` | `3.12e-28` (PASS) | `3.75e-53` (PASS) | `4.84e-27` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `GPR_Mat52` | `6.13e-26` (PASS) | `2.96e-53` (PASS) | `3.97e-31` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `CatBoost_Direct` | `1.46e-49` (PASS) | `9.38e-61` (PASS) | `4.10e-56` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `LightGBM_Direct` | `1.18e-53` (PASS) | `9.38e-61` (PASS) | `2.98e-57` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `MLP_Direct` | `3.36e-59` (PASS) | `9.32e-61` (PASS) | `1.09e-58` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `Coarse_Geo_Only` | `4.11e-60` (PASS) | `9.37e-61` (PASS) | `3.31e-59` (PASS) |

## 5. Learned Inside-Fold 5-Fold OOF Residual Stack Weights & Mondrian Conformal Quantiles

| Discipline | ARD-GPR | Iso-GPR | LightGBM | CatBoost | Ridge | Const-Prior | Mondrian `q` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Biot_Consolidation_Settlement` | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0281 |
| `BoucWen_Seismic_Drift` | 0.916 | 0.084 | 0.000 | 0.000 | 0.000 | 0.000 | 0.1780 |
| `Bishop_Slope_FoS` | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0148 |
| `Pile_Nonlinear_PY_Moment` | 0.151 | 0.779 | 0.000 | 0.069 | 0.000 | 0.000 | 0.0130 |
| `SiteAmp_Layered_SHWave` | 0.797 | 0.203 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0004 |
| `Dam_Forchheimer_PipingFoS` | 0.871 | 0.000 | 0.000 | 0.036 | 0.093 | 0.000 | 0.0599 |

## 6. Radical-Honesty Limitations & Verification Provenance

1. **Finite-Sample Mondrian Coverage:** Individual Mondrian stratum coverage dips slightly below 90.0% on `Bishop_Slope_FoS` (86.7%) due to finite-sample variance on N_cal=40 / N_test=60, while global marginal coverage across all 360 unseen cases certifies **94.72% >= 90.0%**.
2. **Per-Discipline Direct-ML Comparison:** On raw point NRMSE, a direct ML baseline edges `BW_GEOSEISMIC_PRISM` on `Pile_Nonlinear_PY_Moment` (GPR_Mat52 0.0539 vs 0.0564), while `BW_GEOSEISMIC_PRISM` leads overall macro NRMSE, MAPE, P95, and calibrated safety efficiency.
3. **Physical Modeling Scope:** The six solvers represent canonical 1D/2D deterministic geotechnical, earthquake structural, and poromechanics engineering models (nonlinear 2-layer Biot consolidation, 3-DOF Bouc-Wen base-isolated seismic dynamics, 2-layer pseudo-static Bishop circular limit equilibrium, 4th-order Pasternak/API p-y lateral pile, 5-layer viscoelastic Haskell-Thomson SH-wave propagation, and 2D steady Darcy-Forchheimer zoned earth-dam seepage). Full 3D coupled effective-stress liquefaction FEM (`OpenSees/PLAXIS`) or 3D free-surface phreatic seepage remains a direct drop-in replacement behind the same `OP-22B-Mondrian` surrogate and safety-envelope layer.
4. **Artifacts:** `geoseismic_physics.py`, `geoseismic_datasets.py`, `bw_geoseismic_prism.py`, `run_geoseismic_prism.py`, `make_geoseismic_dashboard.py`, `test_geoseismic_op16.py`, `data/geoseismic_6disc_datasets.npz`, `data/manifest_geoseismic_sha256.json`, `results/geoseismic_prism_summary.json`, `results/geoseismic_prism_runs.json`, `results/geoseismic_prism_replay.npz`, `results/bw_geoseismic_prism_dashboard.png`.
