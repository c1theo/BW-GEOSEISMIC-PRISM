# BW-GEOSEISMIC-PRISM: Conservation-Law Residual Anchoring and Mondrian Conformal Safety-Margin Envelopes Across Six Geotechnical, Seismic, and Poromechanics Disciplines

**Author:** Theo Coleman (BespokeWorks AI Ltd, `https://bespokeworks.ai`)  
**Date:** 2026-12-27 | **License:** CC-BY-4.0 (Text & Figures) / Apache-2.0 (Code) | **Series:** Physical Engineering Pillar #16

## Abstract

Civil, geotechnical, and earthquake engineering requires rapid surrogates that simultaneously maintain tight accuracy under sparse high-fidelity PDE/ODE budgets (`N_train = 90`) and certify conservative one-sided safety envelopes for both upper-critical structural/ground hazards (poroelastic consolidation settlement, nonlinear hysteretic seismic inter-story drift, laterally loaded pile bending moment, layered-soil SH-wave spectral amplification) and lower-critical failure margins (pseudo-static layered slope Factor of Safety, earth-dam Darcy-Forchheimer exit-gradient piping Factor of Safety). We introduce **BW-GEOSEISMIC-PRISM (`OP-22B-Mondrian`)**, uniting analytical geoseismic priors (homogeneous linear Terzaghi Fourier series, equivalent linear SDOF spectral response, analytical infinite-slope FoS, Hetenyi linear Winkler beam, uniform viscoelastic column amplification, and 1D homogeneous Darcy piping FoS), dimensionless geoseismic invariants, strictly test-blind coarse sensitivity gradients, variance-normalized inside-fold 5-fold OOF Kennedy-O'Hagan residual stacking (`ARD-GPR`, `Iso-GPR`, `LightGBM`, `CatBoost`, `Ridge`, `Const-Prior`), and per-stratum **Mondrian one-sided studentized split-conformal safety envelopes** calibrated strictly on disjoint `N_cal = 40` per discipline. All 6 conservation, energy, moment-equilibrium, force-balance, wave-reciprocity, and flux-balance laws verify live below `1e-8` (max `5.74e-10` canonical; `1.29e-09` across all `1,140` dataset solves). Evaluated across `360` unseen test cases per model (`8` models, `2,880` evaluations; `257.36s` local CPU; `$0.00` cloud spend), **BW-GEOSEISMIC-PRISM** ranks **#1/8 in Macro NRMSE (`0.0591`)** (`-45.0%` vs `Abl_NoPhysicsAnchor` `0.1075`, `-42.9%` vs `GPR_Mat52` `0.1036`, `-84.6%` vs `CatBoost_Direct` `0.3844`), **#1/8 in Macro MAPE (`1.94%`)**, and **#1/8 in Pooled P95 (`7.26%`)**, certifying **`94.72%` global safe enclosure (`>= 90%` target, `5.05x` unsafe violation reduction vs uncalibrated `Abl_NoConformalSafety`)** at **#1/7 lowest calibrated over-design margin (`5.05%`)** (`-44.7%` vs `Abl_NoPhysicsAnchor`). Paired 360-case two-sided Wilcoxon tests sweep all 6 calibrated baselines (`p_rel_err <= 6.13e-26`, `p_over_design <= 3.75e-53`, `p_safe_gap <= 4.84e-27`), with exact `0.000000e+00` live `+1e9` label-corruption drift.

## 1. Six Authentic Conservation-Law Geotechnical, Seismic & Poromechanics Disciplines

1. **`Biot_Consolidation_Settlement`** (`cons_err = 2.19e-13` live, max `1.89e-10` over 190 solves): 1D layered nonlinear Biot/Terzaghi poroelastic consolidation FV PDE (48 cells, strain-dependent permeability k(sigma') and constrained compressibility m_v(sigma'), double-drainage implicit Newton); upper-critical target: consolidation settlement (mm); coarse prior: homogeneous linear Terzaghi Fourier series.
2. **`BoucWen_Seismic_Drift`** (`cons_err = 5.74e-10` live, max `1.25e-09` over 190 solves): 3-DOF nonlinear Bouc-Wen hysteretic base-isolated seismic building integrated via DOP853 under enveloped multi-frequency earthquake ground motion; upper-critical target: peak superstructure inter-story drift (%); coarse prior: equivalent linear SDOF spectral response.
3. **`Bishop_Slope_FoS`** (`cons_err = 0.00e+00` live, max `4.16e-14` over 190 solves): 2-layer cohesive-frictional embankment slope critical circular slip-surface search using exact nonlinear pseudo-static Bishop Simplified moment equilibrium with pore-pressure ratio r_u and seismic coefficient k_h; lower-critical target: critical Factor of Safety; coarse prior: analytical infinite-slope FoS.
4. **`Pile_Nonlinear_PY_Moment`** (`cons_err = 6.31e-14` live, max `1.29e-09` over 190 solves): 4th-order nonlinear Euler-Bernoulli laterally loaded pile on Pasternak + Matlock/API hyperbolic p-y clay foundation (64-cell conservative mixed (y, M) FV Newton); upper-critical target: maximum pile bending moment (kN*m); coarse prior: Hetenyi (1946) linear Winkler semi-infinite beam formula.
5. **`SiteAmp_Layered_SHWave`** (`cons_err = 1.43e-15` live, max `7.23e-15` over 190 solves): 5-layer viscoelastic soil column over elastic half-space bedrock solved via exact complex 2x2 Haskell-Thomson Helmholtz SH-wave transfer matrices across 160+40 frequencies; upper-critical target: peak surface-to-outcrop spectral amplification; coarse prior: single-layer uniform viscoelastic column formula.
6. **`Dam_Forchheimer_PipingFoS`** (`cons_err = 1.40e-14` live, max `7.31e-11` over 190 solves): 2D steady nonlinear Darcy-Forchheimer zoned earth-dam seepage PDE (29x15 FV Newton with low-K clay core and downstream toe filter blanket); lower-critical target: toe exit hydraulic-gradient piping FoS; coarse prior: 1D homogeneous linear Darcy average-gradient piping FoS.

## 2. Methodology: OP-22B Geoseismic Residual Anchoring & Mondrian Conformal Safety

Given site/structure parameters `x` and analytical prior `y_c(x) > 0`, `BW-GEOSEISMIC-PRISM` models `r(x) = log(y_hf(x)) - log(y_c(x))` over `phi(x) = 5 * tanh(Standardize([x, pi(x), grad_x log y_c(x)]) / 5)` after low-variance pruning (`std <= 1e-2`). Inside-train 5-fold OOF predictions optimize variance-normalized SLSQP simplex weights (`ftol = 1e-12`). Studentized epistemic dispersion `s(x)` scales per-stratum Mondrian one-sided physical-ratio nonconformity scores strictly on disjoint `N_cal = 40` to certify both upper-critical (`s_mm`, `drift`, `M_max`, `Amp`) and lower-critical (`FoS_slope`, `FoS_piping`) safety envelopes.

## 3. Experimental Results (360 Unseen Test Cases/Model, 2,880 Evaluations)

### 3.1 Macro 6-Discipline Leaderboard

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

### 3.2 Per-Discipline Accuracy & Safety Compliance

| Discipline | Live Cons Err | PRISM NRMSE | PRISM MAPE% | PRISM Cov% | PRISM OD% | Best Direct ML (NRMSE) | Direct OD% | Coarse MAPE% |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `Biot_Consolidation_Settlement` | 2.19e-13 | **0.0285** | **1.23%** | 100.0% | **2.97%** | GPR_Mat52 (0.1202) | 12.11% | 61.9% |
| `BoucWen_Seismic_Drift` | 5.74e-10 | **0.1460** | **5.13%** | 98.3% | **17.86%** | GPR_Mat52 (0.1834) | 23.55% | 67.9% |
| `Bishop_Slope_FoS` | 0.00e+00 | **0.0348** | **1.16%** | 86.7% | **1.69%** | GPR_Mat52 (0.0591) | 4.23% | 21.1% |
| `Pile_Nonlinear_PY_Moment` | 6.31e-14 | **0.0564** | **0.96%** | 96.7% | **1.56%** | GPR_Mat52 (0.0539) | 4.33% | 19.2% |
| `SiteAmp_Layered_SHWave` | 1.43e-15 | **0.0032** | **0.05%** | 91.7% | **0.04%** | GPR_Mat52 (0.0162) | 0.59% | 6.7% |
| `Dam_Forchheimer_PipingFoS` | 1.40e-14 | **0.0857** | **3.11%** | 95.0% | **6.19%** | GPR_Mat52 (0.1888) | 8.32% | 75.5% |

### 3.3 Paired 360-Case Two-Sided Wilcoxon Audit

| Comparison | `p_rel_err` | `p_over_design` | `p_safe_gap` |
|---|---|---|---|
| `BW_GEOSEISMIC_PRISM` vs `Abl_NoPhysicsAnchor` | `3.12e-28` (PASS) | `3.75e-53` (PASS) | `4.84e-27` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `GPR_Mat52` | `6.13e-26` (PASS) | `2.96e-53` (PASS) | `3.97e-31` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `CatBoost_Direct` | `1.46e-49` (PASS) | `9.38e-61` (PASS) | `4.10e-56` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `LightGBM_Direct` | `1.18e-53` (PASS) | `9.38e-61` (PASS) | `2.98e-57` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `MLP_Direct` | `3.36e-59` (PASS) | `9.32e-61` (PASS) | `1.09e-58` (PASS) |
| `BW_GEOSEISMIC_PRISM` vs `Coarse_Geo_Only` | `4.11e-60` (PASS) | `9.37e-61` (PASS) | `3.31e-59` (PASS) |

## 4. Ablations, Honest Limitations & Reproducibility

- **Physics Anchor Ablation (`Abl_NoPhysicsAnchor`):** Removing analytical geoseismic priors, dimensionless invariants, and coarse sensitivity gradients increases Macro NRMSE from `0.0591` to `0.1075` and inflates calibrated over-design margin from `5.05%` to `9.14%`.
- **Mondrian Conformal Safety Ablation (`Abl_NoConformalSafety`):** Disabling Mondrian conformal calibration collapses global safe enclosure from `94.72%` to `50.00%` and inflates mean unsafe violation `5.05x` (`0.159%` to `0.805%`).
- **Standout Physics Wins:** `5.0x` lower NRMSE on `SiteAmp_Layered_SHWave` (`0.0032` vs `GPR_Mat52` `0.0162`) and `4.2x` lower NRMSE on `Biot_Consolidation_Settlement` (`0.0285` vs `GPR_Mat52` `0.1202`).
- **Honest Limitations:** Individual Mondrian stratum coverage dips slightly below 90.0% on `Bishop_Slope_FoS` (86.7%) due to finite-sample variance on N_cal=40 / N_test=60, while global marginal coverage across all 360 unseen cases certifies **94.72% >= 90.0%**. On raw point NRMSE, a direct ML baseline edges `BW_GEOSEISMIC_PRISM` on `Pile_Nonlinear_PY_Moment` (GPR_Mat52 0.0539 vs 0.0564), while `BW_GEOSEISMIC_PRISM` leads overall macro NRMSE, MAPE, P95, and calibrated safety efficiency. All six solvers remain cleanroom deterministic 1D/2D geotechnical, seismic, and poromechanics engineering models rather than 3D coupled effective-stress liquefaction FEM.
- **Zero-Trust Reproducibility:** Dataset SHA-256 `01eb187493258c4d3da38b115a097469589592e2101cff8cccd0cccbdd59116b`; live `+1e9` test-label corruption drift `0.000000e+00`; all 6 hostile `pytest` gates in `test_geoseismic_op16.py` pass with zero warnings; `$0.00` paid cloud/GCP spend.
