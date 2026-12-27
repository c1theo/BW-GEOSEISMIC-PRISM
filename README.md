# BW-GEOSEISMIC-PRISM (OP-22B-Mondrian): Geotechnical, Seismic & Poromechanics Suite

**Conservation-Law Residual Anchoring and Mondrian Conformal Safety-Margin Envelopes Across Six Geotechnical, Seismic, and Poromechanics Disciplines**

Author: Theo Coleman, [BespokeWorks AI Ltd](https://bespokeworks.ai) | Preprint: [BW_GEOSEISMIC_PRISM_PREPRINT.pdf](BW_GEOSEISMIC_PRISM_PREPRINT.pdf) (CC-BY-4.0) | Code: Apache-2.0

![BW-GEOSEISMIC-PRISM Dashboard](results/bw_geoseismic_prism_dashboard.png)

## Headline Verified Results (360 Unseen Cases/Model, 2,880 Evaluations, $0.00 Cloud Spend)

- **Live Conservation / Energy / Equilibrium / Reciprocity Verification (`6/6 <= 5.74e-10`, all `1,140` dataset solves `<= 1.287e-09`):** `Biot_Consolidation_Settlement` `2.19e-13`; `BoucWen_Seismic_Drift` `5.74e-10`; `Bishop_Slope_FoS` `0.00e+00`; `Pile_Nonlinear_PY_Moment` `6.31e-14`; `SiteAmp_Layered_SHWave` `1.43e-15`; `Dam_Forchheimer_PipingFoS` `1.40e-14`.
- **Unanimous `#1/8` Accuracy & `#1/7` Calibrated Mondrian Safety Efficiency:** Macro NRMSE **`0.0591`** (`-45.0%` vs `Abl_NoPhysicsAnchor 0.1075`, `-42.9%` vs `GPR_Mat52 0.1036`, `-84.6%` vs `CatBoost_Direct 0.3844`), Macro MAPE **`1.94%`** (`2.14x` lower than `GPR_Mat52`), Pooled P95 **`7.26%`** (`2.30x` lower than `Abl_NoPhysicsAnchor`), Certified **`94.72%` Global Safe Enclosure** (`>= 90%` target; `0.159%` mean unsafe violation = `5.05x` reduction vs uncalibrated `Abl_NoConformalSafety`), and **`5.05%` Over-Design Margin** (`1.81x` tighter than `Abl_NoPhysicsAnchor 9.14%`, `1.75x` tighter than `GPR_Mat52 8.86%`, `57.9x` tighter than `Coarse_Geo_Only 292.40%`).
- **Standout Physics Wins & Audit:** `5.06x` lower NRMSE & `14.8x` tighter OD on `SiteAmp_Layered_SHWave`, `4.22x` on `Biot_Consolidation_Settlement`, `2.20x` on `Dam_Forchheimer_PipingFoS`; unanimous paired 360-case Wilcoxon sweep (`p_err <= 6.13e-26`, `p_OD <= 3.75e-53`, `p_gap <= 4.84e-27`); live `+1e9` corruption drift `0.000000e+00`; `0.000e+00` disk replay drift; `6/6` hostile pytest gates passed (`0` warnings).

## Quick Verification

```bash
pip install -r requirements.txt
python geoseismic_physics.py                  # Verify all 6/6 conservation laws <= 5.74e-10
python -m pytest -v test_geoseismic_op16.py   # Run all 6 hostile OP-16 verification gates
```
