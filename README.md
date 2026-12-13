# No-laboratory targeting of albuminuria testing (NHANES)

Code and aggregate results for the paper:

> **A No-Laboratory Risk Model for Targeting Albuminuria Testing: Temporal Validation against the Diabetes-or-Hypertension Rule and Simpler Rules.**
> Submitted to ICBEST 2027 (NIT Raipur, Springer).

Albuminuria (urine albumin-to-creatinine ratio, UACR ≥ 30 mg/g) is an early, treatable sign of kidney damage. Guidelines usually limit UACR testing to adults with known **diabetes or hypertension**, so about a third of cases are never looked for. This project asks one practical question:

**If a clinic can afford to test the same number of people, does a short model that needs no blood or urine test find more albuminuria than the guideline rule?**

## Study design at a glance

| | |
|---|---|
| Data | US National Health and Nutrition Examination Survey (NHANES), public files |
| Development | NHANES 2017–March 2020, adults ≥ 20 y, n = 8,234 (1,163 cases) |
| Temporal validation | NHANES Aug 2021–Aug 2023, n = 5,870 (719 cases), model frozen before validation |
| Robustness | All nine earlier NHANES cycles, 1999–2000 to 2015–2016 (ten unseen cycles with 2021–23, n = 50,354), auscultatory BP; public linked mortality to 2019 |
| Outcome | Spot UACR ≥ 30 mg/g (`URDACT`) |
| Predictors | 16 questionnaire and check-up items: age, sex, ethnicity, education, income, BMI, waist, blood pressure, self-reported diabetes, borderline diabetes, hypertension, cardiovascular disease, stroke, smoking, self-rated health. **No laboratory values.** |
| Models | L2 logistic regression (primary), XGBoost, published Muntner 2011 tool (benchmark), questionnaire-only logistic, 7-item integer points score |
| Comparators | "Test if diabetes or hypertension"; + measured BP ≥ 140/90; + laboratory HbA1c ≥ 6.5 % |
| Thresholds | Fixed on development out-of-fold predictions to test the **same survey-weighted share of adults** as the rule |
| Statistics | NHANES examination weights; design-based Rao–Wu bootstrap CIs (PSUs resampled within strata) |

## Key results (NHANES 2021–2023, survey-weighted)

| Strategy | Tested | Cases found (sensitivity) |
|---|---|---|
| Rule: diabetes or hypertension | 35.2 % | 68.0 % |
| No-lab logistic model, same share | 35.0 % | **73.2 %** (gain +5.2, 95 % CI 1.8–8.7) |
| Rule + HbA1c ≥ 6.5 % | 36.3 % | 69.8 % |
| No-lab logistic, matched to that rule | 36.2 % | **74.3 %** (gain +4.5, 1.1–8.0) |
| Questionnaire-only model (no measurements) | 37.1 % | 73.2 % |
| 7-item points score (≥ 4 points) | 36.1 % | 71.7 % |
| Best 3-item rule chosen on 2017–20: diabetes, age ≥ 65 or BP ≥ 140/90 | 37.0 % | 71.5 % |
| No-lab logistic, matched to that rule's development share | 34.2 % | 72.9 % (gain +1.4, −1.1 to 4.1) |
| No-lab logistic without race-ethnicity, same share as the rule | 35.3 % | 73.9 % (gain +5.9, 2.3–9.5) |

- AUC: logistic 0.767 (0.737–0.797), XGBoost 0.775, Muntner tool 0.724, questionnaire-only 0.760, points score 0.760.
- Calibration slope 1.05; mean predicted 10.8 % vs 10.4 % observed.
- Twenty years of NHANES (SUPPLEMENT.md Table S7): in all ten unseen cycles, 1999–2023, the frozen model found more cases than the rule at about the same testing share (pooled gain 6.5, 5.3–7.7; CI above zero in 8 of 10) and more than the rule + age ≥ 65 (pooled 3.4, 2.1–4.5; CI above zero in 5 of 10). Gains were largest before 2007. In 2011–2016 the model stayed calibrated (slopes 0.96–1.00). Almost all of the pooled gain is in adults aged ≥ 65 (under 65: 1.4, −0.3 to 2.9).
- Is a model needed? Of all 2,047 rules of up to 3 no-lab items, none beat the diabetes-or-hypertension rule within its testing budget on 2017–20 data. The best 3-item rule (diabetes, age ≥ 65 or measured BP ≥ 140/90) recovers most of the model's gain; the model's remaining advantage over it is small but consistent (pooled over ten cycles 1.6, 0.7–2.8; positive in 9 of 10). Most of the gain over the guideline therefore comes from age and measured blood pressure (script 19, SUPPLEMENT.md Table S15).
- Without race-ethnicity the model performs the same (gain 5.9 in 2021–23; 6.9 pooled over ten cycles); without race-ethnicity and income, 3.3 (−0.6 to 7.4) in 2021–23 and 6.2 (5.0–7.4) pooled (SUPPLEMENT.md Table S10).
- Sensitivity analyses: survey-weighted fitting gives AUC 0.766 (calibration slope 1.01, gain +3.7); tuning the logistic penalty changes nothing; nested-CV-tuned XGBoost reaches AUC 0.782 but tests more adults and is less well calibrated (slope 1.13).
- Model benchmark (same frozen pipeline, fixed settings; SUPPLEMENT.md Table S9): LightGBM AUC 0.779 and XGBoost 0.775 were not significantly better than logistic regression. An Explainable Boosting Machine (EBM) was: AUC 0.785 (+0.018, 0.008–0.028), best AUC in all ten unseen cycles, same calibration (slope 1.05). In cases found the edge was small: at the exact testing share of the logistic model it found 0.7 points more, in 2021–23 and pooled. Logistic regression stays primary (chosen at the outset; gives an equation and points card).
- Reclassification at the 35 % budget: the model adds 7.3 % of adults outside the rule (prevalence 13.5 %, 10.0–17.1; over half under 65, prevalence 9.9 %) and drops 7.5 % inside it, mostly younger adults with controlled hypertension (prevalence 5.9 %, 3.3–8.7). In 1999–2016 those added died at 28.9 vs 5.8 per 1,000 person-years (age/sex-adjusted HR 1.53, 1.30–1.80).
- Non-Hispanic Asian adults (46 cases): the full model is calibrated (11.5 % predicted, 12.2 % observed) and beats the rule (gain 8.6, 1.1–18.1); the 7-item card under-selects them (25.2 % tested vs 28.7 %). Intercept-only recalibration fitted on 2017–20 Asian adults adds one point and recovers the gain (80.3 % found) while testing 33.5 %.
- Confirmed albuminuria (NHANES 2009–10, second first-morning home sample): only 43 % of single-sample cases were confirmed. The frozen model's AUC for confirmed albuminuria was 0.809 (Muntner 0.763); it found 76.7 % vs 74.0 % of confirmed cases while testing fewer adults (30.8 % vs 33.4 %), but with 271 confirmed cases the gain is not significant (2.7, −3.3 to 8.4).
- Kidney endpoint like Kaysi 2026 (eGFR < 60 or UACR ≥ 30, 2021–23): 73.4 % vs 68.1 % found (gain 5.3, 2.1–8.5).
- Mortality (1999–2016 cycles, 7,607 deaths to 2019, median 9.9 years): the model would have tested 90.5 % of adults whose albuminuria preceded death, the rule 76.7 % (gain 13.8, 11.8–15.7); the rule + age ≥ 65 tested 92.6 %, so against it the gain is 0.6 (−1.0 to 2.2). Outside the rule, adults the model flags die at 28.9 vs 3.8 per 1,000 person-years (age/sex-adjusted HR 1.60, 1.46–1.76).
- Testing cost (UACR test only; $49 per test from Cusick et al. 2023, Rs 129–152 from the Indian CGHS rate list): $225 per case found with the model vs $244 with the rule (7.7 % less); about $24.5 million in US test costs saved. Adding the model on top of the rule costs $344–460 per extra case.

- Added in the final version (scripts 20 and 21):
  - Best 3-item rule at the share it actually tested in 2021–23 (37.0 %): the model finds 74.8 % vs 71.5 %, gain +3.3 (1.3–5.7), with the cut-off re-matched in every bootstrap replicate (`results/best3_realised_share.json`).
  - Muntner tool within its development age range (≥ 45 y; n = 3,947, 617 cases): AUC 0.759 for the model vs 0.734 (difference 0.025, 0.005–0.043). At equal testing share the DM/HTN rule finds 76.7 % (52.3 % tested), the model 82.6 % (gain +5.9) and the Muntner tool 82.0 % (+5.3); model minus Muntner +0.6 (−3.2 to 4.3), not significant. Applied to all adults with the rule's development share, the Muntner tool finds fewer cases than the rule (−3.2, −7.1 to 1.1) (`results/muntner_age45.json`).

### Limitations worth knowing before reuse
- NHANES 2017–2023 has **one spot urine sample**; single-sample albuminuria overstates persistent albuminuria (in 2009–10 only 43 % were confirmed on a second sample).
- Gains are concentrated in adults aged 65+; under 65, and within White, Black and Hispanic adults separately, subgroup CIs cross zero.
- Neither the rule nor the model works well in adults under 45 (model AUC 0.63).
- Cross-sectional data: detection yield, not outcomes. US data only; transport to other health systems needs separate validation.

## The points score

| Item | Points | Item | Points |
|---|---|---|---|
| Age 40–69 y | 1 | Diagnosed diabetes | 4 |
| Age ≥ 70 y | 3 | Diagnosed hypertension | 2 |
| Systolic BP 140–159 mmHg | 2 | Cardiovascular disease | 1 |
| Systolic BP ≥ 160 mmHg | 4 | Self-rated health good | 1 |
| Income < 1.3 × poverty line | 1 | Self-rated health fair or poor | 2 |

**Test if the total is 4 or more.** The full raw-unit logistic equation is in `results/equation.json` and Table 4 of the paper. This is a research tool, not a validated clinical device.

## Supplementary tables and web calculator

- [SUPPLEMENT.md](SUPPLEMENT.md): extended tables behind the analyses (raw-unit equation, subgroup results, benchmarks, TRIPOD+AI checklist). The paper itself has no supplement; everything it relies on is in the paper or in this repository.
- [calculator/index.html](calculator/index.html): the 7-item points card as a single offline web page (no data leaves the page). Once the repository is public it can be served with GitHub Pages.

## Repository layout

The manuscript itself is not included while it is under review; it will be linked here after publication.

```
code/      analysis pipeline, run in numeric order
results/   aggregate outputs (JSON/CSV) behind every number in the paper
figures/   budget-yield frontier and calibration, ROC/calibration, decision curves, twenty-year forest plot
```

| Script | What it does |
|---|---|
| `00_download_nhanes.py` | Downloads the public NHANES XPT files from the CDC and checks their headers |
| `01_build_cohort.py` | Builds the 2017–20 and 2021–23 analytic cohorts; fails loudly if any variable is missing |
| `02_model_and_compare.py` | Trains logistic/XGBoost, scores the Muntner tool, compares with the rule, decision curves |
| `03_table1.py` | Survey-weighted baseline table |
| `04_design_bootstrap_hybrid.py` | Rao–Wu design-bootstrap CIs; rule + model hybrid strategy |
| `05_figures.py` | Figures 2 and 3 |
| `06_equation_subgroups.py` | Raw-unit equation and subgroup table |
| `07_trace_numbers.py` | Checks that every decimal number in the paper source matches a value in `results/` |
| `08a_build_older_cycles.py` | Builds 2011–2016 cohorts and HbA1c files |
| `08b_strengthen.py` | Older-cycle validation, questionnaire-only model, points score, HbA1c rule, US projection, subgroup CIs |
| `09_sensitivity_tuning.py` | Survey-weighted vs unweighted fitting; nested-CV hyperparameter tuning |
| `10_cost_analysis.py` | Testing-stage cost per case found (US and Indian test prices) |
| `11a_build_2009_and_mortality.py` | NHANES 2009–10 cohort with the second home urine sample; public linked mortality files 2009–2016 |
| `11b_confirmed_and_mortality.py` | Frozen model vs rule for confirmed (two-sample) albuminuria; all-cause mortality to 2019 |
| `12_ckd_endpoint.py` | Frozen model vs rule for eGFR < 60 (CKD-EPI 2021) or UACR ≥ 30 in 2021–23 |
| `16a_download_1999_2008.py` | Downloads NHANES 1999–2008 files and public linked mortality files 1999–2008 |
| `16b_build_1999_2008.py` | Builds 1999–2008 cohorts (UACR from albumin/creatinine, pre-2007 creatinine bridged) and mortality file |
| `16c_twenty_years.py` | Frozen model vs rule and rule + age ≥ 65 in ten cycles 1999–2023; mortality to 2019; equity breakdown |
| `16d_forest_figure.py` | Forest plot over ten cycles |
| `17_benchmark_reclass_asian.py` | EBM and LightGBM benchmark on the frozen pipeline (2021–23 and ten cycles); reclassification at the rule's share with mortality; non-Hispanic Asian diagnosis, group cut-off and intercept-only recalibration |
| `17c_ebm_curves.py` | Adds the EBM frontier and decile calibration to results/benchmark_reclass_asian.json (refits the step-17 EBM and checks its AUC matches) |
| `17b_frontier_figure.py` | Figure 1: cases found vs share tested (logistic, XGBoost, EBM, Muntner; every rule as a point) and calibration |
| `18_weighted_cox_fairness_ppv.py` | Survey-weighted Cox hazard ratios (design bootstrap CI); model refitted without race-ethnicity and income; overall PPV of the keep-the-rule-and-add strategies |
| `19_simple_rule_racefree_weights.py` | Best simple rule at the guideline's budget: all 2,047 'test if any of up to 3 items' rules from 23 no-lab items, chosen on 2017–20 only and compared with the frozen model in 2021–23, ten cycles and confirmed albuminuria; models without race-ethnicity (and income) side by side; pooled-weight check (NCHS guidance) and US population check |
| `19b_forest_figure.py` | Figure 2: forest plot of the model's gain over the DM/HTN rule, the rule + age ≥ 65 and the best 3-item rule in ten cycles |
| `19c_table_rows.py` | Full Table 2 rows (specificity, PPV, tests per case) for the strategies added in step 19 |
| `20_muntner_age45.py` | Muntner tool vs the model within ages ≥ 45 and in all adults, at equal testing share (design-bootstrap CIs) |
| `21_best3_realised_share.py` | Model vs the best 3-item rule at the share of adults the rule actually tested in 2021–23 (cut-off re-matched in each bootstrap replicate) |
| `22_fig1_three_panel.py` | Figure 1 of the final paper: cases found vs share tested, calibration and decision curves |

## How to reproduce

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python code/00_download_nhanes.py nhanes_raw --older    # about 50 public files from wwwn.cdc.gov
python code/01_build_cohort.py nhanes_raw data
python code/02_model_and_compare.py data results figures
python code/03_table1.py data results
python code/04_design_bootstrap_hybrid.py data results
python code/05_figures.py results figures
python code/06_equation_subgroups.py data results
python code/08a_build_older_cycles.py nhanes_raw data
python code/08b_strengthen.py data results
python code/09_sensitivity_tuning.py data results
python code/10_cost_analysis.py results
python code/00_download_nhanes.py nhanes_raw --extra
python code/11a_build_2009_and_mortality.py nhanes_raw data
python code/11b_confirmed_and_mortality.py data results
python code/12_ckd_endpoint.py data results nhanes_raw
python code/16a_download_1999_2008.py nhanes_raw
python code/16b_build_1999_2008.py nhanes_raw data
python code/16c_twenty_years.py data results            # needs results/strengthen.json and expanded_rule_missing.json
python code/16d_forest_figure.py results figures
python code/17_benchmark_reclass_asian.py data results   # needs results/strengthen.json and xgb_recal_shap_portable_card.json
python code/17c_ebm_curves.py data results
python code/17b_frontier_figure.py results figures
python code/18_weighted_cox_fairness_ppv.py data results
python code/19_simple_rule_racefree_weights.py data results nhanes_raw   # needs results/strengthen.json
python code/19b_forest_figure.py results figures
python code/19c_table_rows.py data results nhanes_raw
python code/20_muntner_age45.py data results
python code/21_best3_realised_share.py data results
python code/22_fig1_three_panel.py results figures
python code/07_trace_numbers.py results path/to/main.tex   # needs the paper source
```

All random steps use seed 2026. Raw NHANES files and participant-level cohort files are not stored here; they are public and are rebuilt by the scripts above.

## Checks built into the pipeline
- Every downloaded file must start with the SAS transport header; every expected variable must exist.
- Exclusion flow numbers add up; weighted prevalence (10.4 %) is close to published NHANES estimates.
- Models refitted in later scripts reproduce the validation AUC of script 02 to every digit.
- Thresholds are chosen on development data only, never on validation data.
- `07_trace_numbers.py` confirms that every decimal number in the paper comes from a results file.

## Data source and notes
NHANES is conducted by the US National Center for Health Statistics (NCHS), CDC: <https://wwwn.cdc.gov/nchs/nhanes/>. In 2017–2023 self-rated health is taken from `HUQ010` (the older `HSD010` item is not released for these cycles). `pandas.read_sas` reads XPORT zero weights as about 5e-79, so examination weights are filtered with `> 1e-6`.

## Citation
If you use this code, please cite the paper (citation details will be added after publication).

## License
Code: MIT (see `LICENSE`). NHANES data are public-domain US government data.
