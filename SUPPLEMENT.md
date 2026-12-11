# Supplementary material

Supplement to *Finding More Albuminuria at the Same Testing Budget: A No-Laboratory Model versus the "Diabetes or Hypertension" Rule, Validated in NHANES 2021–2023*.

## Table S1. Raw-unit logistic equation (development data, NHANES 2017–Mar 2020)

Risk = 1 / (1 + e^(−L)), where L = intercept + Σ coefficient × value. Missing values are replaced by the development median (age 52, BMI 28.7, waist 99.4 cm, SBP 122, DBP 74 mmHg, income-to-poverty ratio 2.22) or by the reference / most common category. References: female, non-Hispanic White, less than high school, excellent/very good self-rated health. Testing cut-off used in the paper: predicted risk ≥ about 9% (0.0914).

| Term | Coef. | SE |
|---|---:|---:|
| Intercept | −5.395 | 0.386 |
| Borderline diabetes | 0.183 | 0.192 |
| Age, years | 0.0116 | 0.0028 |
| Cardiovascular disease | 0.359 | 0.106 |
| (age − 50)²/100 | 0.0604 | 0.0133 |
| Stroke | −0.055 | 0.133 |
| BMI, kg/m² | 0.0210 | 0.0090 |
| Current smoker | 0.095 | 0.094 |
| Waist, cm | −0.0097 | 0.0042 |
| Mexican American | 0.195 | 0.126 |
| Systolic BP, mmHg | 0.0164 | 0.0025 |
| Other Hispanic | −0.087 | 0.132 |
| Diastolic BP, mmHg | 0.0060 | 0.0042 |
| Non-Hispanic Black | 0.068 | 0.093 |
| Income-to-poverty ratio | −0.098 | 0.027 |
| Non-Hispanic Asian | 0.332 | 0.124 |
| Male | −0.042 | 0.074 |
| Other/multiracial | 0.322 | 0.160 |
| Diagnosed hypertension | 0.429 | 0.080 |
| High-school education | −0.113 | 0.102 |
| Diagnosed diabetes | 1.174 | 0.083 |
| Beyond high school | −0.064 | 0.096 |
| Self-rated health good | 0.264 | 0.090 |
| Self-rated health fair/poor | 0.474 | 0.100 |

**Worked examples (equation).** A 60-year-old non-Hispanic White adult with diagnosed diabetes and hypertension, BMI 30, waist 100 cm, BP 140/80 mmHg, income-to-poverty ratio 2.2, education beyond high school and good self-rated health has a predicted risk of about 35%. A 35-year-old with no conditions, BMI 26, BP 118/72 mmHg and excellent self-rated health has about 4%. Without missing-data flags (median imputation) the equation's validation AUC is 0.767 and it slightly over-estimates risk (11.0% predicted, 10.4% observed).

## Table S2. Subgroup results, NHANES 2021–2023 (survey-weighted)

Gain = model minus rule sensitivity (percentage points), with design-based (Rao–Wu) 95% CI. The cut-off was fixed for the whole population, so the share tested differs by subgroup.

| Subgroup | n | Cases | AUC | Tested, rule % | Tested, model % | Sensitivity, rule % | Sensitivity, model % | Gain (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Age 20–44 | 1,923 | 102 | 0.63 | 13.6 | 11.8 | 36.8 | 37.7 | 1.0 (−4.6, 6.1) |
| Age 45–64 | 2,009 | 240 | 0.76 | 45.1 | 40.5 | 72.7 | 74.7 | 1.9 (−4.9, 9.1) |
| Age ≥65 | 1,938 | 377 | 0.73 | 63.0 | 72.5 | 80.2 | 90.4 | 10.2 (4.9, 15.2) |
| Men | 2,650 | 362 | 0.81 | 35.9 | 35.0 | 73.4 | 78.6 | 5.1 (0.3, 9.2) |
| Women | 3,220 | 357 | 0.73 | 34.6 | 35.1 | 62.9 | 68.2 | 5.3 (1.7, 9.4) |
| Non-Hispanic White | 3,465 | 387 | 0.76 | 35.0 | 32.6 | 65.9 | 69.7 | 3.8 (−0.1, 7.7) |
| Non-Hispanic Black | 724 | 130 | 0.77 | 47.8 | 49.3 | 75.7 | 84.3 | 8.6 (−0.9, 17.2) |
| Hispanic | 983 | 104 | 0.73 | 30.2 | 30.0 | 58.3 | 62.2 | 3.9 (−3.6, 11.0) |
| Non-Hispanic Asian | 327 | 46 | 0.80 | 28.7 | 34.6 | 71.7 | 80.3 | 8.6 (1.2, 18.7) |

## Table S3. Broader comparator rules, NHANES 2021–2023 (survey-weighted)

Each rule is compared with the frozen logistic model at the rule's own share tested (threshold fixed on 2017–2020 out-of-fold predictions). CVD = heart failure, coronary heart disease or heart attack. Design-based (Rao–Wu, B = 1000) 95% CI. Script: `code/13_expanded_rule_missing.py`.

| Rule | Tested, rule % | Tested, model % | Sensitivity, rule % | Sensitivity, model % | Gain (95% CI) |
|---|---:|---:|---:|---:|---|
| Diabetes or hypertension (main) | 35.2 | 35.0 | 68.0 | 73.2 | 5.2 (1.8, 8.7) |
| + CVD or stroke | 37.3 | 37.5 | 69.9 | 75.3 | 5.4 (2.7, 8.2) |
| + age ≥65 | 43.5 | 42.6 | 76.4 | 79.0 | 2.7 (−0.3, 5.9) |
| + CVD, stroke or age ≥65 | 44.6 | 43.4 | 76.9 | 79.4 | 2.5 (−0.4, 5.5) |

## Table S4. Adults with and without UACR, NHANES 2021–2023 (interview-weighted)

Adults ≥20 years, not pregnant (n = 7,768). Of the 1,898 without UACR, 1,745 were interviewed but not examined.

| | With UACR (n = 5,870) | Without UACR (n = 1,898) |
|---|---:|---:|
| Mean age, years | 49.2 | 47.9 |
| Male, % | 48.8 | 48.6 |
| Diagnosed diabetes, % | 11.9 | 9.3 |
| Diagnosed hypertension, % | 31.9 | 29.9 |
| CVD or stroke, % | 9.1 | 9.0 |
| Meets diabetes-or-hypertension rule, % | 35.7 | 32.5 |
| Fair/poor self-rated health, % | 16.4 | 17.7 |
| Age ≥65, % | 22.5 | 23.1 |
| Income < 1.3 × poverty line, % | 18.5 | 21.9 |

Re-weighting the analysed adults by the inverse probability of having UACR (logistic model on the interview variables above plus ethnicity; AUC 0.63, weights 1.13–2.53) gives a main gain of 5.8 points (2.5, 9.0), against 5.2 unweighted for missingness.

## Table S5. Portable points card without the income item, NHANES 2021–2023 (survey-weighted)

Refitted on development data without the US-specific income item (`4_code/15_xgb_recal_shap_portable_card.py`). Test if the total is 4 or more.

| Item | Points |
|---|---|
| Age 40–69 years | 1 |
| Age ≥70 years | 3 |
| Systolic BP 140–159 mmHg | 2 |
| Systolic BP ≥160 mmHg | 4 |
| Diagnosed diabetes | 5 |
| Diagnosed hypertension | 2 |
| Cardiovascular disease | 1 |
| Self-rated health good | 1 |
| Self-rated health fair or poor | 2 |

| Group | Strategy | Tested, % | Cases found, % | Gain vs rule (95% CI) |
|---|---|---|---|---|
| All adults (n = 5,870) | DM-or-HTN rule | 35.2 | 68.0 | – |
| | Portable card (AUC 0.762, 0.729–0.793) | 34.0 | 70.4 | 2.3 (−0.9, 5.6) |
| Non-Hispanic Asian (n = 327, 46 cases) | DM-or-HTN rule | 28.7 | 71.7 | – |
| | Portable card (AUC 0.824) | 25.2 | 62.6 | −9.1 (−29.3, 6.6) |
| | Full logistic model (AUC 0.799) | 34.6 | 80.3 | 8.6 (1.2, 18.7) |

The card keeps its discrimination without income but loses most of its gain, and in Asian adults it tests fewer people than the rule and finds fewer cases. The full model's estimate there is positive but rests on the same 46 cases, so neither result says anything direct about India. The card should be recalibrated on local data (for example, an Indian cohort) before use outside the US.

## Table S6. TreeSHAP attribution, tuned XGBoost, NHANES 2021–2023

Mean absolute SHAP value (log-odds), summed over each original variable's one-hot and missing-flag columns.

| Variable | Mean abs. SHAP | Share, % |
|---|---|---|
| Diagnosed diabetes | 0.376 | 21.3 |
| Systolic BP | 0.262 | 14.8 |
| Age | 0.228 | 12.9 |
| Diagnosed hypertension | 0.226 | 12.8 |
| Self-rated health | 0.122 | 6.9 |
| Income-to-poverty ratio | 0.121 | 6.8 |
| BMI | 0.112 | 6.3 |
| Ethnicity | 0.096 | 5.4 |
| Waist | 0.066 | 3.7 |
| Cardiovascular disease | 0.052 | 3.0 |
| Diastolic BP | 0.050 | 2.8 |
| Education | 0.032 | 1.8 |
| Male sex | 0.019 | 1.1 |
| Current smoker | 0.007 | 0.4 |
| Stroke, borderline diabetes | <0.001 | 0.0 |

Tuned XGBoost after Platt recalibration (fitted on out-of-fold development predictions; a = 0.011, b = 1.003, so essentially unchanged): calibration slope 1.13 (logistic 1.05). At the rule's testing share (35.5% tested) it found 74.7% of cases: gain 6.7 (3.5, 9.9) over the rule and 1.5 (−0.4, 3.2) over logistic regression.


## Table S7. Twenty years of NHANES: frozen model vs rules in ten unseen cycles (survey-weighted)

Model and thresholds fixed on 2017–2020 and applied unchanged. R2 = diabetes or hypertension or age ≥ 65 (model threshold matched to R2's development share, as in Table S3). 1999–2008 UACR computed from URXUMA/URXUCR; pre-2007 urine creatinine adjusted by the NHANES 2007–08 bridging equations. Design-based Rao–Wu 95% CIs, B = 1,000 (script 16c). Nine cycles pre-date development, so they test transfer backward in time.

| Cycle | n (cases) | Prev., % | AUC | Rule: tested / found, % | Model: tested / found, % | Gain (95% CI) | R2: tested / found, % | Model@R2: tested / found, % | Gain vs R2 (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| 1999–2000 | 4,067 (619) | 11.0 | 0.725 | 27.1 / 49.3 | 29.2 / 58.7 | 9.4 (5.3, 12.5) | 34.2 / 62.2 | 36.9 / 64.9 | 2.7 (−2.5, 7.0) |
| 2001–2002 | 4,577 (625) | 9.9 | 0.772 | 28.1 / 54.8 | 29.9 / 67.2 | 12.3 (7.8, 16.8) | 34.2 / 65.7 | 36.9 / 73.5 | 7.9 (5.0, 10.9) |
| 2003–2004 | 4,379 (574) | 9.6 | 0.739 | 32.5 / 55.1 | 32.6 / 64.8 | 9.8 (7.8, 11.9) | 38.7 / 66.4 | 40.0 / 70.3 | 3.9 (1.0, 7.1) |
| 2005–2006 | 4,305 (585) | 10.1 | 0.752 | 33.3 / 60.6 | 31.2 / 68.7 | 8.2 (4.2, 12.3) | 39.4 / 69.0 | 38.4 / 73.5 | 4.6 (1.4, 8.6) |
| 2007–2008 | 5,468 (781) | 10.3 | 0.752 | 33.4 / 61.0 | 30.8 / 65.9 | 4.9 (3.0, 7.1) | 39.2 / 70.3 | 38.0 / 71.4 | 1.0 (−1.9, 4.0) |
| 2009–2010 | 5,861 (643) | 8.2 | 0.738 | 32.4 / 60.5 | 30.4 / 64.4 | 3.9 (0.2, 7.6)ᵃ | 38.0 / 67.1 | 38.2 / 69.2 | 2.2 (0.04, 4.8) |
| 2011–2012 | 5,144 (669) | 9.6 | 0.748 | 34.7 / 61.9 | 32.3 / 65.5 | 3.6 (−0.2, 7.1) | 40.5 / 68.0 | 39.8 / 72.4 | 4.4 (−0.4, 8.6) |
| 2013–2014 | 5,404 (661) | 10.4 | 0.733 | 38.0 / 62.9 | 35.5 / 65.7 | 2.7 (−0.8, 6.4) | 43.7 / 68.4 | 42.8 / 71.8 | 3.4 (0.1, 6.5) |
| 2015–2016 | 5,279 (678) | 10.4 | 0.736 | 36.0 / 61.6 | 35.5 / 68.0 | 6.4 (1.6, 11.0) | 43.1 / 71.0 | 43.0 / 72.7 | 1.8 (−2.7, 6.2) |
| 2021–2023 | 5,870 (719) | 10.4 | 0.767 | 35.2 / 68.0 | 35.0 / 73.2 | 5.2 (1.8, 8.7)ᵃ | 43.5 / 76.4 | 42.6 / 79.0 | 2.7 (−0.3, 5.9)ᵃ |
| **Pooled, 10 cycles** | 50,354 (6554) | 10.0 | 0.746 | 33.3 / 59.9 | 32.4 / 66.4 | 6.5 (5.3, 7.7) | 39.7 / 68.7 | 39.8 / 72.1 | 3.4 (2.1, 4.5) |
| Pooled, 1999–2016 only | 44,484 (5835) | 9.9 | 0.743 | 33.0 / 58.8 | 32.1 / 65.5 | 6.7 (5.5, 7.9) | 39.2 / 67.7 | 39.5 / 71.2 | 3.5 (2.2, 4.7) |

ᵃ CIs from the main analyses (2021–2023: script 13, B = 1,000; 2009–2010: script 11b, B = 500), so the paper shows one set; the 16c re-run gave 1.5–8.9, −0.7–5.9 and 0.3–7.5 (bootstrap error only).

Random-effects (DerSimonian–Laird) pooling of per-cycle gains: vs rule 6.6 (4.7, 8.5), I² 69%; vs R2 3.4 (2.1, 4.7), I² 30%. Gain positive in 10/10 cycles vs the rule (CI above 0 in 8) and 10/10 vs R2 (CI above 0 in 5).
Sensitivity, unadjusted pre-2007 creatinine (10 cycles pooled): gain 6.2 vs rule, 3.3 vs R2.
Older-cycle calibration slopes (full model, 2011–12 / 2013–14 / 2015–16): 1.00 / 0.96 / 0.99; Muntner tool AUC 0.710 / 0.683 / 0.674 vs full model 0.748 / 0.733 / 0.736 (script 08b).

**Equity, ten cycles pooled** (within a group the model may test more or fewer adults than the rule):

| Group | n (cases) | Rule: tested / found, % | Model: tested / found, % | Gain (95% CI) | AUC |
|---|---|---|---|---|---|
| Men | 24,729 (3218) | 32.7 / 64.5 | 30.4 / 71.2 | 6.7 (4.9, 8.4) | 0.789 |
| Women | 25,625 (3336) | 33.8 / 56.1 | 34.3 / 62.5 | 6.4 (4.6, 8.0) | 0.712 |
| Age ≥ 65 | 12,989 (3121) | 64.4 / 77.0 | 78.1 / 91.8 | 14.8 (13.0, 16.7) | 0.714 |
| Age < 65 | 37,365 (3433) | 26.5 / 49.3 | 22.4 / 50.7 | 1.4 (−0.3, 2.9) | 0.703 |
| Mexican American | 8,330 (1167) | 24.5 / 52.7 | 36.0 / 66.9 | 14.2 (11.0, 17.5) | 0.733 |
| Non-Hispanic Asian (2011–2023 only) | 2,315 (245) | 27.3 / 59.3 | 37.2 / 71.6 | 12.3 (7.0, 17.0) | 0.746 |
| Non-Hispanic Black | 9,973 (1542) | 41.6 / 69.9 | 43.8 / 75.7 | 5.8 (3.8, 8.0) | 0.752 |
| Non-Hispanic White | 23,479 (2816) | 33.7 / 58.7 | 29.8 / 63.9 | 5.2 (3.4, 6.8) | 0.743 |
| Other / multiracial | 2,026 (276) | 32.1 / 63.2 | 43.9 / 77.1 | 13.9 (8.6, 20.0) | 0.758 |
| Other Hispanic | 4,231 (508) | 28.2 / 55.9 | 25.4 / 57.9 | 2.0 (−1.0, 4.9) | 0.740 |
| Income < 1.3× poverty | 13,784 (2215) | 34.8 / 62.1 | 45.9 / 74.2 | 12.1 (10.3, 14.0) | 0.735 |
| Income ≥ 1.3× poverty | 32,037 (3662) | 32.8 / 59.1 | 28.0 / 62.6 | 3.5 (1.9, 5.1) | 0.739 |
| Income missing | 4,533 (677) | 34.0 / 58.6 | 39.4 / 69.0 | 10.4 (6.6, 14.4) | 0.743 |

Spread in sensitivity across the five main race-ethnic groups: rule 17.2, model 17.9 points. Income gap (low minus higher income): rule 3.0, model 11.6 points, because the model tests low-income adults far more. Almost all of the pooled gain is in adults aged ≥ 65.

**Mortality, 1999–2016 cycles, deaths to 31 Dec 2019** (44,414 linked adults, 7,607 deaths, median 9.9 years):

| Measure | Rule | Model | Gain (95% CI) | Rule + age ≥ 65 | Model at its share | Gain (95% CI) |
|---|---|---|---|---|---|---|
| % of adults with albuminuria who later died that would be tested (2,357) | 76.7 | 90.5 | 13.8 (11.8, 15.7) | 92.6 | 93.3 | 0.6 (−1.0, 2.2) |
| … who later died of heart, cerebrovascular or kidney disease (943) | 80.6 | 93.3 | 12.8 (9.6, 16.1) | 94.9 | 95.2 | 0.4 (−2.1, 2.6) |

Outside the rule: model-flagged 28.9 vs not flagged 3.8 deaths per 1,000 person-years, age/sex HR 1.95 (1.70, 2.18); albuminuria HR 1.90 (1.67, 2.15). Outside rule + age ≥ 65: model-flagged 7.6 vs 2.7, HR 2.27 (1.93, 2.63). Swapped-in vs swapped-out adults (Table 4): HR 1.93 (1.61, 2.31). Missed cases the model recovers 52.0 vs 7.5 per 1,000 person-years. Survey-weighted Cox models (Breslow ties) stratified by cycle, 95% CI from 1,000 Rao-Wu design bootstrap replicates (script 18); unweighted estimates were 1.60 (1.46, 1.76), 1.76 (1.60, 1.94), 1.91 (1.67, 2.18) and 1.53 (1.30, 1.80). These show risk, not benefit of testing.

## Figure S1. Decision curves, NHANES 2021–2023

Moved from the paper for space: `figures/fig3_decision_curve.pdf`. Both no-lab models had higher net benefit than the guideline at every threshold from 2% to 40%; the Muntner tool was close to the guideline.

## Table S8. Survey-weighted characteristics of the development and validation cohorts (mean or %)

| | 2017–20 all | 2017–20 UACR≥30 | 2017–20 UACR<30 | 2021–23 all | 2021–23 UACR≥30 | 2021–23 UACR<30 |
|---|---|---|---|---|---|---|
| n (unweighted) | 8,234 | 1,163 | 7,071 | 5,870 | 719 | 5,151 |
| Age, years | 48.5 | 56.2 | 47.6 | 48.9 | 58.6 | 47.8 |
| Male, % | 48.7 | 45.3 | 49.0 | 48.9 | 48.5 | 48.9 |
| Non-Hispanic Black, % | 11.3 | 14.9 | 10.8 | 10.9 | 14.8 | 10.5 |
| BMI, kg/m² | 29.8 | 30.9 | 29.7 | 29.7 | 31.1 | 29.5 |
| Systolic BP, mmHg | 122.1 | 130.6 | 121.1 | 121.2 | 131.6 | 120.0 |
| Diagnosed diabetes, % | 11.5 | 35.2 | 8.8 | 11.7 | 35.9 | 8.9 |
| Diagnosed hypertension, % | 32.9 | 58.5 | 29.9 | 31.5 | 59.9 | 28.2 |
| Meets DM-or-HTN rule, % | 36.4 | 67.3 | 32.8 | 35.2 | 68.0 | 31.4 |
| Cardiovascular disease, % | 6.8 | 15.7 | 5.7 | 6.8 | 21.2 | 5.1 |
| Current smoker, % | 16.6 | 16.7 | 16.6 | 14.6 | 17.1 | 14.3 |
| Fair/poor self-rated health, % | 18.4 | 30.7 | 17.0 | 16.5 | 33.2 | 14.5 |

## Table S9. Model benchmark by cycle, and non-Hispanic Asian adults (script 17)

**(a) Weighted AUC of each frozen model in the ten unseen cycles.** Settings pre-specified; thresholds from development out-of-fold predictions.

| Cycle | Logistic | XGBoost | LightGBM | EBM |
|---|---|---|---|---|
| 1999–2000 | 0.725 | 0.718 | 0.718 | 0.728 |
| 2001–2002 | 0.772 | 0.767 | 0.767 | 0.779 |
| 2003–2004 | 0.739 | 0.748 | 0.744 | 0.753 |
| 2005–2006 | 0.752 | 0.751 | 0.751 | 0.764 |
| 2007–2008 | 0.752 | 0.763 | 0.757 | 0.770 |
| 2009–2010 | 0.738 | 0.744 | 0.738 | 0.750 |
| 2011–2012 | 0.748 | 0.747 | 0.746 | 0.760 |
| 2013–2014 | 0.733 | 0.750 | 0.745 | 0.753 |
| 2015–2016 | 0.736 | 0.727 | 0.726 | 0.741 |
| 2021–2023 | 0.767 | 0.775 | 0.779 | 0.785 |

At exactly the logistic model's testing share in each cycle, pooled sensitivity was 66.4% (logistic), 66.6% (XGBoost), 65.9% (LightGBM) and 67.2% (EBM).

**(b) Why the 7-item card (no income item) under-selects non-Hispanic Asian adults, 2021–2023.**

| | Asian adults | All adults |
|---|---|---|
| n (cases) | 327 (46) | 5870 (719) |
| Albuminuria prevalence, % | 12.2 | 10.4 |
| Mean predicted risk, full logistic model, % | 11.5 | 10.8 |
| Tested by DM/HTN rule, % | 28.7 | 35.2 |
| Mean age, years | 44.5 | 48.9 |
| Aged ≥65, % | 14.6 | 22.4 |
| Mean BMI | 25.0 | 29.7 |
| Diagnosed diabetes, % | 9.1 | 11.7 |
| Diagnosed hypertension, % | 26.2 | 31.5 |
| Cardiovascular disease, % | 3.4 | 6.8 |
| Fair/poor health, % | 13.1 | 16.5 |
| Mean card score, points | 2.6 | 3.2 |

**(c) Fixes fitted on 2017–2020 Asian adults (n=998, 135 cases), applied unchanged to 2021–2023 Asian adults.** Group cut-off: matched to the rule's share among development Asian adults (31.9%). Intercept-only recalibration: logit shift so mean predicted risk equals observed prevalence among development Asian adults (full model shift -0.01; card shift +0.18 logit = +1 point at 0.24 logit per point).

| Strategy | Tested, % | Cases found, % | Gain vs rule (95% CI) |
|---|---|---|---|
| DM/HTN rule | 28.7 | 71.7 | – |
| Full logistic, global threshold | 34.6 | 80.3 | 8.6 (1.1 to 18.1) |
| Full logistic, group threshold | 24.0 | 66.8 | -4.8 (-20.0 to 7.3) |
| Full logistic, intercept-recalibrated | 34.6 | 80.3 | 8.6 (1.1 to 18.1) |
| Card, global cut-off (≥4) | 25.2 | 62.6 | -9.1 (-31.0 to 6.1) |
| Card, group cut-off | 25.2 | 62.6 | -9.1 (-31.0 to 6.1) |
| Card, intercept-recalibrated (+1 point) | 33.5 | 80.3 | 8.6 (1.1 to 18.1) |

Observed prevalence 12.2%; full-model mean prediction 11.5%. Weighted AUC in Asian adults: full model 0.799, card 0.824, rule 0.744. Only 46 cases: CIs are wide. The global-card row uses this script's bootstrap; the paper quotes −29.3 to 6.6 from script 15 (same point estimate, different random draws).


## Table S10. Models without race-ethnicity, and without race-ethnicity and income (scripts 18 and 19)

| | Full model | Without race-ethnicity | Without race-ethnicity and income |
|---|---|---|---|
| Weighted AUC, 2021–2023 | 0.767 | 0.766 | 0.765 |
| Calibration slope, 2021–2023 | 1.05 | 1.07 | 1.08 |
| Adults tested, % | 35.0 | 35.3 | 34.4 |
| Cases found, % | 73.2 | 73.9 | 71.4 |
| Gain over the rule, 2021–2023 (95% CI) | 5.2 (1.8, 8.7) | 5.9 (2.3, 9.5) | 3.3 (−0.6, 7.4) |
| Difference vs full model, 2021–2023 (95% CI) | – | 0.7 (−1.0, 2.3) | −1.9 (−3.9, −0.1) |
| Gain over the rule, ten cycles pooled (95% CI) | 6.5 (5.2, 7.6) | 6.9 (5.6, 8.0) | 6.2 (5.0, 7.4) |
| Gain over rule + age ≥65, ten cycles pooled | 3.4 (2.2, 4.6) | 3.2 (2.0, 4.3) | 2.5 (1.4, 3.6) |
| Cycles with a positive gain over the rule | 10/10 | 10/10 | 10/10 |
| Gain for confirmed albuminuria, 2009–2010 | 2.7 | 2.2 | 4.1 |

Same settings and equal-share threshold on development out-of-fold predictions; Rao-Wu design bootstrap (1,000 replicates in 2021–2023, 500 pooled). Script 19 re-ran the full model's CIs with new random draws, so its pooled CIs differ from Table S7 in the last digit; the paper quotes the main-analysis CIs for the full model. Script 18's earlier CI for the model without race-ethnicity and income (−1.0, 7.5) is superseded by this run (−0.6, 7.4).

## Table S11. Other learners, NHANES 2021–2023 (scripts 15 and 17; moved from the main text)

| Model | CV AUC 2017–20 | AUC | ΔAUC vs logistic (95% CI) | Slope | Found, % (tested, %) | Ten cycles: gain (tested, %) |
|---|---|---|---|---|---|---|
| Logistic (L2) | 0.755 | 0.767 | – | 1.05 | 73.2 (35.0) | 6.5 (32.4) |
| XGBoost | 0.754 | 0.775 | +0.008 (−0.003, 0.020) | 1.02 | 72.4 (34.9) | 7.5 (33.3) |
| LightGBM | 0.751 | 0.779 | +0.012 (−0.001, 0.026) | 1.01 | 73.4 (35.1) | 7.3 (33.9) |
| EBM | 0.760 | 0.785 | +0.018 (0.008, 0.028) | 1.05 | 74.4 (35.7) | 8.7 (33.8) |
| XGBoost, tuned (30 random settings) | – | 0.782 | +0.015 (0.006, 0.024) | 1.13 | +1.5 (−0.4, 3.2) vs logistic | – |

Guideline testing share. The EBM's +1.2 points partly reflects testing 0.7 points more adults; at the logistic share it found 0.7 more cases (2021–2023 and ten cycles). Platt recalibration did not improve the tuned XGBoost's slope.

## Table S12. Joint kidney outcome, NHANES 2021–2023 (script 12; moved from the main text)

| Outcome | Cases | Rule found, % | Model found, % | Gain (95% CI) | Model AUC |
|---|---|---|---|---|---|
| eGFR <60 (CKD-EPI 2021) or UACR ≥30 mg/g | 923 | 68.1 | 73.4 | 5.3 (2.1, 8.5) | 0.786 |
| eGFR <60 alone | – | 74.0 | 77.4 | 3.5 (−1.2, 8.0) | – |

## Table S13. Testing cost (script 10; moved from the main text)

Cost per UACR test $49 ($36–64; 2021 US dollars; Cusick et al. 2023); India Rs 129–152 (CGHS rate list, item LB246).

| | Guideline | Model at the same share |
|---|---|---|
| Cost per case found, US$ | 244 (179–319) | 225 (166–294) |
| Cost per case found, Rs (US tests-per-case ratios) | 643–757 | 593–699 |
| US tests, millions | 83.3 | 82.8 |

The model needs 0.50 million fewer tests nationally (about $24.5 million, $18.0–32.0 million). Adding model-selected adults to the rule costs 7.0–9.4 tests ($344–460) per extra case; moving from the model at 35% to the broadest age-inclusive rule costs about 25 tests ($909–1,616) per extra case. Testing stage only; not a cost-effectiveness analysis.

## Table S14. Who is swapped in and out at the guideline testing share (script 17; moved from the main text)

| Group (rule / model) | Adults, % | Prevalence, % | Share of cases, % | Age ≥65, % | Fair/poor health, % | SBP ≥140, % | Deaths per 1,000 PY |
|---|---|---|---|---|---|---|---|
| Tested by both | 27.8 | 23.9 | 63.8 | 46.3 | 32.9 | 28.5 | 30.5 |
| Swapped in (− / +) | 7.3 | 13.5 (10.0–17.1) | 9.4 | 46.4 | 29.5 | 38.9 | 28.9 |
| Swapped out (+ / −) | 7.5 | 5.9 (3.3–8.7) | 4.2 | 16.6 | 7.4 | 1.0 | 5.8 |
| Tested by neither | 57.5 | 4.1 | 22.5 | 8.5 | 8.0 | 2.0 | 3.8 |

2021–2023, survey-weighted; mortality columns from 1999–2016 linked to deaths to 2019.

## Table S15. Best simple rule at the guideline's budget (script 19)

All 2,047 'test if any of up to 3 items' rules from 23 no-lab binary items, scored on 2017–2020 only. Budget = the guideline's development share, 36.4%; 765 rules within it.

Top rules within budget, development data (weighted):

| Rule | Items | Tested, % | Cases found, % |
|---|---|---|---|
| Diabetes or hypertension (the guideline) | 2 | 36.4 | 67.3 |
| Diabetes or age ≥65 or BP ≥140/90 | 3 | 35.6 | 65.3 |
| Diabetes or age ≥75 or SBP ≥130 | 3 | 34.6 | 64.7 |
| Hypertension or age ≥75 or SBP ≥160 | 3 | 36.4 | 64.0 |
| Diabetes or age ≥60 or SBP ≥160 | 3 | 35.5 | 63.7 |
| Diabetes or CVD/stroke or SBP ≥130 | 3 | 35.5 | 63.7 |

With 1 or 2 more points of testing allowed, the best rules only add SBP ≥160 or ≥150 to the guideline.

Validation (frozen rules; model threshold matched to each rule's development share):

| Rule | Data | Rule tested / found, % | Model tested / found, % | Gain (95% CI) |
|---|---|---|---|---|
| Diabetes, age ≥65 or BP ≥140/90 | 2021–2023 | 37.0 / 71.5 | 34.2 / 72.9 | 1.4 (−1.1, 4.1) |
| | ten cycles pooled | 31.9 / 64.3 | 31.6 / 65.9 | 1.6 (0.7, 2.8); RE 2.0 (1.1, 3.0), I² 0%; positive in 9/10 |
| | confirmed, 2009–2010 | 30.8 / 73.5 | 29.7 / 75.9 | 2.4 (−1.3, 6.6) |
| Diabetes, age ≥70 or SBP ≥140 | 2021–2023 | 29.3 / 65.0 | 28.5 / 66.7 | 1.8 (−1.4, 5.1) |
| | ten cycles pooled | 26.5 / 59.5 | 26.0 / 60.4 | 0.9 (−0.2, 2.0) |

In 2021–2023 the model matched to the rule's realised share (37.0%) would find 74.8% (uses test data; sensitivity analysis only). Survey weights: pooling per NCHS guidance (2-year weights / 10; WTMEC4YR for 1999–2002) gives a pooled gain over the guideline of 6.7 vs 6.5 with raw weights.

## TRIPOD+AI reporting checklist

Where each TRIPOD+AI topic (Collins et al., BMJ 2024;385:e078378) is reported. Section numbers refer to the paper; "S" means this supplement. Items marked *not reported* are stated as gaps, not filled in after the fact.

| TRIPOD+AI topic | Where reported |
|---|---|
| Title: development + validation, population, outcome | Title |
| Abstract | Abstract |
| Background, rationale, existing models | 1, Table 1 |
| Objectives (development and temporal validation; comparison with the guideline rule) | 1 |
| Data sources, dates, study design (NHANES cross-sectional; 2017–Mar 2020 vs Aug 2021–Aug 2023; 1999–2016 robustness) | 2.1, 2.6 |
| Participants: eligibility, setting, flow | 2.1, 3.1, Table S8 |
| Data preparation (pre-processing fitted on development data only) | 2.4 |
| Outcome definition and how measured (single spot UACR ≥30 mg/g; confirmed = both samples, 2009–10) | 2.2, 2.6 |
| Predictors: definition, timing, measurement | 2.3 |
| Sample size (8,234 development adults, 1,163 cases, for 16 variables / about 25 model terms; no formal calculation) | 3.1, 4 |
| Missing data: amount and handling (median/mode imputation + indicators; missing-UACR check with inverse-probability weights) | 2.4, 2.6, 3.1, Table S4 |
| Analytical methods: model type, hyper-parameters, tuning, internal validation (5-fold out-of-fold; nested CV for tuning) | 2.4, 2.5, 3.6 |
| Class imbalance (none applied; unweighted fit, 14.1% cases; weighted fit as sensitivity) | 2.5, 3.6 |
| Fairness: performance by sex, age, ethnicity and income; models without race-ethnicity and income | 3.7, 4, Table 2, Tables S2, S5, S7, S9, S10 |
| Model output (predicted probability; cut-off fixed on development data to match the rule's testing share) | 2.5 |
| Training vs evaluation data differences (pre- vs post-pandemic; oscillometric vs auscultatory BP before 2017; creatinine bridging before 2007) | 2.1, 2.6, 3.6 |
| Performance measures: discrimination, calibration, clinical utility, all with design-based CIs | 2.5, 3.2–3.3, 3.6, Figs. 1–2, Table 2, Fig. S1 |
| Comparison with existing rules/models (DM-or-HTN rule, + measured BP, + HbA1c, broader rules; Muntner tool) | 2.4, 3.3, 3.4, 3.6, Table 2, Fig. 2, Tables S3, S7 |
| Benchmark against the best simple rule (all rules of up to 3 no-lab items, chosen on development data) | 2.4, 3.4, Table 2, Fig. 2C, Table S15 |
| Model specification (full equation) and simplified versions (questionnaire-only, 7-item points card, card without income) | Table S1, 3.5, Table 3, Table S5 |
| Explainability (TreeSHAP for tuned XGBoost; EBM; reclassification of who is swapped in and out) | 3.2, 3.3, Tables S6, S11, S14 |
| Ethics | Data, Code and Ethics statement (NCHS Research Ethics Review Board approval with written consent; public de-identified data) |
| Funding and conflicts of interest | Acknowledgments (no specific funding) and Disclosure of Interests (no competing interests). |
| Protocol / registration | *Not registered* |
| Data and code availability | Data, Code and Ethics statement; this repository |
| Patient and public involvement | *None* |
| Interpretation, limitations, usability, future research | 4, 5 |
