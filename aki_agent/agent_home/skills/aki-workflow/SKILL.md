---
name: aki-workflow
description: End-to-end workflow of the AKI course project (作业2) on an uploaded dataset — data check, EDA, model training with cross-validation, SHAP interpretation and an honest summary with limitations. Use when the user asks for the full analysis, a report, or "the same analysis as the assignment".
---

# AKI project workflow

Follow these steps with the `mcp__aki__*` tools, reporting results after each stage:

1. **Data check** — `list_files`, `preview_table`, `profile_types`, `missingness_matrix`. Confirm the target column
   (AKI datasets usually call it `y`, 1 = positive) and that features are numeric. Ask the user if unclear.
2. **EDA** — `viz_balance_ratio` (class balance), `viz_feature_importance` (mutual information),
   `viz_correlation` on the numeric features, `viz_grouped_box` / `viz_group_difference_tests` for the top features.
3. **Model** — `train_model` with `model="gbdt"` (also `rf` / `linear` if the user wants a comparison). Report
   AUROC, AP, Brier, sensitivity and specificity at threshold 0.5 from `cv_metrics_out_of_fold`.
4. **Interpretation** — `viz_shap_bar`, `viz_shap_beeswarm`, `viz_shap_dependence` for the top feature,
   `viz_shap_waterfall` for one positive sample.
5. **Summary** — key findings with figure links, then limitations: internal validation only (no external cohort),
   small sample, fixed hyper-parameters, in-sample SHAP explanation, anonymous features without a data dictionary,
   no clinical conclusions.

Feature reduction (e.g. "top-8 SHAP features"): selecting features with SHAP computed on all data and then
cross-validating on the same data is optimistic (information leakage). If the user asks for it, say so and present
the result as exploratory.
