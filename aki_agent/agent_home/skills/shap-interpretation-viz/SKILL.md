---
name: shap-interpretation-viz
description: Train a model on a workspace table and explain it with SHAP plots (global bar, beeswarm, heatmap, single-feature dependence, single-sample waterfall) using mcp__aki__train_model and mcp__aki__viz_shap_* tools. Use when the user asks which features drive predictions, for model interpretation, or for SHAP figures.
---

# SHAP interpretation (from 作业2 `shap-interpretation-viz`)

SHAP tools only accept models trained in this workspace by `mcp__aki__train_model` (uploaded model
files are never loaded, because unpickling executes code).

1. Train: `train_model(data_path, target, features="", model="gbdt"|"rf"|"linear", task_type="classification"|"regression", cv_folds=5)`.
   It returns `name` (use it as `model` below) and out-of-fold metrics (AUROC, AP, Brier, … for binary
   classification; R², MAE, RMSE for regression). Hyper-parameters are fixed; metrics are internal validation.
2. Explain (all take `model`, optional `X_path` — defaults to the training table — and `max_samples`, default 500):
   - `viz_shap_bar` — global importance (mean |SHAP|)
   - `viz_shap_beeswarm` — direction of effect (high/low feature values)
   - `viz_shap_heatmap` — samples × features
   - `viz_shap_dependence(feature, interaction="")` — one feature's effect; start with the top-ranked feature
   - `viz_shap_waterfall(sample_index)` — one sample's prediction breakdown
3. Pipelines are split automatically (preprocessing + estimator) so tree models use the exact TreeExplainer and
   linear models the LinearExplainer.

When reporting: SHAP values describe the model fitted on all training rows (in-sample), not causal effects;
do not invent clinical meanings for anonymous features such as `X_9`. Multi-class random-forest models produce
one figure per class (`..._Class_k.png`).
