---
description: 训练模型并用 SHAP 解释
argument-hint: "[数据文件] [目标列] [gbdt|rf|linear]"
---
请训练模型并做 SHAP 解释（使用 shap-interpretation-viz 技能）。参数：$ARGUMENTS
（未指定模型时用 gbdt；未指定数据或目标列时先确认。）

1. train_model，报告交叉验证的样本外指标（二分类：AUROC、AP、Brier、0.5 阈值下的敏感度和特异度）。
2. 画 viz_shap_bar、viz_shap_beeswarm、最重要特征的 viz_shap_dependence、一个阳性样本的 viz_shap_waterfall。
3. 解释主要特征的作用方向，并说明这是内部验证与样本内解释，不作临床结论。
