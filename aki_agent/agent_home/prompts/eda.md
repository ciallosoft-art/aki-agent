---
description: 对数据集做探索性分析（EDA）
argument-hint: "[数据文件] [目标列]"
---
请对工作区中的数据做探索性数据分析（使用 data-exploration 技能）。数据文件/目标列：$ARGUMENTS
（未指定时先用 list_files 找到 uploads/ 下的数据，并根据 preview_table 判断目标列；不确定就先问我。）

依次完成：数据概览与列类型、缺失诊断、目标类别平衡、互信息特征排序、数值特征相关性热图、前几个重要特征的分组比较。
每一步给出关键数字和图片（Markdown 图片语法），最后用 5 条以内的要点总结。
