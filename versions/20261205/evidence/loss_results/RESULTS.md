# 同条件损失权重2×2实验

12次完整GPU联合微调；种子42/43/44、相同初始化/512/24轮/增强/优化器。下表均为验证值。mean±sample SD，不作三种子强显著性主张。

|权重|选择点|分类Macro-mAP|检测mAP50|前景mIoU|
|---|---|---|---|---|
|111|固定末轮24|0.981325 ± 0.002666|0.912545 ± 0.001714|0.744534 ± 0.002806|
|111|内部均值选best|0.984052 ± 0.001876|0.911987 ± 0.005619|0.745009 ± 0.004445|
|112|固定末轮24|0.980772 ± 0.002815|0.910677 ± 0.002939|0.749202 ± 0.001525|
|112|内部均值选best|0.982504 ± 0.001550|0.912162 ± 0.004140|0.749834 ± 0.004268|
|311|固定末轮24|0.983353 ± 0.003109|0.912922 ± 0.001417|0.741848 ± 0.004190|
|311|内部均值选best|0.984414 ± 0.002967|0.916216 ± 0.000707|0.741904 ± 0.004325|
|312|固定末轮24|0.982385 ± 0.003514|0.911203 ± 0.000234|0.745998 ± 0.004250|
|312|内部均值选best|0.983341 ± 0.003389|0.915167 ± 0.003803|0.744565 ± 0.005251|

## 配对因素效应

每个因素效应对另一因素的两个水平取平均，交互为差中之差；正值表示提高对应指标。

|选择点与效应|分类差值|检测差值|分割差值|
|---|---|---|---|
|best_classification_3_vs_1|+0.000600|+0.003617|-0.004187|
|best_segmentation_2_vs_1|-0.001310|-0.000437|+0.003743|
|best_interaction_difference_of_differences|+0.000475|-0.001224|-0.002165|
|best_312_minus_111|-0.000710|+0.003180|-0.000444|
|last_classification_3_vs_1|+0.001821|+0.000452|-0.002944|
|last_segmentation_2_vs_1|-0.000760|-0.001794|+0.004409|
|last_interaction_difference_of_differences|-0.000415|+0.000148|-0.000518|
|last_312_minus_111|+0.001061|-0.001342|+0.001464|

这是固定共享初始化下的微调对照；不能泛化成所有架构最优权重，也不能把三个任务各自不同checkpoint的最高分拼成一个模型成绩。

All seeds share the same previously trained initialization and development validation images. Variation is conditional fine-tuning randomness; no independent test, no claim of global optimality, causal conclusions restricted to this controlled recipe. Fixed-last CSV has six decimals; best metrics use stored full precision.
