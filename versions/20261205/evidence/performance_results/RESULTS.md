# 旋转对照：用户终止未开始项后的实际结果

对照n=3、rot90 n=2；配对差值只用共同seed42/43，不补齐计划、不填零。

|配方|n|取点|分类|检测|分割|
|---|---|---|---|---|---|
|none|3|best|0.981778 ± 0.001346|0.917544 ± 0.001574|0.761550 ± 0.002650|
|none|3|last|0.981294 ± 0.001070|0.916112 ± 0.002195|0.758044 ± 0.004136|
|rot90|2|best|0.984495 ± 0.000153|0.925257 ± 0.005124|0.758265 ± 0.003186|
|rot90|2|last|0.984726 ± 0.000172|0.923279 ± 0.002327|0.756706 ± 0.000981|

User stopped future training. None has 3 completed seeds, rot90 has 2; matched differences use only seeds42/43. Extra completed control44 retained, never treated as a matched candidate. GPU raw best and fixed24, no p-values or hidden test claims.
