# 完整单模型候选复核（尚非最终冻结）

固定640/beta.75/alpha0/delta1/gamma1/T1；每行一个真实checkpoint、117图、一次共享前向。

|ID|run / epoch|分类|检测|分割|固定三任务非支配|
|---|---|---|---|---|---|
|1|research_20261205_yolojoint_loss111_s42 / 27|0.999359|0.964928|0.787281|False|
|2|research_20261205_yolojoint_loss312_s42 / 15|1.000000|0.968355|0.784242|True|
|3|research_20261205_yolojoint_loss312_s42 / 37|1.000000|0.965598|0.789126|False|
|4|research_20261205_yolojoint_loss312_s42 / 44|1.000000|0.961957|0.792447|False|
|5|research_20261205_yolojoint_loss312_s42 / 48|1.000000|0.963640|0.788470|False|
|6|research_20261205_yolojoint_loss111_s43 / 32|0.999827|0.961713|0.787845|False|
|7|research_20261205_yolojoint_loss312_s43 / 17|1.000000|0.970074|0.773653|True|
|8|research_20261205_yolojoint_loss312_s43 / 32|1.000000|0.960282|0.787033|False|
|9|research_20261205_yolojoint_loss111_s44 / 58|0.999359|0.962156|0.788952|False|
|10|research_20261205_yolojoint_loss312_s44 / 28|1.000000|0.968044|0.789336|True|
|11|research_20261205_yolojoint_loss312_s44 / 58|1.000000|0.963334|0.792363|False|
|12|research_20261205_yolojoint_loss312_s44 / 59|1.000000|0.963510|0.795069|True|
|13|research_20261205_yolojoint_loss312_s44 / 60|1.000000|0.963229|0.794585|False|

All same already-used development set. Finite saved raw-frontier/mean-best candidates, not an exhaustive search of all models or inference settings. Three-seed study summaries remain separate. No hidden test data.

新训练门槛、复验和最终候选仍需按协议结束；不把检测或分割单项最高点拼接为一个模型。
