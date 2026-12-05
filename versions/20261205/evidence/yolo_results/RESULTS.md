# yolo 三种子配对复验

每次预定完整预算均已实际完成。下表mean±sample SD(ddof=1)，三种子条件微调，不作普遍最优或强显著性结论。

|配方|选择点|分类Macro-mAP|检测mAP50|前景mIoU|
|---|---|---|---|---|
|111|best|0.997112 ± 0.002412|0.962926 ± 0.001713|0.783226 ± 0.001466|
|111|last|0.997396 ± 0.002119|0.958776 ± 0.002964|0.781536 ± 0.001660|
|312|best|0.997325 ± 0.001774|0.963419 ± 0.004089|0.786174 ± 0.001751|
|312|last|0.997839 ± 0.001739|0.959843 ± 0.003510|0.784583 ± 0.002962|

## 配对差值：312减111

|选择点|分类|检测|分割|
|---|---|---|---|
|best|+0.000212 ± 0.001593|+0.000493 ± 0.004729|+0.002948 ± 0.003217|
|last|+0.000443 ± 0.000668|+0.001067 ± 0.002426|+0.003047 ± 0.002054|

Three conditional fine-tuning seeds share the same historical course initializer and already-used development validation. Best is one checkpoint chosen by internal three-task mean, not three task peaks. Also report fixed last epoch. GPU logs, not mixed CPU/GPU best values. No confirmatory p-values or new independent test.
