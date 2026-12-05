# 本轮研究入口

本轮工作进行中，不代表已完成性能优化，也不把旧提交包改称新研究成果。

- `PROTOCOL.md`：数据边界、损失2×2受控设计、重复种子、推断局限与停止条件。
- `loss_plan.json`、`loss_ablation/execution.json`：12次计划及实际完成/运行状态；原始完整日志在同目录，权重与源码快照在根目录`outputs/research_20261205_loss*`。
- `PERFORMANCE_PLAN.md`、`performance_plan.json`、`performance_exploration/execution.json`：640同条件旋转/EMA对照；还需候选与对照的重复种子，不能仅按seed42宣称稳定收益。
- `data_audit.json`、`similarity_audit/similarity.json`：数据复核和跨train/val图像近重复筛查，未排除地理相邻来源。
- `metric_reference_result.json`：独立sklearn数值参照；原9组指标和FCOS/同步翻转/GPU共享梯度测试已实际执行。
- `old640_bootstrap.json`：旧最终模型117图2000次图像bootstrap；条件不确定性，非新独立测试，不消除选模偏差。
- `CONSISTENCY_PLAN.md`、`old640_consistency/results.json`、`NEGATIVE_RESULTS.md`：已执行的跨头重排无增益结果，保留并拒绝导入。
- `evaluation_loss111_s42/`：第一项新实验的独立CPU117图完整重算、逐类、原图mask、PR与3样例。
- `YOLO_PROTOCOL.md`、`yolo_plan.json`：共享YOLO候选正式训练预登记，独立MIL图像分类塔和分割头同一共享特征前向；v2工程检查为`yolo_joint_v2_check.log`，参数9,892,503。正式精度须等全量GPU日志；检测参考0.957933和最大置信度图像AP0.998665均不是新联合模型成绩。
- `YOLO_CONFIRMATION_AMENDMENT.md`、`yolo_confirmation_plan.json`：新架构111/312各三种子、每次60轮的完整配对复验登记，当前仅seed42两组完成；不能把计划当结果。
- `serial_queue/execution.json`、`resource_schedule.json`：GPU串行恢复/后续试验队列与真实调度记录。FCOS已恢复；受竞争与挂起影响的epoch墙钟不作公平速度比较。
- `confirmed_evaluations_v2/execution.json`：已完成run的独立117图CPU重算、差值、逐类误例与固定推理配置。v1因旧JSON把False序列化成0而退出，失败文件保留；修正核对判断，没有改模型/预测或训练。
- `POSTPROCESS_PROTOCOL.md`、`INFERENCE_SELECTION_SEED42.md`：同checkpoint五尺度和有限先验候选。当前保留640/检测alpha0；分割delta1/gamma1只是待跨seed复核的全局候选，所有无增益结果保留。
- `EVALUATION_NOTES.md`：早期YOLO报告中继承FCOS top-k文字的勘误、设备差异与探索边界。`classification_numeric_audit.json`核对三个新候选的logit/float64/float32 AP一致，不凭数值变换制造收益。
- `confirmed_last_evaluations_v2/`：固定末轮的完整独立重算，和最佳点分开。`ENGINEERING_NOTES.md`记录两个已修复的编排问题及原失败文件，GPU训练不受影响。
- `CLASSIFICATION_FUSION_PROTOCOL.md`、`CLASSIFICATION_FUSION_SELECTION.md`、`fusion_evaluations/`：同模型分类协同的有限候选、全局beta.75及全部重复的完整三指标复核。AP1不表示.5阈值无误。
- `BN_RECALIBRATION_PROTOCOL.md`、`bn_recalibration_pilot/`：训练图统计量重估使三项退步，未通过门槛，已拒绝，不继续扩网格。
- `PHOTOMETRIC_PROTOCOL.md`、`PHOTOMETRIC_GATE_AMENDMENT.md`、`photometric_gate_v2/`：唯一追加温和HSV训练候选，先等主GPU队列结束；raw或同一固定完整部署配置的三任务门槛通过才重复。v1是首次训练前被替换的空等待器，记录保留；未开始时不能写成结果。
- `FINALIZATION_NOTES.md`：当前队列、冻结输入hash限制、新统一推理/报告/预测复验及不能覆盖的历史资产。
- `METHODS.md`与`figures_v2/`：与实际代码对应的方法/指标/复现说明和结构图，不是UI截图或新精度证据。
- `yolo312_s42_pareto37_gradient_directions.json`：8个固定训练ID、640原画布、eval-mode/无优化器的梯度方向诊断；实际状态张量改变0。小样本方向随图像/层变化，不能直接推导最优损失权重或宣称负迁移被解决。
- `SEGMENTATION_BALANCE_PROTOCOL.md`、`segmentation_training_frequency.json`、`segmentation_balance_gate/`：仅训练像素频率加权CE、Dice不变、不叠HSV；真实mask及三任务共享更新测试通过，训练等待既有队列结束。按完整三指标门槛决定是否复验，不是已有性能收益。
- `optional_evaluations/`、`final_frontier_queue/`：新增门槛试验完整best/last及raw/固定读出的独立重算、最后候选合并；未实际结束前状态仍WAITING/RUNNING。失败门槛n=1的SD为null，不改选另一轮救回方案。
- `document_work/artifact.md`与`references_v2/`：教师模板保留约定、真实参考元数据与六条语义核对后的论文记录；旧references/的CSS解析错误已明确作废，不能用于报告。
- `checkpoint_storage_compression/`：仅本轮已完成训练的PT使用Windows透明无损压缩，每文件前后SHA校验；原数据、教师文件、旧模型和正在写的run不参与，不删除检查点。逻辑内容与路径保持，压缩率只反映存储，不是模型量化/性能改进。

## 分析命令（依赖完整实际结果，不先写结论）

```powershell
python scripts/summarize_research.py --execution research/20261205/loss_ablation/execution.json --output research/20261205/loss_results
python scripts/bootstrap_validation.py --baseline artifacts/evaluation_final/validation_predictions_and_truth.json --candidate research/20261205/<new_evaluation>/validation_predictions_and_truth.json --output research/20261205/<new_pair_ci>.json
```

权重汇总要求12次全部完成，否则拒绝输出最终结论。所有数据来自既有课程训练/验证；没有新增数据集，也没有下载新预训练权重。已有ImageNet初始化历史必须保留披露。
