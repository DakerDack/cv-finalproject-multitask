# 复核脚本的已知问题与修复记录

这些是编排/元数据处理问题，不是训练负结果。原失败文件保留，不把它们改写成成功；没有因此覆盖旧模型或数据。

1. `confirmed_evaluations/`在首个已完成117图旧评估上退出：原safe()把False保存为数字0，新检查用了`is False`。修正兼容False/0，另起`confirmed_evaluations_v2/`。训练未中断，原预测/指标不变。旧评估与best文件若序列化hash不同，必须逐项确认model tensor相等才能复用。
2. `confirmed_last_evaluations/`完成第一项117图推理后，预算核对读取row['epochs']报KeyError。A把统一24轮写在计划全局、结果行没有epochs；修正读取已由原训练控制器验完整预算的last_metrics.epoch。另起`confirmed_last_evaluations_v2/`，第一项完整raw评估按原SHA复用，继续后续核对，没有重新训练或覆盖失败记录。
3. `yolojoint_loss312_s44`首轮AMP跳过3个非有限梯度步骤，原CSV的平均梯度范数因此为NaN；损失与验证指标有限，首轮checkpoint所有state tensor实际检查为有限（`yolo312_s44_epoch1_finiteness.json`）。后续已观察到的梯度范数恢复有限、跳步为0。保留原CSV和GradScaler状态，不把被跳过的batch说成成功更新，也不为了修饰日志覆盖/重跑原试验；最终冻结另需检查全部state tensor有限。
4. 最终部署分派检查的首次断言退出发生在旧FCOS和历史全验证输出的逐像素比较；新YOLO两张真实图的分类、框、mask与完整CPU评估均完全对上。诊断保留deployment_adapter_initial_diagnostic.json：旧FCOS分数差约2e-5/2e-4、一个mask有差。旧模型回归应在相同单图CPU条件下与改动前代码比较，而非把不同完整批次/设备结果要求逐bit一致。改用实际训练source.zip内、SHA匹配原input manifest的未改inference模块作旧分派参考；不改权重、阈值或放宽新模型精度检查。

训练原始日志、完整预算、best/last及实际GPU指标是独立证据。不得因为元数据脚本退出就把实验写成“模型训练失败”，也不能省略脚本失败。所有成功标记仍需实际完整输出和断言。
