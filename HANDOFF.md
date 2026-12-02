# 优化接手清单

## 结构与实际实现

- `src/model.py`：可训练ResNet18产生C2/C3/C4/C5，分类C5全局平均池化+Dropout0.2+10类Linear；96通道FPN；FCOS使用P2–P5（stride4/8/16/32）；分割使用P3上采样与C2拼接、11类像素输出。输入一次骨干完成三任务。
- `src/fcos.py`：复用torchvision FCOSHead的GN预测塔与focal/GIoU/centerness损失；自行适配四尺度、多点center sampling、按最小面积匹配。损失显式FP32以避AMP IoU溢出。
- `src/losses.py`：10类BCE、检测三项、背景权重0.25的CE+前景Dice。FCOS日志det_heatmap实际是focal+centerness，不是原中心头的BCE热图。
- `src/data.py`：ID对齐、letterbox、同步图/框/掩膜翻转。训练单标签mask后绘制覆盖；评价GT逐类独立合并。跨类重叠训练100像素、验证0。
- `src/metrics.py`：分类并列分数组step-AP；检测IoU>=.5排序一对一匹配/101点AP；分割原图逐类全验证累计交并集，不含背景。
- `scripts/evaluate.py`：完整117图独立验证/逐类/PR/样例/polygon回填；`analyze_errors.py`分析低分/定位/尺寸召回；`train.py`每轮全验证保存完整共同权重。
- `src/inference.py`统一给平台与导出服务；`app.py`Gradio；`export_predictions.py`仅冻结后导出65图并运行原样官方checker。
- 详细设计说明在`design_review_20261202/`，是此前只读审查资料，不把设计选择伪称已做单因素消融。

## 已经做了什么，尚不能声称什么

1. 已做两组60轮同384预算的center与FCOS对照；检测改善是P2、分配、预测塔、损失组合收益，不能独归因P2。
2. 512同时改变输入、增强、损失比及初始化；640又是逐阶段微调。没有从零做相同总预算的纯尺寸消融。
3. 三任务损失分别可回传到相同骨干，并通过GPU optimizer实际更新；不是三个旧单任务模型组合。
4. 只有单seed、单固定划分，无多seed置信区间；数据集规模小，反复看val可能过拟合。不要为追数字反复修改split或评估定义。
5. 检测AP下限.001、分类别NMS .6、每层top500、每图最多300；补充错误分析阈值.25，最终UI显示.60，导出.05。不同阈值下TP/FP不可混比。
6. 分类T2用于三位小数排序保留，连续AP不变；NLL从0.047184变差至0.065956，绝不是概率更准。新实验别盲目继承T2，选参仅用val。
7. 原mask mIoU=.747346，导出多边形对GT mIoU=.746940；与原mask的回填IoU=.999014。三个值含义不同，外轮廓填孔/零面积小组件省略有实际误差。
8. 原单任务成绩只是用户给出的参考，不能当本多任务成绩或必须达到的保证；hidden test score始终未知。

## 当前短板与可解释下一步

从`artifacts/evaluation_final/error_analysis.*`看：ship检测AP50=.7918、vehicle=.8677；ship分割IoU=.5669、vehicle=.6403、airplane=.6524。image526是跨任务共同失败，image325是多实例，image132有低分车辆漏检。0.25阈值总体TP632/FP698/FN32，小框34/38召回；.60显示阈值TP584/FP19/FN80。AP排名好不表示低阈值画面无误报。

优先从同一baseline复现后做一个因素的新run：船舶/车辆困难样本与类别分布、检测分类置信度和框质量关系、边界误差。可比较损失平衡或训练增强；新结构改动先做分配/解码/梯度测试。上述是候选方向，尚未证实哪一个会提升，不要写进报告当实验结果。禁止只优化检测而使分类/分割明显退化。

## 继续实验的硬边界

- 本次用户明确授权组员继续优化：新run只用468训练，117验证做决策；65 test已被旧模型预测，不能用其图像外观、输出或人工补标选择新架构/超参。
- 原冻结文件/hash、best/last、旧日志、教师原件、原始zip只读保留。所有新文件使用新目录；更新模型意味着旧预测与视频不再是该模型证据。
- best为joint三指标内部均值候选，内部均值不是教师评分公式；最终同时看三指标、逐类与Pareto取舍。
- extra训练优先`--init-from best`新优化器。`--resume last`的checkpoint epoch是最后训练轮，不是best，恢复scheduler的T_max也不会自动随CLI延长而重新设计。384早期last没有RNG状态；后两阶段有，仍不保证不同GPU逐bit复现。
- 项目持有者本次已明确授权将完整课程资料作为公开Release附件分享；这不授权编造未知成员资料，旧报告身份仍待填。

## 新版本交回与重新交付

新run完成→evaluate完整117图→analyze_errors→calibrate_classification和select_thresholds→freeze_model（全部同raw checkpoint SHA、117图、test_data_used=false）→对derived checkpoint重新evaluate→确认模型选择→最后export test与官方checker→更新平台截图/实际视频、报告和PPT。命令链见根README。

交回至少提供：run_name/种子/固定split SHA、源代码diff、config/history/source快照、唯一联合best checkpoint与hash、三指标与各类、三真实误例、耗时显存、相比旧版收益与退化、失败实验、实际分工。不要只发权重或截图。

## 交接包与历史记录

Release完整附件中的`HANDOFF_ORIGINS.json`列复制来源，`CHECKSUMS.json`给本包文件SHA。`HANDOFF_VALIDATION.json`记录这次在复制目录的实测，不把已有环境复用称为全新依赖安装。原正式总ZIP在archive中保持原hash。根progress为追加历史日志，早期“未完成”段落不是当前状态；本交接文件和最终audit为入口。
