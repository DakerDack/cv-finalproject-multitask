# 2026-12-05 共享多任务最终模型与研究交付

交付入口：`delivery/research_20261205/START_HERE.md`；[公开最终发布](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/final-20261205)。当前总包478文件、源码155成员，实际新目录接口/三官方checker/报告24页渲染QA和全包CRC/SHA已通过；正式身份与真实分工仍待定。公开版本源码在仓库`versions/20261205/source/`，原根目录FCOS为历史代码。

同一个可训练YOLO11s特征网络、独立MIL分类头、检测头与语义分割头，真实联合训练；没有拼接实验三、四、五三个独立模型。

## 最终权重与实测结果

冻结权重：`artifacts/final_model_20261205_v2/best_joint.pt`。

SHA256：`ed3fa02de9ceda5fcea0fb46994263e33e530754b32b10d6dbe8afbac5887aa4`。

来自`research_20261205_yolojoint_loss312_s44`完整60轮中的第28轮，一个checkpoint、一次共享特征前向。固定468训练/117验证，原生CPU完整117图：

|指标|实际值|
|---|---|
|分类Macro-mAP|1.000000000|
|检测mAP@0.5|0.968044422|
|分割前景mIoU|0.789335873|

分类0.5阈值仍有1个FP、4个FN；Macro-mAP=1不是标签全部正确。检测0.25阈值628TP/32FP/36FN，小目标原图面积<32²召回31/38。原生mask和提交多边形IoU、三位小数置信度读回差异均实际重算，见`final_evaluation/submission_roundtrip/`。

65图三份预测位于`delivery/research_20261205/predictions/`，原样三个checker全部PASS。只代表格式；隐藏真值/成绩未知，没有按测试图调模型或参数。

## 本轮范围已经关闭

用户明确性能足够，最后正在训练的FCOS none_seed44完整24轮、exit0后，停止全部训练。实际完成25个run，未开始的rot90_seed44、HSV和分割加权及其条件重复取消，不补齐计划、不追加优化。

- 权重因素对照：111/112/311/312，各3种子、24轮，12/12完成；3:1:2不是普遍最优。
- 主共享YOLO：111/312，各3种子、60轮，6/6完成；raw与固定推理读出分开，best与固定last分开。
- 旋转/EMA探索4组已完成；非EMA旋转重复实际none n=3、rot90 n=2，配对仅seed42/43。
- 全部25个完成run的best及末轮均独立完整CPU复核。13个有限候选均完成同配置验证，任务取舍保留；不把三个任务分别取峰值拼接。
- HSV与分割加权均未开始GPU训练，n=0/性能未知，不能写成负结果。已运行的其他负结果保留。
- PPT、平台演示/新截图/录屏/视频由用户取消；旧素材只作历史。可运行平台源码和真实图像后端一致性检查保留。

## 环境、数据与运行

实测模型环境：Python3.13.3、torch2.11.0+cu128、torchvision0.26.0、Ultralytics8.4.192、NumPy2.5.2、RTX4060 Laptop 8GB。每次run保留实际pip freeze；旧`.vendor`的Gradio环境NumPy2.5.5与模型评价环境分开说明。

```powershell
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

仅使用同一教师数据。固定划分`artifacts/split_manifest.json`，不要重新划分。未新增外部数据集或下载新模型权重；初始化继承既有课程检测器的历史COCO预训练，明确披露，分割头随机。源检测run完成80轮，但剥离best的epoch=-1；与源CSV79匹配只是记录的推断。

项目根目录中运行：

```powershell
python scripts/evaluate_yolo_joint.py --checkpoint artifacts/final_model_20261205_v2/best_joint.pt --output artifacts/reproduce_new_validation --device cpu --batch-size 1
python app.py --checkpoint artifacts/final_model_20261205_v2/best_joint.pt
```

源码ZIP解压后，按`PACKAGE_PATHS.md`用相邻`../weights/best_joint.pt`。完整包还独立提供课程初始化`weights/yolo11s_course_80ep.pt`；需要以后明确复现训练时，将它复制到`artifacts/initialization/20261205_yolo_course/`，与随源码的source_split/PROVENANCE配套。训练入口为`train_yolo_joint.py --config`（单个job）或`run_performance_plan.py --plan`（计划）。所有输出用新名称；本轮不再执行训练。历史阶段初始化与全部checkpoint从完整研究档案取得，不能用不同初始化冒充精确复验。

## 证据入口

- `research/20261205/MODEL_SELECTION.md`：单模型选型、原始/协同收益、任务冲突、数据和初始化边界。
- `artifacts/final_model_20261205_v2.json`及同目录`weights_identity.json`：冻结SHA与所有state tensor逐项相等/有限证据。
- `research/20261205/final_evaluation/`：117图、逐类、PR、训练曲线、原图mask、真实三例、错误分解与JSON读回。
- `loss_results/`、`yolo_results/`、`performance_results/`：实际重复次数、完整预算、固定末轮、mean±sample SD及配对结果。
- `final_vs_old_bootstrap.json`：2000次图像配对条件区间，另报1969次完整类别支持敏感性；不包含训练方差、不消除选模或地理相关性，不是新盲测。
- `user_scope_stop_execution.json`：当前run正常结束、未来训练取消和实际25run复核关闭证据。
- `delivery/FINAL_AUDIT.md`与`progress.md`：当前事实与历史记录；未完成项不隐去。

最终Word/PDF位于`delivery/research_20261205/documents_v3/`，24页，实际渲染及逐页核对见report_qa.json；较早documents版本只作构建历史。成员资料用户答复待定，封面保留原空栏，正式组号/学号姓名前缀及实际分工待确认，不能把内部中性命名当正式提交。新交付不混入旧PPT/旧视频。
