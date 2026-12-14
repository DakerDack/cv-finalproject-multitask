# 多任务计算机视觉智能分析平台

<!-- cloud-backup-20261214 -->
> **第5组最终成果与可恢复备份（2026-12-14）。** [下载最新正式总包、最终报告和完整历史备份](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/complete-backup-20261214)。最新总包 `CV_FinalDelivery_group05_20261214.zip`，课序号02，教师孙玉玺；包含报告、38页PPT、真实视频、修复源码、冻结模型、65图预测和真实复测记录。
>
> 当前最终模型是共享YOLO11s特征网络与三任务头，117张固定开发验证指标为1.000000 / 0.968044 / 0.789336；本轮没有训练、调参或改变预测。下文ResNet18/FCOS及早期取消项属于日期明确的历史记录，运行以最新总包源码README为准。
>
> 完整备份保留45,279个原始文件路径；71份有效载荷的GitHub服务器完整SHA256和大小均与本地一致。按用户要求停止回下载，临时副本已清掉，不宣称完成全量恢复检查。历史大文件已移出本机，原路径可用 [恢复脚本](https://github.com/DakerDack/cv-finalproject-multitask/blob/main/backup/20261214/restore_backup.py) 和 Release 的 `backup_manifest.json` 还原，详见 [恢复说明](https://github.com/DakerDack/cv-finalproject-multitask/blob/main/backup/20261214/RECOVERY.md)。`git clone` 获取源码；模型、数据和历史备份在Release。
>
> **组员直接接手**：下载该Release的 `CV_FinalDelivery_group05_20261214.zip` 和 `course_data_and_checkers.zip`，前者有源码及两份所需权重，后者为原始课程数据/检查脚本。按源码README准备环境，以 `--bundle` 指定数据ZIP；无需先下载历次中间模型。仓库源码运行最终平台时显式指定 `--checkpoint artifacts/final_model_20261205_v2/best_joint.pt`，源码ZIP按包内README使用相邻weights默认路径。
>
> 本次共清理约34.57 GiB文件；原始课程数据、教师资料、最终模型及最新总包仍保留本机。以下日期记录是历史状态，当前以本段、最终总包和本次审计为准。


> **2026-12-14 P1复现修订版（最新）。** 已补课序号02与孙玉玺老师，修复默认权重/测试夹具/运行时目录，新增25次原始实验日志索引。全新隔离环境真实安装、8/8回归、117图三指标完全一致、平台实际交互、65图重导出及三官方检查全部通过；三JSON字节与原预测相同。请使用[最新正式提交包](delivery/final_20261214_v2/第5组期末大作业_多任务计算机视觉智能分析平台.zip)或[新版目录](delivery/final_20261214_v2/第5组期末大作业_多任务计算机视觉智能分析平台/)。源码README给出路径与元数据解释，复现证据在包内results/reproducibility；旧版本均保留。

> **2026-12-14：第5组正式提交版。** 已依据用户提供报告填入成员与30%/30%/40%分工，完成26页报告、真实平台内容、38页PPT同步及正式三JSON命名。请使用[最终提交包](delivery/final_20261214/第5组期末大作业_多任务计算机视觉智能分析平台.zip)或[提交目录](delivery/final_20261214/第5组期末大作业_多任务计算机视觉智能分析平台/)，源码内README为该包运行说明。历史稿保留在下列日期目录，内部检查不混入新提交包；本轮未上传含联系方式的新材料。

> **2026-12-10：新版38页会议论文式PPT已完成。** 使用用户提供的深圳大学原生模板，包含14组科学图、共享架构与推理机制、完整对照和真实案例；另附38页讲稿、PDF及原真实MP4。见 [本次交付说明](delivery/conference_20261210/README.md) 与 [交付目录](delivery/conference_20261210/交付文件/)。新总包追加本次材料，旧版均保留；训练、最终模型和65图预测未改。

> **2026-12-09：已补齐新20页PPT与真实平台演示。** 文件见delivery/supplement_20261209/交付文件/，有讲稿、PDF和30.8秒实际MP4；最新审计见delivery/FINAL_AUDIT.md首表。下面12月5日“取消PPT/演示”为当时状态，已被本轮补充取代。训练和最终模型保持停止/冻结。

> **2026-12-05新版请先读 [研究交付说明](README_RESEARCH_20261205.md)。** 新最终共享YOLO已冻结，117图实测1.000000 / 0.968044 / 0.789336，65图三checker通过；训练已按用户要求结束，PPT和平台演示取消。下文保留为2026-11-26旧FCOS版本说明，不能当作新模型成绩或新交付状态。源码ZIP运行路径以PACKAGE_PATHS.md为准。

同一个可训练ResNet18骨干，一次前向输出10类多标签分类、目标检测和11类语义分割。共享FPN和任务头通过联合损失更新，不拼接历史模型。真实完成状态见progress.md与delivery/FINAL_AUDIT.md，正式成绩以独立验证产物为准。

## 环境与数据

已实测Windows、Python3.13、torch2.11.0+cu128、torchvision0.26.0+cu128、RTX4060 Laptop 8GB。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

下文python表示选定解释器；本机实际使用D:/CV_Experiment3/.venv/Scripts/python.exe。项目内安装依赖时先设置PYTHONPATH为项目的.vendor。源码不附环境/缓存。原数据由课程发布渠道获取，不随源码分发。

```powershell
python scripts/prepare_data.py --bundle "数据和测试脚本.zip" --previous-split artifacts/split_manifest.json
python scripts/audit_data.py --output artifacts/data_audit_reproduction.json
```

附带本次正式实验固定seed42的468/117划分，沿用实验五；不要重新划分。585训练图三任务image_id与类别1..10对齐，65测试图没有隐藏标签，不参与训练、调参或选择。训练分割填充255忽略，背景0；训练单标签重叠像素后绘制优先，验证逐类独立合并区域。

## 共享验证与训练

```powershell
python tests/test_metrics.py
python tests/test_fcos.py
python tests/test_augmentation.py
python tests/test_inference.py
python tests/smoke.py --imgsz 128 --device cuda --detector fcos
python scripts/train.py --run-name joint_center_reproduction --epochs 60 --imgsz 384 --batch-size 4 --device auto --detector center
python scripts/train.py --run-name joint_fcos_reproduction --epochs 60 --imgsz 384 --batch-size 4 --device auto --detector fcos
```

每次用新run_name，禁止覆盖历史。outputs/下保存config、源码快照、逐轮loss/三指标、best_joint及可恢复last_joint。内部三指标均值只用于保存候选，不是教师评分公式；最终需检查逐类短板与多任务权衡。分类/检测/分割权重必须均为正。--augment开启同步水平垂直翻转，仅作用训练；--init-from继承全部联合权重新建优化器，--resume从last_joint恢复到新目录。早期run没有RNG状态，恢复不能逐步一致；固定种子不保证跨硬件逐bit复现。

ImageNet初始化来自torchvision ResNet18 ImageNet1K_V1，首次下载https://download.pytorch.org/models/resnet18-f37072fd.pth；--no-pretrained明确随机初始化。本模型未加载旧YOLO/U-Net最终权重。中心基线是自写单中心头；FCOS改版复用torchvision FCOSHead，加入P2–P5适配、四尺度目标匹配与统一输出。FCOS日志det_heatmap实际为focal分类+centerness，det_bbox为GIoU，不能解释成基线BCE/SmoothL1。

## 独立验证

```powershell
python scripts/evaluate.py --checkpoint outputs/<run>/best_joint.pt --output artifacts/evaluation_reproduction --device auto
python scripts/summarize_runs.py
```

对同一117验证图输出三指标/逐类/PR/分类计数/全局分割像素、训练曲线、原图mask及成功/失败/复杂三样例。分类为并列分数组step-integrated Macro-AP；检测IoU>=0.5，同图同类未匹配真值贪心匹配、101点AP，score下限0.001、NMS0.6、每层top500、最多300框，补充P/R/F1阈值0.25。教师未提供隐藏评价算法，需注明内部AP插值口径。分割恢复原图后全验证集累计每类交并集，平均并集非零前景类，不含背景。导出轮廓会填孔、舍弃孤立点/线；脚本量化实际预测回填误差。

## 冻结、65图与官方检查

最终只依据固定验证集冻结artifacts/final_model.json，记录checkpoint、SHA256和det_threshold，随后才能导出测试结果。

```powershell
python scripts/export_predictions.py --freeze artifacts/final_model.json --output artifacts/test_export_reproduction --student-id <真实学号> --student-name <真实姓名>
```

脚本验证权重SHA，每图一次共享骨干，总计65次，导出原图xywh/多边形，分数在JSON原文保留3位数值小数。自动执行三个原样官方checker并保存coverage/checksum/log。未提供身份时仅生成中性内部产物及明确临时alias用于schema检查；正式命名仍BLOCKED，不得提交占位学号。checker PASS仅说明格式，不是隐藏测试成绩。

源码ZIP不含模型权重。最终联合权重在总交付目录独立weights目录提供，来源/config/hash见冻结文件；也可按对应config和划分重训练。ImageNet初始化不能替代最终联合权重。

## 交互平台与交付

```powershell
python app.py --checkpoint artifacts/final_model/best_joint.pt --host 127.0.0.1 --port 7860 --display-threshold 0.6
```

访问http://127.0.0.1:7860，上传PNG/JPEG，选择auto/cpu/cuda，点击统一推理，查看10类分数、原图检测框/置信度、原图分割叠加/图例，下载ZIP。显示阈值0.25与冻结测试导出阈值用途不同。缺图/权重/设备、输入损坏或OOM会提示错误，队列限制重复推理。

scripts/capture_demo.py录制真实浏览器上传/推理/结果操作；禁止合成UI冒充运行证据。报告脚本build_report.py与build_slides.py参数见--help，保持原Word模板封面/评语区；学生信息未确认时留待填，不能取历史作业身份。最终审计明确未完成项。

src为模型/损失/数据/指标/推理；scripts为准备/训练/评价/导出/文档/录制；tests为回归；artifacts为审计/冻结/图表；outputs为版本化训练；delivery为交付与审计。源码包含README、requirements、固定划分、原样官方checker，不含数据/权重/环境/缓存。解压后按本说明复核环境、代码导入、独立权重真实推理与平台。

方法/实现引用：He等ResNet(2016)、Lin等FPN(2017)、Tian等FCOS(2019)、PyTorch/torchvision；报告区分复用与自写部分。历史单任务分数仅参考，不能当联合模型成绩或保证门槛。阶段一原README保存在artifacts/stage1_README.md。

最终冻结快照（2026-11-26）：分类Macro-mAP 0.983161、检测AP50 0.922979、前景mIoU 0.747346，均为固定117图验证。classification_temperature=2仅为三位小数置信度精度缩放；NLL变差，不代表概率校准改善。冻结后未按65图反调。参数与原source张量相等实证见artifacts/final_model/weights_identity.json。组号/学生资料待补，最终提交命名以FINAL_AUDIT为准。

## 从训练到冻结的完整复现链

复现当前精确产物请加载总包独立weights/best_joint.pt。重新训练可能受CUDA与抽样数值影响，不保证逐bit相同；必须按同一117图验证选择各阶段best，不复制历史分数。下列每阶段均为真正三任务联合训练，fine阶段重新创建AdamW，初始化来自上一阶段完整联合权重。

```powershell
python scripts/train.py --run-name repro_fcos384 --detector fcos --epochs 60 --imgsz 384 --batch-size 4
python scripts/train.py --run-name repro_fcos512 --detector fcos --epochs 24 --imgsz 512 --batch-size 4 --lr 0.0001 --cls-weight 3 --seg-weight 2 --augment --init-from outputs/repro_fcos384/best_joint.pt
python scripts/train.py --run-name repro_fcos640 --detector fcos --epochs 12 --imgsz 640 --batch-size 4 --lr 0.00005 --cls-weight 3 --seg-weight 2 --augment --save-candidates --init-from outputs/repro_fcos512/best_joint.pt
python scripts/evaluate.py --checkpoint outputs/repro_fcos640/best_joint.pt --output artifacts/reproduce_raw --device auto --batch-size 4
python scripts/calibrate_classification.py --evaluation artifacts/reproduce_raw
python scripts/select_thresholds.py --evaluation artifacts/reproduce_raw
python scripts/freeze_model.py --checkpoint outputs/repro_fcos640/best_joint.pt --evaluation artifacts/reproduce_raw --output-dir artifacts/reproduce_final_model --manifest artifacts/reproduce_final_model.json
python scripts/evaluate.py --checkpoint artifacts/reproduce_final_model/best_joint.pt --output artifacts/reproduce_final_evaluation --device auto --batch-size 4
python scripts/analyze_errors.py --evaluation artifacts/reproduce_final_evaluation
```

先确认derived checkpoint独立验证通过，再执行export_predictions.py --freeze artifacts/reproduce_final_model.json。输出目录/manifest须全新。freeze_model核验原始评估、温度与阈值证据三者SHA一致、117图且未使用test；只改变后处理元数据，不改变任何state tensor。需要比较中心基线时另跑detector=center的60轮run。当前最后选择的640与512有小幅任务取舍，详细依据见总包evidence/MODEL_SELECTION.md，不将内部均值称为教师评分公式。
