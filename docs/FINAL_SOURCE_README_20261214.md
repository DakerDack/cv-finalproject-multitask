# 第5组 多任务计算机视觉智能分析平台

同一可训练YOLO11s共享骨干，经分类、检测和语义分割三项联合损失优化。上传一张图像只执行一次共享前向，三个任务使用同一个最终checkpoint。

课程：计算机视觉，课序号02，主讲教师孙玉玺。

成员：李赫卓（2024150186，30%）、吴炫越（2024150158，30%）、李坦达（2024156010，组长，40%）。

## 环境安装

已使用Windows、Python 3.13.3、PyTorch 2.11.0+cu128、torchvision 0.26.0、Ultralytics 8.4.192及RTX 4060 Laptop 8GB。CPU可运行推理和评价，正式训练入口使用CUDA。

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -r requirements.txt
```

以下python代表已安装上述依赖的解释器。解压源码.zip为source目录，与weights及predictions并列。所有命令在source目录运行。虚拟环境是隔离环境，不使用 --system-site-packages。

训练配置中的command以及runtime.command（若存在）、运行时Python版本等字段是原始实验元数据，可能记录D盘原机器路径；程序不以这些字段定位解释器。执行入口是本README中的python和相对路径，原机器D:\CV_Experiment3不是依赖或必要目录。

## 数据与初始化

使用教师发布的“数据和测试脚本.zip”，含嵌套train.zip和test.zip；原始数据不附在源码包。585张有标注图像固定为468训练、117验证，划分与seed42记录见artifacts/split_manifest.json。三个任务按同一image_id对齐。65张测试图像不参与训练、选模或调参。

```powershell
python scripts/prepare_data.py --bundle "数据和测试脚本.zip" --previous-split artifacts/split_manifest.json
```

初始化为总包weights/yolo11s_course_80ep.pt：既有课程检测器在相同468个训练ID上训练，继承历史COCO预训练。本项目未引入新外部图像。来源、固定划分和80轮记录分别见artifacts/initialization/20261205_yolo_course/PROVENANCE.json、source_split.json与source_results.csv。源码不包含数据、模型权重、虚拟环境或缓存；两份权重在总包weights目录独立提供。

## 共享模型训练

```powershell
python scripts/train_yolo_joint.py --config configs/joint_312_seed44.json
```

配置为640输入、batch4、60轮、seed44、3:1:2任务权重、AdamW和同步翻转/90度旋转。四组学习率为共享1e-5、检测1e-4、分类1e-4、分割1e-3。入口在新outputs/group5_reproduction_seed44保存配置、history.csv、best_joint.pt和last_joint.pt；同名目录存在时拒绝覆盖。其他重复应使用不同run_name和seed。

重新训练会生成原始联合权重，其随机轨迹不保证与本文逐位相同。报告最终权重取自完整60轮训练中的第28轮，部署读出使用classification_detection_logit_mix_beta=0.75、detection_image_prior_alpha=0、segmentation_image_prior_gamma=1、segmentation_background_bias=1、classification_temperature=1。精确复现报告最终单点时直接使用总包best_joint.pt，其中已包含这些固定元数据和同一套训练参数。

## 验证与测试预测

```powershell
python scripts/evaluate_yolo_joint.py --checkpoint ../weights/best_joint.pt --output results/validation --device auto
python scripts/export_predictions.py --freeze artifacts/final_model.json --output results/test_predictions --student-id 2024156010 --student-name 李坦达
```

评价恢复原图尺寸，完整117图上的分类Macro-mAP为1.000000，检测mAP@0.5为0.968044，前景mIoU为0.789336。分类AP按连续分数排序；阈值0.5仍有1FP和4FN。检测IoU0.5、101点AP，候选下限0.001、类内NMS0.6、每图最多300框，辅助P/R/F1阈值0.25。分割累计全验证集每类交并集，平均十个前景类别，不含背景。JSON三位小数和多边形回填后的差异见报告。

随包三份正式预测已由同一最终权重产生，分类65条、检测663框、分割87条类别区域；不必为提交再次生成。三个官方脚本原样附在artifacts/teacher_sources中，可以直接检查总包预测：

```powershell
python artifacts/teacher_sources/check_classification_submission.py ../predictions/2024156010_李坦达_classification_predictions.json
python artifacts/teacher_sources/check_detection_submission.py ../predictions/2024156010_李坦达_detection_predictions.json
python artifacts/teacher_sources/check_segmentation_submission.py ../predictions/2024156010_李坦达_segmentation_predictions.json
```

格式检查通过不等同于隐藏测试精度，后者由助教使用隐藏标签评价。

## 全部回归检查

先完成上面的数据准备，将两份weights保持在源码相邻目录，再逐一执行：

```powershell
python tests/test_metrics.py
python tests/test_metric_reference.py
python tests/test_fcos.py
python tests/test_inference.py
python tests/test_augmentation.py
python tests/test_yolo_joint.py
python tests/test_yolo_postprocess.py
python tests/test_delivery_paths.py
```

YOLO共享梯度检查读取../weights/yolo11s_course_80ep.pt，可用 --init-detector 覆盖；它在内存中新建模型执行一个工程优化步骤，不改课程初始化或最终权重，不作为正式训练实验。后处理检查读取../weights/best_joint.pt，可用 --checkpoint 覆盖，从同一训练参数构造内存中的零配置读出对照，不依赖历史研究检查点，检查后核对文件SHA不变。上述检查遇到缺数据或缺权重会明确报错，不静默跳过。

## 平台

```powershell
python app.py --host 127.0.0.1 --port 7860 --display-threshold 0.25
```

平台默认从源码目录的相邻weights/best_joint.pt加载模型，按app.py位置解析，不依赖启动工作目录；也可用 --checkpoint 显式指定路径。启动时缺权重会给出实际路径和修正方法。YOLO_CONFIG_DIR未设置时自动创建系统临时目录下cv_finalproject/ultralytics；可用环境变量改到有写权限的独立目录，不依赖research历史目录。

浏览器访问http://127.0.0.1:7860，上传PNG/JPEG，选择设备，点击统一推理，查看分类分数、检测框、分割图例和下载结果。多标签分数不要求和为1。结果恢复原图坐标；显示阈值仅影响显示框。总包演示视频记录同一最终权重的实际平台操作。

## 主要目录与参考实现

- src：共享模型、三任务损失、数据接口、指标、统一推理。
- scripts：数据准备、联合训练、评价及三份预测导出。
- configs：训练配置；artifacts：固定划分、初始化来源、最终权重校验和官方检查器。
- tests：指标、共享模型、同步变换及推理回归检查。

模型设计与实验分析见第5组项目设计报告；Ultralytics YOLO11作为骨干和检测实现来源，MIL分类塔、语义解码器、联合训练及评价接口为项目集成实现。源实现https://github.com/ultralytics/ultralytics，以依赖中固定的8.4.192版本为准。

## 原始实验依据

总包results/experiments/run_index.json与run_index.csv逐一对应25个主研究运行及816个实际训练轮次。各运行目录保存原始config.json、history.csv、best_metrics.json、可用的逐轮metrics_by_epoch.jsonl、共享参数更新记录和训练源码快照；索引包含种子、完整轮数、best/last选择口径、权重SHA及原始运行路径。各文件SHA见索引，便于从汇总表回查原始逐轮记录。大模型中间权重不重复打包，最终模型单独提供。

这些原始记录是历史实验依据，其中的机器路径和软件版本是来源信息。固定验证集参与开发选型；分类AP为1不等同于阈值分类全对，bootstrap是给定权重和开发集的条件区间，不校正选择偏差。补充组员实验的来源是报告内注明的组内汇总，不混入这25个具有原始日志的主研究运行。
