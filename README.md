# 最新补充交付：2026-12-09

<!-- conference-20261210 -->
## 最新汇报：2026-12-10

[38页模板会议论文式PPT、PDF、科研图源及新版总包](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/conference-20261210)。
保留用户深圳大学模板；14组科学图、共享模型/读出机制图、三种子对照、完整EMA探索、误例、实际平台截图及38页讲稿。新总包追加本次材料，旧版成果保留。没有训练或改变最终模型。

正文最终117图验证仍为 **1.000000 / 0.968044 / 0.789336**；隐藏测试精度未知，真实身份和分工待补。完整图源含SVG/PDF/600dpi TIFF和原生模板工作区。见 [版本说明](versions/20261210/README.md)。

**PPT和平台演示已补齐：20页可编辑PPT、逐页讲稿、PDF及30.8秒真实MP4。模型与预测保持冻结。**

[查看本次材料与核验说明](versions/20261209/README.md) · [下载补充包或合并总包](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/supplement-20261209)

下面12月5日“取消PPT/演示”是历史状态，已由本次补充取代。原始数据、历史报告、代码与旧Release均保留；身份和真实分工仍待补，隐藏测试成绩未知。

---

# 最新最终交付：2026-12-05

**当前模型为共享YOLO11s三任务联合网络，117图验证为1.000000 / 0.968044422 / 0.789335873。**

[查看最终代码、报告、预测和复现说明](versions/20261205/README.md) · [下载最终交付附件](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/final-20261205)

本轮全部训练已停止；PPT和平台演示/截图/视频由用户取消，身份与真实分工待定。没有隐藏测试得分。新代码在`versions/20261205/source/`，`git pull`即可取得；最终权重与完整证据从上述Release下载。不要用仓库旧根目录FCOS入口误读新YOLO权重。

---

下面是2026-12-02历史交接说明。原附件、原代码和旧成果继续保留，不代表新模型结果。

# CV Final Project — Shared Multitask Vision

本仓库用于计算机视觉课程项目的组员协作和后续优化。一个可训练ResNet18骨干、共享FPN、10类多标签分类、FCOS P2–P5检测和11类语义分割；一次共享骨干前向、联合loss更新，不拼接三个独立模型。

**公开仓库，任何人可clone。源码、单独模型和完整工程资料均可在线获取；完整材料以Release的大附件分发。** 目前组号、成员资料与正式提交文件命名仍待补；不宣称已可直接提交或已知隐藏成绩。

## 完整资料下载（组员接手从这里开始）

**[下载完整优化交接包（1.45 GiB，1507文件）](https://github.com/DakerDack/cv-finalproject-multitask/releases/download/handoff-20261202/CV_FinalProject_complete_handoff_20261202.zip)** · [Release附件列表](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/handoff-20261202)

包含：完整源码、教师期末要求/11页指导书/报告模板、原始数据压缩包、固定划分、ImageNet初始化、四阶段best与last续训权重、640全部12轮候选、完整日志/配置/源码快照、验证结果/误例、Word/PDF、PPT、真实演示视频和旧提交总包。

SHA256：`351271a090a3c4065037b126ab8e2d88a2e6567ae61f3f2434d6a9116c08b698`。浏览器直接下载即可；也可在clone后运行自动下载校验：

```bash
python scripts/download_checkpoint.py --variant complete
```

文件保存为`downloads/CV_FinalProject_complete_handoff_20261202.zip`。**git clone只拉源码；要拿齐全部材料，还须下载并解压这个Release附件。** 解压后先读`START_HERE.md`与`OPTIMIZATION_HANDOFF.md`，安装依赖后继续优化。包不含庞大的虚拟环境，已包含依赖清单。教师要求“源码ZIP不含数据和权重”约束针对正式提交源码包；此附件是完整组员交接包，其中旧正式提交包另在archive中原样保留。

包内早期的“尚未创建GitHub/资料只在本地”描述保留当时记录；当前分享入口以本README为准。所有旧成绩仍是验证集成绩，身份资料仍待补，不把完整公开分享等同于正式可提交。

## 获取与运行

```bash
git clone https://github.com/DakerDack/cv-finalproject-multitask.git
cd cv-finalproject-multitask
python -m venv .venv
```

激活环境：Windows PowerShell用`.\.venv\Scripts\Activate.ps1`；Linux/macOS用`source .venv/bin/activate`。

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python scripts/download_checkpoint.py
python app.py --checkpoint weights/best_joint.pt --display-threshold 0.6
```

访问 http://127.0.0.1:7860，上传PNG/JPEG，在页面选择auto/cpu/cuda并点击统一推理。下载模型脚本只使用Python标准库，验证SHA256；完整环境安装还需要联网。原机实际环境是Windows/Python3.13/torch2.11.0+cu128/torchvision0.26.0+cu128/RTX4060 Laptop8GB。不同平台的CPU或CUDA构建应选择适配版本，不保证不同硬件逐bit一致。

模型下载：[Release handoff-20261202](https://github.com/DakerDack/cv-finalproject-multitask/releases/tag/handoff-20261202)。`best_joint.pt`是640最终候选（含T2后处理）；`best_joint_512.pt`是512阶段训练best，用于任务取舍对照。

## 真实独立验证

固定468训练/117验证、seed42。下列值不是65张隐藏测试图的得分。

| 共同模型 | 实跑/所选epoch | 分类Macro-mAP | 检测AP50 | 前景mIoU |
|---|---|---:|---:|---:|
| Center384 | 60/52 | .982848 | .768861 | .679059 |
| FCOS384 | 60/48 | .967098 | .875432 | .685330 |
| FCOS512 balanced+flip | 24/20 | .984481 | .910827 | .750151 |
| FCOS640 refinement | 12/7 | **.983161** | **.922979** | **.747346** |

最终相比512在检测提高约.01215、分类/分割小降约.00132/.00280，接受检测短板优先的权衡，不宣称全面支配512。每次微调从上游joint best新建AdamW，156实际轮次不是最终checkpoint连续156轮。

基准逐类结果：`artifacts/validation_baseline.json`；固定split：`artifacts/split_manifest.json`。分类使用10类step AP（并列分数组）；检测IoU>=.5贪心一对一匹配、101点AP；分割原图逐类全验证集累计交并集，排除背景。隐藏评分实现未给出，内部AP插值口径明确披露。

最终分类T=2用于3位小数分数的排序保留，连续AP不变；NLL由.047184变差到.065956，**不是概率校准改善**。模型训练张量没有改变，检测/分割不受T影响。mask前景mIoU=.747346，多边形对GT为.746940；不能把与原mask的回填IoU=.999014当模型精度。

## 数据准备（完整附件已包含课程包）

从完整附件的`assets/数据和测试脚本.zip`取得课程包，放到源码项目根目录；也可直接在完整附件解压目录按START_HERE操作。585标注训练图+65无隐藏标签测试图；使用仓库附带的固定split，不重新随机划分。

```bash
python scripts/prepare_data.py --bundle 数据和测试脚本.zip --previous-split artifacts/split_manifest.json
python tests/test_metrics.py
python tests/test_fcos.py
python tests/test_augmentation.py
python tests/test_inference.py
python tests/test_calibration.py
python tests/test_error_analysis.py
python tests/smoke.py --imgsz 128 --detector fcos --device cpu
python scripts/evaluate.py --checkpoint weights/best_joint.pt --output artifacts/my_baseline_eval --device auto --batch-size 4
python scripts/analyze_errors.py --evaluation artifacts/my_baseline_eval
```

测试/验证入口需要数据准备完成。输出目录应为新目录。split SHA256为`efc80c5c5d08ba3df74daa5e167bc0034d2a45d33cbc8c76dc69d808d58b17d1`。

## 接手继续优化

先在本机重评基准，再从当前共同权重开新run。`--no-pretrained`避免额外下载ImageNet初始化，因为`--init-from`会加载全部共同骨干和三头。

```bash
python scripts/train.py --run-name teammate_fcos640_v1 --detector fcos --epochs 12 --imgsz 640 --batch-size 4 --workers 0 --seed 42 --lr 0.00005 --cls-weight 3 --det-weight 1 --seg-weight 2 --augment --save-candidates --no-pretrained --init-from weights/best_joint.pt
python scripts/evaluate.py --checkpoint outputs/teammate_fcos640_v1/best_joint.pt --output artifacts/teammate_fcos640_v1_eval --device auto --batch-size 4
python scripts/analyze_errors.py --evaluation artifacts/teammate_fcos640_v1_eval
```

平台checkpoint含T元数据，但train只加载state_dict，新模型训练不继承旧温度效果；新版本后处理必须在自己的验证结果上重新选择。**禁止用65图外观、输出或人工补标调参**。每轮报告全部三指标和逐类取舍，保留旧冻结候选，不能以牺牲另两任务来提高检测表面分数。

`best_joint.pt`不是可恢复AdamW的last；`--resume`只适用于含优化器/调度状态的last（完整组内交接包另附）。已结束周期的last不能盲目靠增大epochs改cosine调度；继续优化优先新`--init-from`。架构改动需显式处理权重兼容性，不默默丢层。

具体薄弱点：ship检测AP=.7918、分割IoU=.5669；vehicle检测AP=.8677。详见[优化交接](HANDOFF.md)。其中引用的完整历史证据、原始配置和旧交付文件均在本Release完整附件中；Git源码树内仅保留基准摘要。

## 新模型冻结与交付

```bash
python scripts/calibrate_classification.py --evaluation artifacts/teammate_fcos640_v1_eval
python scripts/select_thresholds.py --evaluation artifacts/teammate_fcos640_v1_eval
python scripts/freeze_model.py --checkpoint outputs/teammate_fcos640_v1/best_joint.pt --evaluation artifacts/teammate_fcos640_v1_eval --output-dir artifacts/my_final_model --manifest artifacts/my_final_model.json
python scripts/evaluate.py --checkpoint artifacts/my_final_model/best_joint.pt --output artifacts/my_final_eval --device auto --batch-size 4
```

确认derived checkpoint完整独立验证和任务取舍后，才导出测试预测：

```bash
python scripts/export_predictions.py --freeze artifacts/my_final_model.json --output artifacts/my_test_export --student-id REAL_ID --student-name REAL_NAME
```

将REAL_ID/REAL_NAME替换为真实提交人。官方checker只证明格式，不证明隐藏成绩。替换模型后必须重新生成对应平台截图/真实操作视频、报告指标/PPT和最终包；不能拿旧成果冒充新版证据。

## 协作方式

```bash
git switch -c optimize/your-name-v1
# 修改、跑真实验证后提交
git add src scripts tests README.md
git commit -m "Describe verified model change"
git push origin optimize/your-name-v1
```

仓库owner可推分支；其他组员公开clone无需授权，写权限须由owner添加Collaborator。未获得写权限时Fork仓库再发Pull Request，不要把token放进文件或URL。大权重、数据和课程原件均在Release完整附件中，避免写入Git历史。提交PR时附新run、配置、split SHA、三指标/逐类、误例、时间显存和共同checkpoint哈希。

原报告使用教师Word模板并保留评分区，平台25分、模型训练40分等评分依据见完整附件中的教师原件。方法与开源实现归属见[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
