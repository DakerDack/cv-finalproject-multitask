# 新版本冻结前的待办与约束

本文件不是完成声明；所有运行状态以execution.json为准。

**18:54最新用户指令：平台演示也不用管。** 停止所有新浏览器演示/截图/录屏/视频，与PPT一样SKIPPED_BY_USER。保留已完成模型平台分派源码和真实图像API一致性检查；报告不能使用旧模型UI图假冒新截图。新报告构建/打包应取消平台视频强依赖，仅交付验证证据、Word/PDF及其余已授权内容。当前新演示服务7861已停止，没有新视频。

**18:19最新用户范围覆盖以下原计划待办：性能足够，不再优化；仅当前已启动none_seed44完成24轮并保存，其余未开始训练全部取消（rot90_seed44、HSV、分割加权及条件重复），不补齐实验。** 驱动90444、serial83600已暂停，只90568训练继续；无子进程等待器81436/83592/84680/91296均已停止。close_user_scope.py（session48315）等exit0后仅登记当前结果、终止悬挂驱动器、等待实际25run独立CPU复核并关闭，再复用已完成13候选至frontier_final。旧plan/原始receipt备份保留。

冻结现在必须等`user_scope_stop_execution.json=COMPLETE_USER_SCOPE_CLOSED`，不是要求已取消计划完成。performance_results改用summarize_partial_performance.py：none 3种子、rot90 2种子，配对仅42/43；HSV/加权n=0/未知。PPT取消。最终候选保持已验证312_seed44第28轮固定1.0/.968044422/.789335873，待当前run及其CPU验完后正式选型。后续只验证/冻结/65图/报告与交付，禁止再加优化。

用户17:59明确“不要管PPT了”：停止PPT所有新工作与修复，不再调用ppt-master；原生导入因临时目录WinError5失败，未改旧稿/没有新PPT，失败临时目录不交付。后文涉及PPT生成的旧待办被此指令取消，旧PPT仅作历史。模型、对照/独立验证、报告和其余交付继续。

1. GPU主队列`serial_queue/`：A12已完成 → YOLO两个配方各三个种子的剩余四次60轮 → FCOS none/rot90种子43/44四次24轮。禁止并行开启另一个GPU训练。所有src/*.py和核心训练器受输入hash检查，队列结束前不编辑src/inference.py或模型/损失/数据代码。
2. 光度队列现为`photometric_gate_v2/`。v1仅是无子进程的等待器，首次HSV训练前因门槛补充被安全替换，记录SUPERSEDED_BEFORE_ANY_TRAINING。v2等主队列COMPLETE后跑完整60轮，再独立CPU raw/固定配置比较；raw或完整模型的全三任务门槛通过才重复43/44。门槛与修改时点见PHOTOMETRIC_GATE_AMENDMENT.md；不在看见HSV结果后调整。
3. 独立CPU队列：best为`confirmed_evaluations_v2/`；last为`confirmed_last_evaluations_v2/`；全局beta.75的六个best为`fusion_evaluations/`。两个原始失败目录保留，修复说明见ENGINEERING_NOTES。三种子汇总需等待对应receipt COMPLETE，不能把计划填成mean±SD。
4. BN统计重估三项均退步，门槛false，拒绝采用、不继续。首选保留所有state tensor与联合训练源相同的普通候选。尚未开展额外HSV复验时不能标成完成。
5. 最终选择一个checkpoint及一个固定推理配置。当前仅seed42已有候选：312第37轮、640/beta.75/alpha0/delta1/gamma1/T1，完整CPU117图1.0/.9655975889260875/.7891255214189703。它对旧完整FCOS的图像bootstrap三项差值区间均高于0，但仍是已用开发集、已选择checkpoint条件下的区间，不是盲测或含训练方差的CI；.5分类仍3FP/3FN。不能据此提前冻结。
6. 全部实验结束后再改统一inference的模型构造/decoder分派，支持config.model_type=yolo_joint并保留旧FCOS。新模型使用YOLOInferenceNet，decode_yolo；一个encoder前向得到三任务，平台和导出共用。src/yolo_postprocess.py目前已实现固定分类logit融合及原MIL分割先验，不能被重复应用。
7. 旧freeze_model.py只适合原元数据缩放流程，且要求checkpoint旁有history、用is False检查旧safe()的0，不能直接拿Pareto子目录checkpoint套用。新冻结需显式核对推理候选与实际联合训练源的全部tensor相等，取outputs/<run>/history.csv验证完整60轮，复制history，保存全局设置、来源/目标hash及完整117图证据。旧b425冻结和旧65图不覆盖。冻好新权重后再次独立完整评估，才生成新版本65图并运行原样三checker。
8. 新报告需保留教师封面/评分栏、同一划分/初始化/预算、raw与固定部署结果、best与固定last、三种子SD、逐类/PR/真实误例和全部无增益结果。明确新模型的历史COCO初始化、没有新增数据；与FCOS差异不是纯架构因果消融。旧报告/视频/ZIP只作历史版本。
9. 文档可复用scripts/build_report.py的Report类保存模板封面，但原build内容/结构图硬编码FCOS，不能原样当作新YOLO报告。新图figures_v2已逐张查看，源脚本可导出PNG/PDF/SVG。Word/PDF/PPT需最终渲染逐页检查；演示视频必须是新冻结模型的真实浏览器操作。身份字段用户全部答复待定，不猜填旧姓名学号。
10. 原始课程训练输入588个中期SHA已全通过；冻结前复查教师/数据原件和旧冻结。测试真值/成绩未知，checker只代表格式。所有新交付写版本目录并做解压复现。GitHub先前已获全部公开授权，最终研究上传也保留旧发布；不要打印凭据或强制推送覆盖同学工作。
11. 17:18登记训练像素频率CE加权候选，`segmentation_balance_gate/`等HSV所有训练结束后才串行开始。仅468训练mask计算权重，包装器不改核心源码，Dice不变、不叠HSV。先seed42完整60轮，固定完整CPU三指标全不退步且检测/分割至少+.002才重复43/44，主比较和固定last均独立重算。该队列也结束前不要改受保护的src；`SEGMENTATION_BALANCE_PROTOCOL.md`、计数/权重SHA和测试均保留。新增队列尚未训练，不是性能收益。
12. `optional_evaluations/`等两个门槛队列结束后完整独立复算全部实际完成run的best/last、raw/固定读出，n=1的SD写null，不能写0。`final_frontier_queue/`等主frontier和该复核结束后合并三种子且门槛通过的新增方案；门槛失败的n=1仅保留负结果，不选另一个epoch“救回”方法。`frontier_final/`完成后才写实际最终选择。新freeze_research_model.py强制这些receipt完成、一个来源tensor逐项相等、全部有限、完整60轮、旧b425不变，再写新权重。
13. 新增audit_submission_roundtrip.py，冻结后对最终evaluation执行，输出必须是其`submission_roundtrip/`。真实117图通过正式相同JSON序列化读回再算AP/多边形IoU，不能用np.round近似格式器或只报原生值。第37轮pilot已完成：1.0/.965504655/.789061522，对原生检测-.000092934、分割-.0000639996；该pilot不是另一最终权重结果。新报告强制读取最终SHA一致的读回审计。
14. 新增draw_paper_examples.py，从保存的真实117图预测/原图/教师标注/native mask生成每例“原图+十类分数”和2×2框/分割对照，按6.2英寸字号设计；第37轮pilot已有实际生成并查看的图，不是新最终模型。最终evaluation需另生成`paper_examples/`，报告读取同SHA manifest和真实三例。统一色板与平台相同，不用图像生成工具模拟结果。
15. 最终选定后另把实际training-source（metadata协同前）独立完整重算到`final_source_raw/`；报告核对其SHA等于weights_identity的training_source_sha256，把实际零轮初始化、所选联合训练raw、相同权重固定推理分开列。初始课程MIL/class与det已很强，不能把这部分能力全部归因于新联合训练，也不能隐藏raw分类相对初始化的轻微下降。
16. 17:51主YOLO6/6训练及6/6完整固定读出已结束。yolo_results/为实际三种子GPU raw汇总。312_seed44 mean-best第28轮的CPU固定读出为1.0/.9680444220097193/.7893358731686912，严格不降低前37轮候选三项（det+.002446833、seg+.000210352）。实际PT与路径看fusion_evaluations receipt，可作新incumbent而非冻结；frontier_main正在复核，不改任何全局推理设置或新增方案的门槛。

文档运行时：C:/Users/DAKER/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe（3.12.16，docx/pypdf/pypdfium2/pdfplumber/reportlab/PIL可用，fitz没有）。捆绑Poppler位于dependencies/native/poppler/Library/bin。当前没有load_workspace_dependencies工具和捆绑LibreOffice；可用既有Word COM导出保留模板格式，再以捆绑Poppler/PDFium实际检查，明确记录renderer。模型Python仍为D:/CV_Experiment3/.venv/Scripts/python.exe，Torch2.11.0+cu128、NumPy2.5.2、Ultralytics8.4.192。
