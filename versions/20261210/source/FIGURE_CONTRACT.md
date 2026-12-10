# 2026-12-10 科研汇报图形约定

- 使用已有 Python/matplotlib 工程；本轮不训练、不推理、不扩大超参数搜索。只读 12 月 5 日已冻结证据。
- SciPilot：先执行 profile_data，类别比较不画趋势连线，小样本显示全部种子；黑线为均值 ± 样本标准差，不是置信区间。
- Nature Figure：Python 单后端；统一 save_pub_set 导出 SVG、嵌入 TrueType 的 PDF、600 dpi TIFF；另存 PNG 与灰度预览。投影图字体大于论文印刷尺寸约定，避免直接缩小印刷图。
- GPT-Image2-Skill：使用其科研图 prompt gallery 及概念图审校流程，通过宿主原生 imagegen 生成方法概念图。宿主没有暴露模型版本，不能宣称调用了某个精确型号。
- AI 图只解释计算关系，不包含测量数据、真实遥感样本或平台截图。精确计算图与公式以 src/yolo_joint.py、src/yolo_postprocess.py、src/inference.py 为准。
- 最终成绩来自同一冻结权重的完整 117 图评估；对照是 raw best/last，不能把最终推理融合成绩倒填到种子实验。
- bootstrap 是已选定模型的配对图像条件区间，不消除选模偏差、训练随机性或未知地理相关性。
- 使用用户原模板的校徽、酒红横栏、页脚与几何；原件和旧版 PPT 不改。正文与公式可编辑，科学图另交付矢量源文件。
- 每张内容页对应来源与讲稿；完成后在 PowerPoint 实际导出 PDF/PNG 并检查全部页面。

三个技能已安装到用户 skills 目录，固定上游提交见 inputs/skill_sources.json。安装不执行上游提供的模型脚本。
