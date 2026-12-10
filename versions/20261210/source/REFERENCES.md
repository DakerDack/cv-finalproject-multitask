# 参考实现、论文与制图来源

以下元数据于 2026-12-10 通过原始论文或官方文档核对。引用只说明构件来源，不代表本项目复现了这些论文的全部方法或结果。

1. Tsung-Yi Lin et al. *Feature Pyramid Networks for Object Detection*. CVPR, 2017. [CVF 原文](https://openaccess.thecvf.com/content_cvpr_2017/papers/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.pdf)。多尺度特征金字塔的背景来源；本项目的最终共享颈部以实际 YOLO11s 代码为准。
2. Zhi Tian, Chunhua Shen, Hao Chen, Tong He. *FCOS: Fully Convolutional One-Stage Object Detection*. ICCV, 2019. [CVF 原文](https://openaccess.thecvf.com/content_ICCV_2019/papers/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.pdf)。用于历史共享 FCOS 对照的技术背景。
3. Ultralytics. *YOLO11 documentation*. [官方文档](https://docs.ultralytics.com/models/yolo11/)。最终编码器与检测实现的来源；本项目联合三任务头是课程工程扩展，不把官方独立任务模型当成共享系统。
4. Fausto Milletari, Nassir Navab, Seyed-Ahmad Ahmadi. *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*. arXiv:1606.04797, 2016. [原始预印本](https://arxiv.org/abs/1606.04797)。Dice 目标的背景来源；本项目不是三维 V-Net，也没有使用医学数据。
5. Ilya Loshchilov, Frank Hutter. *Decoupled Weight Decay Regularization*. ICLR, 2019. [OpenReview 原文](https://openreview.net/pdf?id=Bkg6RiCqY7)。AdamW 背景来源；实际参数见源 run 配置。

制图技能的完整目录已安装，固定提交见 inputs/skill_sources.json：

- [SciPilot Figure Skill](https://github.com/Haojae/scipilot-figure-skill)：数据画像、图型选择、小样本逐点表达与布局检查。
- [Nature Figure Skill](https://github.com/jing1312/nature-figure-skill/tree/main/skills/nature-figure)：Python 单后端、统一导出 SVG/PDF/600 dpi TIFF、主张与证据边界。
- [GPT-Image2-Skill](https://github.com/wuyoscar/GPT-Image2-Skill/tree/main/skills/gpt-image)：科研机制图提示词与审校；通过宿主原生图像工具实际生成，工具未暴露精确模型版本。
- [PPT Master](https://github.com/hugohe3/ppt-master)：原生模板 round-trip 填充、可编辑文字和图形导出、容量与交付检查。

所有性能图读取项目已保存 JSON/CSV。AI 只生成方法概念与读出机制示意。真实样本、截图、操作视频不经 AI 合成。
