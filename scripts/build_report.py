"""Build an evidence-based report from the teacher's retained DOCX template.

Run with the bundled document Python. Word COM exports PDF and refreshes fields
when --export-pdf is supplied; this script never modifies the retained template.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import subprocess

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from lxml import etree
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
PROJECT_TITLE = '多任务计算机视觉智能分析平台设计与实现'
CLASSES = ('airplane', 'ship', 'storage_tank', 'baseball_diamond', 'tennis_court',
           'basketball_court', 'ground_track_field', 'harbor', 'bridge', 'vehicle')
REFERENCES = [
    'He K, Zhang X, Ren S, Sun J. Deep Residual Learning for Image Recognition. CVPR, 2016. https://arxiv.org/abs/1512.03385',
    'Lin T Y, Dollár P, Girshick R, et al. Feature Pyramid Networks for Object Detection. CVPR, 2017. https://arxiv.org/abs/1612.03144',
    'Tian Z, Shen C, Chen H, He T. FCOS: Fully Convolutional One-Stage Object Detection. ICCV, 2019. https://arxiv.org/abs/1904.01355',
    'Torchvision. ResNet18 weights and implementation. https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html （访问2026-11-26；在线stable文档为0.29，实际执行为0.26.0，以本机源码和环境表为准）',
    'Torchvision v0.26.0. FCOSHead and compute_loss source. https://github.com/pytorch/vision/blob/v0.26.0/torchvision/models/detection/fcos.py （本项目复用预测塔和损失，未加载预训练FCOS检测器）',
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def fmt(value, digits=4):
    return 'N/A' if value is None else f'{float(value):.{digits}f}'


def experiment_rows(run_paths):
    result = []
    for path in run_paths:
        path = Path(path)
        if not (path / 'best_metrics.json').is_file():
            continue
        config = read_json(path / 'config.json')
        metrics = read_json(path / 'best_metrics.json')
        with (path / 'history.csv').open(encoding='utf-8-sig', newline='') as stream:
            history = list(csv.DictReader(stream))
        result.append({'run': path.name, 'config': config, 'metrics': metrics, 'history': history,
                       'actual_epochs': len(history), 'planned_epochs': config['epochs'],
                       'epoch_minutes_sum': sum(float(row['elapsed_seconds']) for row in history) / 60,
                       'peak_gpu_mb': max((float(row.get('peak_gpu_mb', 0)) for row in history), default=0)})
    return result


def diagrams(out, detector):
    font_path = 'C:/Windows/Fonts/msyh.ttc'
    font = ImageFont.truetype(font_path, 30)
    small = ImageFont.truetype(font_path, 26)

    def figure(name, boxes, arrows, size):
        image = Image.new('RGB', size, 'white')
        draw = ImageDraw.Draw(image)
        for bounds, text in boxes:
            draw.rectangle(bounds, fill='#F1F5FA', outline='#244467', width=3)
            draw.multiline_text(((bounds[0]+bounds[2])/2, (bounds[1]+bounds[3])/2), text,
                                fill='#15263A', font=font, anchor='mm', align='center', spacing=10)
        for start, end in arrows:
            draw.line([start, end], fill='#244467', width=4)
            x, y = end
            draw.polygon([(x, y), (x-14, y-8), (x-14, y+8)], fill='#244467')
        draw.text((35, size[1]-45), name, font=small, fill='#42556A')
        path = out / ('architecture.png' if 'backbone' in name else 'platform_flow.png')
        image.save(path)
        return path

    pyramid = 'FPN P2/P3/P4/P5\nstride 4/8/16/32' if detector == 'fcos' else 'FPN P3/P4/P5\nstride 8/16/32'
    architecture = figure('One trainable backbone; joint loss updates the same parameters', [
        ((25, 270, 240, 440), 'RGB image\nletterbox'),
        ((310, 220, 620, 490), 'Shared ResNet18\nC2 / C3 / C4 / C5\nImageNet init'),
        ((730, 90, 1110, 240), 'Classification\nGAP + linear\n10 sigmoid scores'),
        ((730, 310, 1110, 480), pyramid),
        ((1220, 260, 1640, 410), 'Detection\n'+('FCOS + centerness' if detector == 'fcos' else 'Center-grid head')+'\nclass + ltrb'),
        ((1220, 490, 1640, 670), 'Segmentation\nFPN P3 + C2 skip\n11-class pixel logits'),
    ], [((240, 355), (310, 355)), ((620, 265), (730, 165)), ((620, 385), (730, 385)),
        ((1110, 365), (1220, 335)), ((1110, 430), (1220, 560))], (1700, 780))
    flow = figure('Errors keep the input and allow retry; queued inference serializes repeated clicks', [
        ((20, 80, 245, 240), 'Upload\npreview'), ((300, 80, 525, 240), 'Validate\nimage / weights'),
        ((580, 80, 805, 240), 'Letterbox\nnormalize'), ((860, 80, 1085, 240), 'One shared\nforward'),
        ((1140, 80, 1365, 240), 'Native-size\npostprocess'), ((1420, 80, 1645, 240), 'Three results\ndownload'),
    ], [((245, 160), (300, 160)), ((525, 160), (580, 160)), ((805, 160), (860, 160)),
        ((1085, 160), (1140, 160)), ((1365, 160), (1420, 160))], (1690, 340))
    return architecture, flow


class Report:
    def __init__(self, template):
        self.doc = Document(template)
        self.source_cover = [etree.tostring(e) for e in list(self.doc._element.body)[:4]]
        title_cell = self.doc.tables[0].rows[-1].cells[4]
        assert self.doc.tables[0].rows[-1].cells[0].text == '题目：' and title_cell.text == ''
        assert title_cell._tc.tcPr.gridSpan.val == 13, 'Teacher title slot layout changed'
        paragraph = title_cell.paragraphs[0]
        run = paragraph.add_run(PROJECT_TITLE)
        paragraph_run_properties = paragraph._p.pPr.find(qn('w:rPr'))
        if paragraph_run_properties is not None:
            run._r.insert(0, deepcopy(paragraph_run_properties))
        self.expected_cover = [etree.tostring(e) for e in list(self.doc._element.body)[:4]]
        # Verify the only permitted cover edit is the new title run inside the
        # existing blank title cell; fixed wording and all cell properties stay.
        run._r.getparent().remove(run._r)
        assert [etree.tostring(e) for e in list(self.doc._element.body)[:4]] == self.source_cover
        paragraph._p.append(run._r)
        # Preserve the first page's exact paragraph/table XML and existing section,
        # headers, footers and styles. Replace only the obsolete TOC and body slots.
        for element in list(self.doc._element.body)[4:]:
            if element.tag != qn('w:sectPr'):
                self.doc._element.body.remove(element)
        for name, size, bold in [('ReportTitle', 20, True), ('ReportBody', 10.5, False), ('ReportHeading1', 18, True),
                                  ('ReportHeading2', 13, True), ('ReportCaption', 10, False),
                                  ('ReportTable', 9, False)]:
            style = self.doc.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH)
            style.font.name = 'Times New Roman'
            style.font.size = Pt(size)
            style.font.bold = bold
            style.font.color.rgb = RGBColor(0, 0, 0)
            style._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'), '宋体' if not bold else '黑体')
            style.paragraph_format.space_after = Pt(5)
            style.paragraph_format.line_spacing = 1.3
            if bold:
                style.paragraph_format.keep_with_next = True
                style.paragraph_format.space_before = Pt(12)
        self.figure_number = 0
        self.table_number = 0
        self.missing = []
        self.doc.add_page_break()
        self.p(PROJECT_TITLE, 'ReportTitle')
        self.p('项目设计报告', 'ReportCaption')
        self.p('目录', 'ReportTitle')
        p = self.p('')
        field = OxmlElement('w:fldSimple')
        field.set(qn('w:instr'), 'TOC \\t "ReportHeading1,1,ReportHeading2,2" \\h \\z')
        p._p.append(field)
        self.doc.add_page_break()

    def p(self, text, style='ReportBody'):
        return self.doc.add_paragraph(text, style=style)

    def heading(self, text, level=1):
        if level == 1 and len(self.doc.paragraphs) > 11:
            self.doc.add_page_break()
        return self.p(text, f'ReportHeading{level}')

    def table(self, title, headers, rows, widths=None):
        self.table_number += 1
        self.p(f'{title}见表{self.table_number}。')
        cap = self.p(f'表{self.table_number}  {title}', 'ReportCaption')
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.keep_with_next = True
        table = self.doc.add_table(rows=1, cols=len(headers))
        table.autofit = False
        table.alignment = WD_TABLE_ALIGNMENT.LEFT
        section = self.doc.sections[-1]
        content_width = int(section.page_width - section.left_margin - section.right_margin)
        ratios = widths or [1] * len(headers)
        column_widths = [round(content_width * width / sum(ratios)) for width in ratios]
        column_widths[-1] += content_width - sum(column_widths)
        for column, width in zip(table.columns, column_widths):
            column.width = width
        properties = table._tbl.tblPr
        preferred_width = properties.find(qn('w:tblW'))
        if preferred_width is None:
            preferred_width = OxmlElement('w:tblW')
            properties.append(preferred_width)
        preferred_width.set(qn('w:type'), 'dxa')
        preferred_width.set(qn('w:w'), str(round(content_width / 635)))
        indent = properties.find(qn('w:tblInd'))
        if indent is None:
            indent = OxmlElement('w:tblInd')
            properties.append(indent)
        indent.set(qn('w:type'), 'dxa')
        indent.set(qn('w:w'), '0')
        for cell, text in zip(table.rows[0].cells, headers):
            cell.text = str(text)
            shade = OxmlElement('w:shd')
            shade.set(qn('w:fill'), 'E8EEF5')
            cell._tc.get_or_add_tcPr().append(shade)
        repeat = OxmlElement('w:tblHeader')
        table.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in rows:
            for cell, text in zip(table.add_row().cells, row):
                cell.text = str(text)
        for row_index, row in enumerate(table.rows):
            row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
            for cell, width in zip(row.cells, column_widths):
                cell.width = width
                for paragraph in cell.paragraphs:
                    paragraph.style = 'ReportTable'
                    paragraph.paragraph_format.space_after = Pt(3)
                    paragraph.paragraph_format.space_before = Pt(3)
                    paragraph.paragraph_format.keep_with_next = (
                        row_index == 0 or (len(rows) <= 5 and row_index < len(table.rows) - 1))
        borders = OxmlElement('w:tblBorders')
        for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
            border = OxmlElement('w:' + side)
            for key, value in [('val', 'single'), ('sz', '4'), ('color', 'BCC7D3')]:
                border.set(qn('w:' + key), value)
            borders.append(border)
        table._tbl.tblPr.append(borders)
        self.p('')
        return self.table_number

    def figure(self, path, caption, width=6.2):
        path = Path(path)
        if not path.is_file():
            self.missing.append(str(path))
            self.p('未取得真实图片证据：' + caption)
            return None
        self.figure_number += 1
        self.p(f'{caption}见图{self.figure_number}。')
        paragraph = self.p('')
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.keep_with_next = True
        paragraph.add_run().add_picture(str(path), width=Inches(width))
        p = self.p(f'图{self.figure_number}  {caption}', 'ReportCaption')
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        return self.figure_number

    def save(self, path):
        assert [etree.tostring(e) for e in list(self.doc._element.body)[:4]] == self.expected_cover
        self.doc.save(path)


def build(args):
    evaluation = args.evaluation.resolve()
    metrics = read_json(evaluation / 'metrics.json')
    config = metrics['config']
    audit = read_json(ROOT / 'artifacts/data_audit_20261126_v2.json')
    environment = read_json(ROOT / 'artifacts/environment.json')
    run_paths = args.compare
    comparison_rows = []
    if args.comparison and args.comparison.exists():
        comparison_rows = read_json(args.comparison)
        run_paths = [ROOT / 'outputs' / row['run'] for row in comparison_rows]
    experiments = experiment_rows(run_paths)
    args.output.mkdir(parents=True, exist_ok=True)
    assets = args.output / 'report_assets'
    assets.mkdir(exist_ok=True)
    architecture, flow = diagrams(assets, config.get('detector', 'center'))
    report = Report(args.template)
    r = report
    r.heading('一 项目概述')
    r.p('本项目面向课程提供的遥感图像，设计同一可训练骨干上的多标签分类、目标检测和语义分割模型。用户上传一张图像后，平台通过一次共享骨干前向同时得到三种输出。工程目标是使联合模型的真实独立验证表现可复核，并提供可运行的平台和符合课程格式的提交结果。')
    r.p(f'本文所有最终验证值来自固定117张验证图像及同一权重：分类Macro-mAP={fmt(metrics["classification_map"])}，检测mAP@0.5={fmt(metrics["detection_map50"])}，前景分割mIoU={fmt(metrics["segmentation_miou"])}。隐藏测试集没有人工补标或真实成绩，格式检查通过不能解释为测试精度。')
    r.p('实现范围包括标注检查、共享模型、联合训练、独立评估、原图结果恢复、三种JSON导出及本地Gradio交互。本工程完成共享网络组装、P2/FPN连接、三任务集成、目标分配与数据/评估/平台代码；ResNet18与FCOS分类/框/中心度预测塔及损失复用torchvision，不能将其宣称为全部自行设计。方法来源见第六章。')
    r.heading('二 数据集设计')
    r.p('原始数据来自教师“数据和测试脚本.zip”，内含train.zip与test.zip。训练部分585张图像、3528个检测框和3528条分割区域；测试部分65张，仅提供图像信息。三个任务使用相同image_id、文件名、尺寸和类别ID，类别顺序固定为1至10。')
    r.p(f'沿用实验五已保存的按图像ID划分，训练468张、验证117张；随机种子由划分清单保存，训练种子为{config["seed"]}。划分文件SHA256={metrics["split_sha256"]}。仅固定验证集用于模型选择。数据审计检查了文件、尺寸、框范围、多边形、图像哈希及划分不重叠；完整细节保存在artifacts/data_audit_20261126_v2.json。')
    distribution = audit['class_distribution']
    r.table('固定划分的类别分布', ['ID/类别', '训练图/目标', '验证图/目标', '验证GT像素'],
            [[f'{i+1} {name}', f'{distribution["train"][name]["images"]}/{distribution["train"][name]["instances"]}',
              f'{distribution["val"][name]["images"]}/{distribution["val"][name]["instances"]}',
              distribution['val'][name]['independent_gt_pixels']] for i, name in enumerate(CLASSES)], [2.35, 1.1, 1.1, 1.4])
    r.p('输入使用保持纵横比的letterbox，缩放到目标尺寸并居中填充；RGB按ImageNet均值和标准差归一化。检测框使用相同的x/y缩放率和平移量；分割掩膜采用最近邻缩放，填充区记为255并在损失中忽略。分类标签保持10维多热向量。')
    r.p('训练分割为背景加10类的互斥掩膜，重叠处按标注顺序覆盖；教师评分按每类多边形区域独立取并集。因此验证真值使用10个独立布尔掩膜，避免用被覆盖后的单张类别图代替官方定义。预测仍是11类argmax，跨类重叠像素存在表达限制，本文将其作为模型局限。')
    r.heading('三 模型设计与训练')
    r.heading('3.1 统一共享结构', 2)
    r.p('ResNet18输出C2、C3、C4、C5，步长为4、8、16、32。分类头对C5全局平均池化、Dropout(0.2)和线性映射，输出10个独立logit。FPN的1×1侧向投影和自顶向下融合提供96通道多尺度特征；检测和分割均回传同一个骨干。')
    r.p('FCOS版本额外融合P2以改善小目标采样覆盖，检测头在步长4/8/16/32上输出类别logit、非负ltrb距离和中心度。分割头拼接上采样P3与C2，经卷积细化后输出11类原输入尺寸logit。分类、检测与分割来自同一模型调用，不使用旧实验三、四、五的单任务模型替换结果。' if config.get('detector') == 'fcos' else '基线检测在步长8/16/32上采用单中心格点类别监督与ltrb回归；分割头拼接上采样P3与C2，经卷积细化输出11类原输入尺寸logit。')
    r.figure(architecture, '统一模型结构与共享特征路径')
    r.p(f'最终模型参数量为{config.get("parameters", "配置未记录")}；独立评估记录{metrics["backbone_forward_calls"]}次共享骨干前向，覆盖{metrics["validation_images"]}张图。三个分支分别回传同一骨干参数及联合参数更新已由梯度测试验证，日志见artifacts/shared_gradient_cpu.log与artifacts/fcos_shared_gradient_cpu.log。')
    r.heading('3.2 联合损失与检测改进', 2)
    r.p(f'L = {config["cls_weight"]} Lcls + {config["det_weight"]} Ldet + {config["seg_weight"]} Lseg。')
    r.p('Lcls为10类BCEWithLogits；Lseg为加权像素交叉熵与前景Dice之和，背景CE权重0.25、前景权重1，Dice仅平均当前批次存在的前景类。Ldet在中心基线中为正负分别归一化BCE与SmoothL1；FCOS中为sigmoid focal、GIoU框损失与中心度BCE之和。各项均保持正权重并在同一步联合反传。')
    r.p('FCOS采用框内多点监督、中心采样和分层尺度范围；重叠目标按较小框面积分配。中心度降低远离中心的低质量框分数，解码分数为类别概率与中心度概率乘积的平方根。检测改进同时改变分配、损失和P2尺度，因此性能差异表示这一整套方案的效果，不能单独归因于某一个模块。')
    assignment = ROOT / 'artifacts/fcos_train_assignment_384.json'
    if assignment.exists():
        r.p('目标分配专项审计以468张训练图的真实框为依据：步长8/16/32可能漏掉狭小目标的正采样点；增加P2后重新检查正样本覆盖。覆盖改善是训练监督可表达性的证据，最终收益仍由独立验证指标决定；原始计数和异常框位置见artifacts/fcos_train_assignment_384.json。')
    r.heading('3.3 环境与可复现训练', 2)
    settings = [('GPU', environment['gpu']), ('Python / PyTorch', environment['python'].split()[0]+' / '+environment['torch']),
                ('torchvision / CUDA runtime', environment['torchvision']+' / '+environment['cuda']),
                ('输入 / batch / workers', f'{config["imgsz"]} / {config["batch_size"]} / {config["workers"]}'),
                ('计划epoch / 初始LR', f'{config["epochs"]} / {config["lr"]}'),
                ('训练随机种子', config['seed']),
                ('同步几何增强', '训练时随机水平/垂直翻转' if config.get('augment') else '未启用随机翻转'),
                ('本阶段 init_from', config.get('init_from') or '无；共享骨干以ImageNet权重初始化'),
                ('初始联合权重SHA256', (str(config['initial_checkpoint_sha256'])[:16] + '…；完整值见本run config.json')
                 if config.get('initial_checkpoint_sha256') else '无联合模型初始化权重'),
                ('优化器 / 权重衰减', 'AdamW / 0.0001'), ('调度 / 数值', 'CosineAnnealingLR；CUDA AMP；梯度范数裁剪5.0'),
                ('初始化', str(config.get('pretrained_source'))), ('checkpoint epoch', metrics.get('checkpoint_epoch'))]
    r.table('最终联合模型训练设置', ['项目', '真实配置'], settings, [2, 4])
    r.p('共享骨干以torchvision ResNet18 ImageNet1K_V1权重初始化[1,4]；FCOS预测塔与损失依照实际安装的torchvision 0.26.0源码[5]。在线stable API文档当前为0.29，其接口说明不替代本机0.26.0的执行证据。未加载旧课程单任务权重或预训练FCOS检测器。训练依赖、命令、种子、配置、源代码快照、划分和权重哈希均保留。目录当前不是Git仓库，故用阶段一源码ZIP与SHA256清单保存代码差异依据，没有虚构git commit。')
    if config.get('init_from'):
        r.p(f'最终模型来自分阶段联合微调：本阶段从{config["init_from"]}加载同一共享联合模型的已选最佳权重，最终采用本阶段epoch {metrics["checkpoint_epoch"]}。init_from只加载模型参数，各微调阶段新建AdamW与余弦调度器，并非恢复优化器状态的resume。其上游也应沿各run的init_from与initial_checkpoint_sha256追踪；不能把各run计划轮数相加并声称这一最终权重连续完成了全部轮次，因为初始化来自上游较早的best epoch。')
    benchmarks = [ROOT / 'artifacts/benchmark_final_cuda.json', ROOT / 'artifacts/benchmark_final_cpu.json']
    if all(path.exists() for path in benchmarks):
        measured = [read_json(path) for path in benchmarks]
        r.table('最终模型本机单验证图预热推理成本', ['设备', '网络与解码中位 ms', '含绘制全流程中位 ms', '预热/测量次数'],
                [[row['device'], fmt(row['network_and_decoding']['median_seconds'] * 1000, 2),
                  fmt(row['full_pipeline_including_render']['median_seconds'] * 1000, 2),
                  f'{row["warmup"]}/{row["measured_repeats"]}'] for row in measured], [1.0, 1.7, 2.0, 1.5])
        r.p(f'成本测试使用同一真实验证图与{measured[0]["input_size"]}输入、{measured[0]["parameters"]:,}参数的最终权重，均为单图预热后重复测量。结果仅代表当前笔记本电源、温度和线程设置下的本地热启动延迟，不是准确率指标、全数据分布速度或跨模型速度对照；原始样本见artifacts/benchmark_final_cuda.json与benchmark_final_cpu.json。')
    r.heading('3.4 实验与对照', 2)
    r.table('同一固定验证划分的联合模型版本', ['实验', '轮数 实跑/计划', '分类mAP', '检测AP50', '分割mIoU'],
            [[x['run'], f'{x["actual_epochs"]}/{x["planned_epochs"]}',
              fmt(x['metrics']['classification_map']), fmt(x['metrics']['detection_map50']),
              fmt(x['metrics']['segmentation_miou'])] for x in experiments], [2.4, 1.05, .85, .85, .85])
    r.p('表中读数来自各run的best_metrics.json与history.csv；训练中保存的最佳点采用三任务指标算术平均作为工程筛选参考，并非教师给定加权成绩。最终选择必须同时检查三项指标、弱类及Pareto取舍。实跑轮数不同或中断的实验仅为开发对照，不能当作严格等预算消融；主结论以本章说明和第五章独立验证为准。')
    if comparison_rows and all('plot_alias' in row for row in comparison_rows):
        r.p('对照曲线短别名与上表各run对应：' + '；'.join(
            f'{row["plot_alias"]}={row["run"]}' for row in comparison_rows) + '。')
    r.table('各run实际记录的训练成本', ['run', 'epoch耗时合计 分钟', '峰值GPU allocated MiB'],
            [[x['run'], fmt(x['epoch_minutes_sum'], 2), fmt(x['peak_gpu_mb'], 1)]
             for x in experiments], [2.8, 1.6, 1.8])
    r.p('成本为history.csv中elapsed_seconds求和后除以60，显存为各epoch peak_gpu_mb最大值，表示PyTorch峰值已分配显存而非整卡总占用。两个384输入run曾并行训练，GPU竞争会改变耗时；各阶段分辨率、增强、联合权重初始化和计划轮数也不同，不能据此公平比较架构速度。')
    previous_metrics = ROOT / 'artifacts/evaluation_fcos512/metrics.json'
    if config.get('imgsz') == 640 and previous_metrics.exists():
        previous = read_json(previous_metrics)
        r.p('最终640输入候选与512候选的独立验证比较：' + '；'.join(
            f'{label} {fmt(previous[key], 6)}→{fmt(metrics[key], 6)}（差值{float(metrics[key])-float(previous[key]):+.6f}）'
            for label, key in [('分类mAP', 'classification_map'), ('检测AP50', 'detection_map50'), ('分割mIoU', 'segmentation_miou')])
            + '。最终选择记录了检测收益与分类、分割的小幅取舍，不能表述为640对512三项全面提升；分辨率与继续联合微调共同变化，也不能据此单独推断分辨率的因果收益。')
    if args.comparison and (args.comparison.parent / 'comparison.png').exists():
        r.figure(args.comparison.parent / 'comparison.png', '固定验证集各联合run的三任务指标对照')
    r.figure(evaluation / 'training_curves.png', '最终run的联合损失 各任务损失和验证指标曲线')
    r.heading('四 平台设计与实现')
    r.p('平台采用本地Gradio：上传和预览区接收RGB图像；用户选择auto/CPU/CUDA并点击“统一推理”。JointPredictor严格加载一个联合checkpoint，一次共享前向后分别执行sigmoid分类、检测解码/NMS和分割原图恢复。一次调用不会调度三个独立网络。')
    r.figure(flow, '从上传到三任务结果与错误重试的运行逻辑')
    r.p('分类表展示全部10类连续分数。检测图在原图坐标绘制类别与置信度，显示阈值可调；分割叠加图与固定类别图例对应，背景不着色。下载ZIP包含结果元数据、原图尺寸class_mask.png和两张可视化。下载JSON用于交互查看，课程三份提交JSON由专用导出脚本生成。')
    r.p('无输入、异常图像、缺权重、CUDA不可用、加载不兼容和显存不足给出可重试提示。队列串行执行推理，限制重复点击并发；错误会清空本次输出，保留上传输入。平台默认监听127.0.0.1，源码README给出权重位置和启动命令。')
    threshold_path = evaluation / 'threshold_selection.json'
    if threshold_path.exists():
        thresholds = read_json(threshold_path)
        operating = thresholds['display_selection']
        r.p(f'最终平台显示阈值为{thresholds["display_threshold"]:.2f}，在固定验证集按候选阈值的micro-F1选择：TP={operating["TP"]}、FP={operating["FP"]}、FN={operating["FN"]}、micro-F1={fmt(operating["F1"], 6)}。测试JSON导出阈值为{thresholds["export_threshold"]:.2f}，其目的是保留AP排序候选；AP评价与清晰界面展示的阈值用途不同。选择规则及候选表在测试推理前冻结，未使用测试真值调参。本文误例和逐类固定阈值统计仍明确使用0.25，避免混同三个阈值。')
    for path, caption in [(args.screenshots / 'upload.png', '实际平台上传与预览操作'),
                           (args.screenshots / 'results.png', '实际平台推理完成后三任务结果')]:
        r.figure(path, caption)
    r.heading('五 实验结果与分析')
    r.heading('5.1 独立验证口径与整体结果', 2)
    r.p('分类按每类分数排序，对同分组统一处理，采用阶梯积分AP，再对有真值的类别取宏平均。检测在原图坐标按同图同类未匹配真值、置信度降序贪心匹配，IoU≥0.5为TP；AP采用101召回点插值，推理置信度下限0.001，分类别NMS=0.6，max_det=300。补充分类统计阈值0.5，检测统计阈值0.25。未取得教师隐藏评分代码，101点AP是本文明确实现口径，不能声称已与隐藏评分实现逐数一致。')
    r.p('分割预测先裁去letterbox填充再最近邻恢复原图；各类别真值合并同类多边形，在完整117图累计TP、FP、FN，再计算IoU=TP/(TP+FP+FN)。仅平均并集非零的前景类别，不含背景；两边均空记N/A，有预测无真值的类别IoU=0。')
    r.table('单一最终权重的117图独立验证', ['指标', '值', '有效类别'], [
        ['分类 Macro-mAP', fmt(metrics['classification_map'], 6), len(metrics['classification'])],
        ['检测 mAP@0.5', fmt(metrics['detection_map50'], 6), len(metrics['detection'])],
        ['前景分割 mIoU', fmt(metrics['segmentation_miou'], 6), metrics['segmentation_valid_classes']]], [3.4, 1.4, 1.2])
    r.p(f'评估权重SHA256={metrics["checkpoint_sha256"]}。独立评估耗时{metrics["evaluation_seconds"]:.1f}秒；记录的模型前向及设备拷贝时间合计{metrics["forward_seconds_including_device_copy"]:.3f}秒。该时间来自本地离线批量评估，不等同于平台端到端延迟或生产吞吐。')
    temperature = float(config.get('classification_temperature', 1.0))
    calibration_path = ROOT / 'artifacts/evaluation_selected_raw/classification_calibration.json'
    if temperature != 1.0 and calibration_path.exists():
        scaling = read_json(calibration_path)
        assert float(scaling['selected_temperature']) == temperature
        original, selected = scaling['uncalibrated'], scaling['selection']
        r.p('三位小数导出的分类分数缩放', 'ReportHeading2')
        r.p(f'教师要求JSON分数保留三位小数，量化会产生额外同分组。最终分类分数采用p=σ(z/T)，其中z为联合分类头logit，10类共用一个T={temperature:g}。在固定117图验证集的预先列举候选中，先要求连续Macro-AP不低于原值超过0.0001，再最大化三位小数Macro-AP；只有三位小数AP并列时用较低二元NLL破同分。选择未读取隐藏测试图或标签，且不是逐类增加自由参数。')
        r.table('分类输出缩放的量化收益与NLL代价', ['T', '连续Macro-AP', '三位小数Macro-AP', '二元NLL'],
                [[row['temperature'], fmt(row['classification_map'], 6), fmt(row['rounded_3dp_map'], 6), fmt(row['binary_NLL'], 6)]
                 for row in [original, selected]], [.7, 1.6, 2.0, 1.5])
        r.p(f'连续AP保持{fmt(selected["classification_map"], 6)}，三位小数AP由{fmt(original["rounded_3dp_map"], 6)}变为{fmt(selected["rounded_3dp_map"], 6)}；但二元NLL由{fmt(original["binary_NLL"], 6)}变为{fmt(selected["binary_NLL"], 6)}，本次概率NLL变差。此步骤优化的是固定输出精度下的排序保留，不能称为概率更准或新的训练收益；NLL优先探索与最终AP优先选择的记录均保留。')
        r.p('正温度对logit排序单调，因此连续排序以及连续分数上的0.5二值标签不变，检测和分割输出不变。最终仍是原来训练的同一个三任务网络，只修改后处理配置；有限验证集上的单参数选择仍有选择不确定性。')
        identity_path = ROOT / 'artifacts/final_model/weights_identity.json'
        if identity_path.exists():
            identity = read_json(identity_path)
            assert identity['final_checkpoint_sha256'] == metrics['checkpoint_sha256']
            r.p(f'逐张量核对记录：{identity["tensor_count"]}个state tensor与所选训练源完全一致，changed_weights={identity["changed_weights"]}；证据见artifacts/final_model/weights_identity.json。温度选择原始值和候选表见artifacts/evaluation_selected_raw/classification_calibration.json。')
    r.heading('5.2 逐类分类与检测', 2)
    r.table('逐类分类AP与阈值0.5错误计数', ['类别', 'AP', 'TP', 'FP', 'FN', 'TN', 'F1'],
            [[c['name'], fmt(c['AP']), c['TP'], c['FP'], c['FN'], c['TN'], fmt(c['F1'])]
             for c in metrics['classification']], [2.1, .7, .55, .55, .55, .6, .7])
    r.table('逐类检测AP50与阈值0.25表现', ['类别', 'GT', 'AP50', 'P', 'R', 'F1'],
            [[c['name'], c['GT'], fmt(c['AP50']), fmt(c['precision']), fmt(c['recall']), fmt(c['F1'])]
             for c in metrics['detection']], [2.1, .6, .85, .85, .85, .85])
    r.figure(evaluation / 'precision_recall.png', '分类与检测的真实验证PR曲线')
    r.heading('5.3 检测面积分组与漏检候选诊断', 2)
    error_path = evaluation / 'error_analysis.json'
    if error_path.exists():
        errors = read_json(error_path)
        assert errors['checkpoint_sha256'] == metrics['checkpoint_sha256'], 'Error analysis uses another checkpoint'
        diagnosis = errors['detection']
        total = diagnosis['totals']
        r.p(f'在检测置信度0.25、IoU0.5下，固定验证集累计TP={total["TP"]}、FP={total["FP"]}、FN={total["FN"]}，召回率={fmt(total["recall"])}。以下统计直接来自已保存预测的error_analysis.json，逐类计数已与metrics.json断言一致；不重新加载模型或使用测试图。')
        area_labels = {'small_native_lt_32_squared': '小：原图面积<32²',
                       'medium_native_32_to_96_squared': '中：32²≤原图面积<96²',
                       'large_native_ge_96_squared': '大：原图面积≥96²'}
        r.table('原图GT框面积分组的固定阈值检测召回', ['原图GT面积组', 'GT', 'TP', 'FN', 'Recall'],
                [[area_labels[key], item['GT'], item['TP'], item['FN'], fmt(item['recall'])]
                 for key, item in diagnosis['native_area_bins'].items()], [2.6, .8, .8, .8, 1.2])
        r.p('面积以原图真值框像素面积划分，统计GT、TP与FN，而不是COCO面积分组AP，也不是缩放后输入空间或特征图中的目标大小。')
        labels = diagnosis['FN_candidate_labels_zh']
        r.table('漏检FN的候选证据分解', ['互斥主类别', 'FN数量'],
                [[labels[key], value] for key, value in diagnosis['FN_candidate_decomposition'].items()], [4.9, 1.3])
        for item in sorted(diagnosis['classes'], key=lambda x: x['AP50'])[:2]:
            details = '；'.join(f'{labels[key]}={count}' for key, count in item['FN_candidate_decomposition'].items() if count)
            r.p(f'检测弱类{item["name"]}：AP50={fmt(item["AP50"])}，GT={item["GT"]}，TP/FP/FN={item["TP"]}/{item["FP"]}/{item["FN"]}，Recall={fmt(item["recall"])}。其FN候选观察：{details or "无漏检"}。')
        r.p('分解按匹配竞争、同类低分重合、异类高分重合、同类定位候选、无上述邻近证据的顺序为每个FN分配一个主类别。同一低分或异类框可以支持多个FN的邻近观察，因此计数不是降低阈值能够回收的TP数；且只可见经过NMS、top-k和max_det截断后保存的候选。这些是描述性证据与候选解释，不能证明低分、目标尺寸或边界误差的因果机制。')
        earlier = [ROOT / 'artifacts/evaluation_center_baseline/error_analysis.json',
                   ROOT / 'artifacts/evaluation_fcos384/error_analysis.json']
        if all(path.exists() for path in earlier):
            base, fcos = [read_json(path) for path in earlier]
            a, b = base['detection']['totals'], fcos['detection']['totals']
            r.p(f'中心基线与FCOS384的独立评估对照：AP50由{fmt(base["detection_map50"])}变为{fmt(fcos["detection_map50"])}；阈值0.25下TP由{a["TP"]}变为{b["TP"]}，FP由{a["FP"]}变为{b["FP"]}，FN由{a["FN"]}变为{b["FN"]}，召回由{fmt(a["recall"])}变为{fmt(b["recall"])}。AP与固定阈值召回、误检必须分别评估，不能将AP提升表述为所有检测方面全面提升。该对照与当前最终模型的结果分别报告。')
    else:
        r.p('当前尚未取得与最终权重对应的error_analysis.json；面积分组与漏检候选诊断未完成，不能用主观解释替代实际统计。')
    r.heading('5.4 原图分割与多边形导出', 2)
    r.table('原图逐类累计分割统计', ['类别', 'GT像素', 'TP', 'FP', 'FN', 'IoU'],
            [[c['name'], c['GT_pixels'], c['TP'], c['FP'], c['FN'], fmt(c['IoU'])]
             for c in metrics['segmentation']], [1.8, .9, .9, .9, .9, .7])
    poly = metrics['polygon_export']
    r.p(f'对预测掩膜导出外轮廓多边形后重新栅格化，平均前景回填IoU为{fmt(poly["mean_roundtrip_IoU"], 6)}；提交表示对真值mIoU为{fmt(poly["miou_against_GT"], 6)}，相对原预测变化{fmt(poly["miou_change_from_native_mask"], 6)}。改变的逐类像素成员数为{poly["changed_class_pixel_memberships"]}。外轮廓会填平孔洞，零面积的孤立像素或线会被省略，因此模型原图mask分数与最终多边形表示分数分别报告。')
    r.figure(evaluation / 'metrics_by_class.png', '同一联合权重的三任务逐类验证指标')
    worst_det = min(metrics['detection'], key=lambda c: c['AP50'])
    worst_seg = min(metrics['segmentation'], key=lambda c: c['IoU'] if c['IoU'] is not None else 2)
    r.p(f'检测最弱类别为{worst_det["name"]}，AP50={fmt(worst_det["AP50"])}；分割最弱类别为{worst_seg["name"]}，IoU={fmt(worst_seg["IoU"])}。类别样本量、目标尺寸和外观混淆是候选解释，应结合逐图预测而不能仅依据汇总指标判断因果。')
    r.heading('5.5 三张真实验证图像的同ID对照', 2)
    r.p('多实例密集样例仍绘制全部预测框，为减少文字遮挡，每类仅标注一次类别与分数；完整逐框分数保存在validation_predictions_and_truth.json，不改变模型输出或统计。')
    predictions = {int(x['image_id']): x for x in read_json(evaluation / 'validation_predictions_and_truth.json')}
    for role, example in metrics['examples'].items():
        iid = example['image_id']
        record = predictions[iid]
        role_zh = {'success': '相对成功', 'failure': '典型失败', 'complex': '多实例复杂'}[role]
        r.figure(evaluation / f'example_{role}_{iid}.png', f'{role_zh}样例 image_id={iid} 的原图 三任务真值与预测')
        missed = [CLASSES[i] for i, value in enumerate(record['class_targets']) if value and record['class_scores'][i] < .5]
        false = [CLASSES[i] for i, value in enumerate(record['class_targets']) if not value and record['class_scores'][i] >= .5]
        det = example['detection']
        r.p(f'image_id={iid}：分类漏报={missed or "无"}，误报={false or "无"}；检测阈值0.25下TP={det["TP"]}、FP={det["FP"]}、FN={det["FN"]}；该图前景mIoU={fmt(example["segmentation"]["miou"])}。图中框与掩膜均恢复到原图坐标。样例选择仅用于展示，不参与权重选择。')
        r.p('需区分低置信度造成的漏报和框定位未达IoU阈值；小目标下采样与目标拥挤可能影响检测，互斥像素输出及边界插值可能影响分割。这些解释仍属待验证假设，后续可用相同验证划分做分尺寸召回与边界误差对照。')
    r.heading('5.6 测试提交与性能边界', 2)
    submission = ROOT / 'delivery/predictions/export_manifest.json'
    if submission.exists():
        exported = read_json(submission)
        coverage = exported['coverage']
        r.p(f'导出清单记录处理{coverage["processed"]}张图，共{exported["backbone_forward_calls"]}次共享骨干前向；分类{coverage["classification_records"]}条、检测{coverage["detection_records"]}条、分割{coverage["segmentation_records"]}条预测。无检测图{len(coverage["images_without_detections"])}张，无分割前景图{len(coverage["images_without_segmentation"])}张。检测和分割无预测图可以省略，不构造虚假占位预测。')
        r.p('导出权重与本报告评估权重的SHA256' + ('一致。' if exported['checkpoint_sha256'] == metrics['checkpoint_sha256'] else '不一致，尚不能认定为同一最终模型提交，必须重新核对。'))
        r.table('实际官方格式检查与命名状态', ['任务', 'checker状态 / exit code', '检查文件类型'],
                [[task, f'{item["status"]} / {item["exit_code"]}',
                  '临时占位alias，仅内部格式测试' if item['checked_placeholder_alias'] else '真实指定成员前缀文件']
                 for task, item in exported['official_checkers'].items()], [1.2, 2.1, 2.9])
        r.p('正式提交命名状态：' + exported['submission_naming_status'] + '。清单及三个实际检查日志位于delivery/predictions/；占位alias即使格式通过，也不是已确认身份的正式提交文件。')
    else:
        r.p('当前报告构建时尚未发现delivery/predictions/export_manifest.json；测试导出与官方检查状态以FINAL_AUDIT.md为准，此处不宣称已经通过。')
    r.p('历史独立模型约0.9517分类mAP、0.954855检测mAP50、0.724035分割mIoU仅为用户提供的参考，初始化、任务结构及评估实现未必一致；这些值不是当前统一模型或隐藏测试的成绩，不能据此保证可达到的上限。')
    r.heading('六 总结与成员分工')
    r.p('项目完成了共享特征、联合优化、三任务独立评估和统一推理的工程路径。检测头从单中心格点方案改为带P2的多点FCOS，收益须由真实同划分结果检验；分类和分割需同时保持可接受表现。最终报告保留弱类和失败例，避免用格式通过替代模型效果。')
    r.p('主要局限包括数据规模较小、部分少数类验证样本有限、固定单划分存在抽样不确定性、缩小输入可能丢失细小目标、互斥分割不能表达跨类重叠、外轮廓JSON存在回填损失。本实验没有开展多随机种子置信区间或盲测真值验证，不能宣称普适性能或隐藏测试成绩。')
    r.table('成员资料与实际分工', ['信息项', '当前状态'], [
        ['组号与指定提交成员', '待用户确认，未从历史作业推断'],
        ['成员姓名 学号 专业年级', '待用户确认；封面保留原空栏'],
        ['课序号 主讲教师 组长手机号', '待用户确认；封面保留原空栏'],
        ['实际成员贡献', '待成员据实填写，不能用自动化执行代替贡献声明']], [2.4, 3.6])
    r.p('参考文献', 'ReportHeading2')
    for i, reference in enumerate(REFERENCES, 1):
        r.p(f'[{i}] {reference}')
    r.p('复现证据索引', 'ReportHeading2')
    r.p('数据审计artifacts/data_audit_20261126_v2.json；固定划分artifacts/split_manifest.json；环境artifacts/environment.json；各实验outputs/<run>/config.json、history.csv和best_metrics.json；独立评估metrics.json、逐图预测与真值、PR曲线及样例；平台app.py与src/inference.py；总验收delivery/FINAL_AUDIT.md。')
    docx_path = args.output / '项目设计报告_资料待确认.docx'
    report.save(docx_path)
    manifest = {'template_sha256': hashlib.sha256(args.template.read_bytes()).hexdigest(),
                'evaluation': str(evaluation), 'checkpoint_sha256': metrics['checkpoint_sha256'],
                'docx': str(docx_path.resolve()), 'fixed_cover_structure_preserved': True,
                'filled_known_fields': {'题目': PROJECT_TITLE},
                'missing_images': report.missing, 'metadata_confirmed': False,
                'status': 'PARTIAL_METADATA_PENDING' if not report.missing else 'PARTIAL_EVIDENCE_PENDING'}
    (args.output / 'report_build_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    if args.export_pdf:
        pdf_path = docx_path.with_suffix('.pdf')
        def ps_quote(value):
            return "'" + str(value).replace("'", "''") + "'"
        command = ("$word=New-Object -ComObject Word.Application; $word.Visible=$false; $word.DisplayAlerts=0; "
                   "try {$doc=$word.Documents.Open(" + ps_quote(docx_path.resolve()) + ");"
                   "$doc.Fields.Update() | Out-Null; foreach($toc in $doc.TablesOfContents){$toc.Update()};"
                   "$doc.Save(); $doc.ExportAsFixedFormat(" + ps_quote(pdf_path.resolve()) + ",17);$doc.Close(0)} finally {$word.Quit()}")
        subprocess.run(['powershell', '-NoProfile', '-Command', command], check=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'delivery/documents')
    parser.add_argument('--template', type=Path, default=ROOT / 'artifacts/teacher_sources/report_template.docx')
    parser.add_argument('--screenshots', '--platform-dir', type=Path, default=ROOT / 'delivery/platform')
    parser.add_argument('--comparison', type=Path, default=ROOT / 'artifacts/experiment_comparison/runs.json')
    parser.add_argument('--compare', type=Path, nargs='*', default=[])
    parser.add_argument('--export-pdf', action='store_true')
    build(parser.parse_args())
