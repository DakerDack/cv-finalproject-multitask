"""Local Gradio interface for one jointly trained three-task checkpoint."""
from __future__ import annotations

import argparse
import json
import uuid
import zipfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from src.data import CLASS_NAMES
from src.inference import JointPredictor, PALETTE, result_json


@lru_cache(maxsize=1)
def load_predictor(checkpoint, device):
    return JointPredictor(checkpoint, device)


def run_inference(image, device, threshold, checkpoint):
    try:
        if image is None:
            raise ValueError('请先上传一张 PNG 或 JPEG 图像。')
        path = Path(checkpoint).resolve()
        predictor = load_predictor(str(path), device)
        result = predictor.predict(image, det_threshold=threshold)
        rows = [[i + 1, name, round(float(result['scores'][i]), 4)]
                for i, name in enumerate(CLASS_NAMES)]
        det_rows = [[int(r[5]) + 1, CLASS_NAMES[int(r[5])], round(float(r[4]), 4),
                     *[round(float(v), 2) for v in r[:4]]] for r in result['detections']]
        download_root = Path('artifacts/platform_downloads').resolve()
        download_root.mkdir(parents=True, exist_ok=True)
        output = download_root / ('inference_' + uuid.uuid4().hex)
        output.mkdir()
        (output / 'results.json').write_text(
            json.dumps(result_json(result), ensure_ascii=False, indent=2, allow_nan=False),
            encoding='utf-8',
        )
        Image.fromarray(result['mask']).save(output / 'class_mask.png')
        Image.fromarray(result['detection_image']).save(output / 'detection.png')
        Image.fromarray(result['segmentation_image']).save(output / 'segmentation.png')
        archive = output / 'results.zip'
        with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED) as bundle:
            for name in ('results.json', 'class_mask.png', 'detection.png', 'segmentation.png'):
                bundle.write(output / name, name)
        status = (f'推理完成 · {result["device"]} · {result["elapsed_seconds"]:.3f} 秒 · '
                  f'{len(det_rows)} 个检测框 · 检测显示阈值 {threshold:.2f}')
        print(f'PLATFORM_INFERENCE checkpoint={path.name} {status}', flush=True)
        return rows, result['detection_image'], result['segmentation_image'], det_rows, str(archive), status
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return [], None, None, [], None, '显存不足，请切换 CPU 后重试。'
    except (ValueError, FileNotFoundError, RuntimeError, KeyError, OSError) as error:
        return [], None, None, [], None, f'未完成推理：{error}'


def build_app(checkpoint,display_threshold=.25):
    legend = '　'.join(
        f'<span style="display:inline-block;margin:3px 8px 3px 0">'
        f'<span style="color:#{r:02x}{g:02x}{b:02x}">■</span> {i} {name}</span>'
        for i, (name, (r, g, b)) in enumerate(zip(CLASS_NAMES, PALETTE[1:]), 1)
    )
    with gr.Blocks(title='多任务计算机视觉智能分析平台') as demo:
        gr.Markdown('# 多任务计算机视觉智能分析平台\n上传图像后点击统一推理，查看分类、目标检测和语义分割结果。')
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label='上传与预览', type='numpy', image_mode='RGB', sources=['upload'])
                with gr.Row():
                    device = gr.Radio(['auto', 'cpu', 'cuda'], value='auto', label='推理设备')
                    threshold = gr.Slider(0, 1, value=display_threshold, step=.01, label='检测显示阈值')
                button = gr.Button('统一推理', variant='primary')
                status = gr.Markdown('等待上传图像。')
                download = gr.File(label='下载结果与原图尺寸掩膜', interactive=False)
            with gr.Column(scale=1):
                classification = gr.Dataframe(headers=['类别ID', '类别', '分数'],
                    datatype=['number', 'str', 'number'], label='多标签分类 · 10类独立分数', interactive=False)
        with gr.Row():
            detection = gr.Image(label='目标检测 · 类别与置信度', interactive=False)
            segmentation = gr.Image(label='语义分割 · 原图叠加', interactive=False)
        gr.HTML(legend)
        with gr.Accordion('检测结果明细 · 原图像素坐标', open=False):
            det_table = gr.Dataframe(headers=['类别ID', '类别', '置信度', 'x1', 'y1', 'x2', 'y2'],
                                      interactive=False)
        button.click(lambda im, dev, th: run_inference(im, dev, th, checkpoint),
                     [image, device, threshold],
                     [classification, detection, segmentation, det_table, download, status],
                     concurrency_limit=1, api_name='predict')
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path,
                        default=Path(__file__).resolve().parent.parent/'weights/best_joint.pt')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', default=7860, type=int)
    parser.add_argument('--display-threshold',default=.25,type=float)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_file():
        parser.error(f'找不到共享模型权重：{args.checkpoint}。请将总包 weights 目录与源码目录并列，'
                     '或通过 --checkpoint 指定实际 best_joint.pt 文件。')
    torch.set_num_threads(4)
    if not 0<=args.display_threshold<=1:parser.error('--display-threshold must be in [0,1]')
    build_app(args.checkpoint,args.display_threshold).queue(max_size=4).launch(
        server_name=args.host, server_port=args.port, inbrowser=False, share=False,
    )


if __name__ == '__main__':
    main()
