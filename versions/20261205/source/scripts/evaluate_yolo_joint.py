"""Use the established independent native evaluator with the shared YOLO adapter."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from src.yolo_joint import decode_yolo
from src.yolo_postprocess import YOLOInferenceNet
from scripts import evaluate as native


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--data-root', type=Path, default=Path('data'))
    p.add_argument('--split-file', type=Path, default=Path('artifacts/split_manifest.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--device', default='auto')
    p.add_argument('--torch-threads', type=int, default=4)
    args = p.parse_args()
    config = torch.load(args.checkpoint, map_location='cpu', weights_only=False)['config']
    assert config['model_type'] == 'yolo_joint'
    # Only model construction/decoding differ. GT, metrics, PR, masks, examples,
    # polygon audit and single-forward assertions use the existing evaluator.
    native.UnifiedMultiTaskNet = lambda **kwargs: YOLOInferenceNet(config)
    native.decode_detections = decode_yolo
    native.evaluate(args)
    path = args.output/'metrics.json'
    metrics = json.loads(path.read_text(encoding='utf-8'))
    metrics['definitions']['detection'] = ('YOLO decoded anchors; original best class per anchor; '
        'confidence floor .001, class-aware NMS .6, max_det 300; no FCOS per-level top-k; '
        'native-coordinate IoU >= .5, score-descending one-to-one same-image/class matching, '
        '101-recall-point AP; supplementary threshold .25')
    metrics['inference_configuration'] = {k: config.get(k, 0.) for k in
        ['detection_image_prior_alpha', 'segmentation_image_prior_gamma', 'segmentation_background_bias',
         'classification_detection_logit_mix_beta']}
    metrics['definitions']['classification_readout'] = ('Independent jointly trained MIL image-head logits; '
        'optional fixed beta mixes same-forward detector maximum class logits. '
        'Segmentation prior always uses the unmixed original MIL probability.')
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
