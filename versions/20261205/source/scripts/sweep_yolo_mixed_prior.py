"""One registered interaction: mixed image evidence supplies segmentation prior."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.yolo_joint import YOLOJointNet
from src.yolo_postprocess import calibrate_outputs
from scripts import sweep_yolo_decisions as sweep


class MixedImageReadout(YOLOJointNet):
    def forward(self, images):
        return calibrate_outputs(super().forward(images), class_mix=.75)


if __name__ == '__main__':
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--output', type=Path, required=True)
    args, _ = p.parse_known_args()
    sweep.YOLOJointNet = MixedImageReadout
    sweep.main()
    path = args.output/'results.json'
    result = json.loads(path.read_text(encoding='utf-8'))
    result.update(classification_detection_logit_mix_beta=.75,
                  segmentation_prior_source='mixed_same_forward_logits',
                  protocol='research/20261205/SEGMENTATION_PRIOR_SOURCE_PROTOCOL.md',
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    base = json.loads(Path('research/20261205/pareto37_fixed_candidate/evaluation/metrics.json').read_text(encoding='utf-8'))
    candidate = next(row for row in result['results'] if row['gamma'] == 1.)
    keys = ['classification_map', 'detection_map50', 'segmentation_miou']
    delta = {k: candidate[k]-base[k] for k in keys}
    result.update(gamma1_minus_raw_prior=delta,
                  continuation_gate_passed=delta['segmentation_miou'] >= .001 and all(delta[k] >= -1e-12 for k in keys[:2]))
    path.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('FIXED_GAMMA1_SOURCE_GATE', result['continuation_gate_passed'], delta)
