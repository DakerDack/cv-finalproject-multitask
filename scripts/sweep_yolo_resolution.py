"""Evaluate a registered finite set of input sizes without changing model tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import torch


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--sizes', type=int, nargs='+', default=[512, 640, 768, 896, 1024])
    args = p.parse_args()
    assert len(set(args.sizes)) == len(args.sizes) and all(s in [512, 640, 768, 896, 1024] for s in args.sizes)
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert checkpoint['config']['model_type'] == 'yolo_joint'
    state = {'status': 'RUNNING', 'source': str(args.checkpoint.resolve()),
             'source_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
             'source_epoch': checkpoint.get('best_epoch', checkpoint.get('epoch')),
             'training_imgsz': checkpoint['config']['imgsz'], 'results': [],
             'limitations': 'Fixed weights, already-used 117-image development validation. Input size is an inference choice, not new training or independent test performance.'}
    for size in args.sizes:
        folder = args.output/str(size); folder.mkdir()
        derived = {'model': checkpoint['model'], 'best_epoch': state['source_epoch'],
                   'config': {**checkpoint['config'], 'training_imgsz': state['training_imgsz'], 'imgsz': size,
                              'detection_image_prior_alpha': 0., 'segmentation_image_prior_gamma': 0.,
                              'segmentation_background_bias': 0.},
                   'inference_derivation': {'source_sha256': state['source_sha256'], 'changed_model_tensors': 0}}
        path = folder/'inference.pt'; torch.save(derived, path)
        reloaded = torch.load(path, map_location='cpu', weights_only=False)
        assert reloaded['model'].keys() == checkpoint['model'].keys()
        assert all(torch.equal(v, reloaded['model'][k]) for k, v in checkpoint['model'].items())
        del reloaded
        cmd = [sys.executable, '-u', 'scripts/evaluate_yolo_joint.py', '--checkpoint', str(path),
               '--output', str(folder/'evaluation'), '--device', 'cpu', '--batch-size', '1']
        state['current_size'] = size; write(args.output/'execution.json', state)
        started = time.perf_counter()
        with (folder/'evaluation.log').open('x', encoding='utf-8') as log:
            log.write(json.dumps(cmd)+'\n'); log.flush()
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        row = {'imgsz': size, 'exit_code': result.returncode, 'elapsed_seconds': time.perf_counter()-started,
               'changed_model_tensors': 0, 'derived_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        state['results'].append(row)
        if result.returncode:
            state['status'] = 'FAILED'; write(args.output/'execution.json', state)
            raise RuntimeError(f'Retained failed evaluation at size {size}')
        row['metrics'] = json.loads((folder/'evaluation/metrics.json').read_text(encoding='utf-8'))
        write(args.output/'execution.json', state)
        print('FINISHED', size, {k: row['metrics'][k] for k in
              ['classification_map', 'detection_map50', 'segmentation_miou']}, flush=True)
    state['status'] = 'COMPLETE'; state.pop('current_size', None)
    write(args.output/'execution.json', state)


if __name__ == '__main__':
    main()
