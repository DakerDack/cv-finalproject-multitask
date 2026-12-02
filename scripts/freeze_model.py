"""Derive a final metadata checkpoint from training-only weights and validation evidence.

Requires raw metrics, classification_calibration.json and threshold_selection.json
for the SAME training checkpoint. No inference, training, or test data access.
The derived checkpoint still requires its own complete independent evaluation.
"""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import torch


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(args):
    out, manifest = args.output_dir.resolve(), args.manifest.resolve()
    if out.exists() or manifest.exists():
        raise FileExistsError('Output directory and manifest must both be new; existing artifacts are preserved')
    source_hash = sha256(args.checkpoint)
    evidence = {}
    for key, name in [('raw', 'metrics.json'), ('temperature', 'classification_calibration.json'),
                      ('thresholds', 'threshold_selection.json')]:
        path = args.evaluation/name
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        assert value['checkpoint_sha256'] == source_hash, f'{name}: checkpoint mismatch'
        assert value['validation_images'] == 117 and value.get('test_data_used') is False, name
        evidence[key] = value
    raw, calibration, thresholds = (evidence[key] for key in ('raw', 'temperature', 'thresholds'))
    temperature = float(calibration['selected_temperature'])
    assert math.isfinite(temperature) and temperature > 0
    assert temperature == float(calibration['selection']['temperature'])
    assert all(0 <= float(thresholds[key]) <= 1 for key in ('export_threshold', 'display_threshold'))
    source = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert source['config']['split_sha256'] == raw['split_sha256'], 'Training/evaluation split mismatch'
    history = args.checkpoint.parent/'history.csv'
    if not history.is_file():
        raise FileNotFoundError(f'Training history missing: {history}')
    assert sha256(args.checkpoint) == source_hash, 'Source checkpoint changed while being read'
    config = {**source['config'], 'classification_temperature': temperature}
    out.mkdir(parents=True, exist_ok=False)
    target = out/'best_joint.pt'
    torch.save({**source, 'config': config}, target)
    saved = torch.load(target, map_location='cpu', weights_only=False)
    assert saved['model'].keys() == source['model'].keys()
    changed = [name for name in source['model'] if not torch.equal(saved['model'][name], source['model'][name])]
    assert not changed, f'State tensors changed: {changed}'
    target_hash = sha256(target)
    identity = {'all_state_tensors_identical_to_trained_joint_source': True, 'changed_weights': 0,
                'tensor_count': len(source['model']), 'source': str(args.checkpoint.resolve()),
                'source_sha256': source_hash, 'final_checkpoint_sha256': target_hash,
                'classification_temperature': temperature}
    (out/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    (out/'weights_identity.json').write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding='utf-8')
    shutil.copyfile(history, out/'history.csv')
    for name in ('metrics.json', 'classification_calibration.json', 'threshold_selection.json'):
        shutil.copyfile(args.evaluation/name, out/('source_'+name))
    result = {'checkpoint': str(target), 'sha256': target_hash,
              'frozen_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
              'source_checkpoint': str(args.checkpoint.resolve()), 'source_sha256': source_hash,
              'source_run': source['config']['run_name'], 'source_epoch': source.get('best_epoch', source.get('epoch')),
              'classification_temperature': temperature, 'det_threshold': thresholds['export_threshold'],
              'display_threshold': thresholds['display_threshold'], 'split_sha256': raw['split_sha256'],
              'validation_images': 117, 'raw_validation_metrics': {key: raw[key] for key in
                  ('classification_map', 'detection_map50', 'segmentation_miou')},
              'temperature_selected_classification_map': calibration['selection']['classification_map'],
              'temperature_selected_3dp_classification_map': calibration['selection']['rounded_3dp_map'],
              'test_used_for_selection': False, 'no_further_model_or_parameter_tuning_after_test_export': True,
              'derived_checkpoint_requires_independent_evaluation': True,
              'note': 'Only classification temperature metadata changed; perform full evaluate.py on this new checkpoint before test export.'}
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps({'manifest': str(manifest), 'sha256': target_hash, 'changed_weights': 0,
                      'next_required_step': 'Full independent evaluate.py on derived checkpoint'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Completed training best_joint.pt')
    parser.add_argument('--evaluation', type=Path, required=True, help='Raw 117-image evidence directory for that checkpoint')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    freeze(parser.parse_args())
