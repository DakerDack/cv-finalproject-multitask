"""Freeze one fully trained shared model after all registered research closes."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import torch

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'research/20261205'
KEYS = ['classification_map', 'detection_map50', 'segmentation_miou']
FIXED = {'classification_detection_logit_mix_beta': .75, 'detection_image_prior_alpha': 0.,
         'segmentation_background_bias': 1., 'segmentation_image_prior_gamma': 1.,
         'classification_temperature': 1.}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--training-source', type=Path, required=True)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--selection-evidence', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    args = p.parse_args()
    scope=read(BASE/'user_scope_stop_execution.json')
    assert scope['status']=='COMPLETE_USER_SCOPE_CLOSED' and scope['no_further_training'] is True
    # User cancelled pending work; never pretend the original plan completed.
    receipts = {}
    for group in ['serial_queue', 'confirmed_evaluations_v2', 'confirmed_last_evaluations_v2', 'fusion_evaluations',
                  'frontier_final']:
        path = BASE/group/'execution.json'; receipt = read(path)
        allowed={'serial_queue':['CLOSED_USER_SCOPE'],
                 'confirmed_evaluations_v2':['COMPLETE_AVAILABLE_RUNS_USER_CLOSED'],
                 'confirmed_last_evaluations_v2':['COMPLETE_AVAILABLE_RUNS_USER_CLOSED']}.get(group,['COMPLETE'])
        assert receipt['status'] in allowed, f'Finish actual available evidence {group} before freezing'
        receipts[group] = {'path': str(path), 'sha256': sha(path), 'status': receipt['status']}
    for group in ['photometric_gate_v2', 'segmentation_balance_gate']:
        path = BASE/group/'execution.json'; receipt = read(path)
        assert receipt['status']=='CANCELLED_BY_USER_BEFORE_TRAINING' and receipt['training_runs_started']==0
        receipts[group] = {'path': str(path), 'sha256': sha(path), 'status': receipt['status']}
    assert sha(ROOT/'artifacts/final_model/best_joint.pt') == 'b42575ca1cd0bb52c70ff9d40c1a74160b0646f49355972d5f3f09f141069245'
    assert args.selection_evidence.is_file() and args.selection_evidence.stat().st_size > 100
    assert not args.output_dir.exists() and not args.manifest.exists(), 'Versioned new output paths required'
    torch.set_num_threads(2)
    candidate = torch.load(args.candidate, map_location='cpu', weights_only=False)
    source = torch.load(args.training_source, map_location='cpu', weights_only=False)
    config = candidate['config']; source_cfg = source['config']
    assert config['model_type'] == source_cfg['model_type'] == 'yolo_joint'
    assert config['yolo_architecture'] == source_cfg['yolo_architecture']
    assert candidate['model'].keys() == source['model'].keys()
    assert all(torch.equal(v, source['model'][k]) for k, v in candidate['model'].items()), 'Inference metadata may change; tensors may not'
    assert all(v.isfinite().all() for v in candidate['model'].values()), 'Final state must be finite'
    assert all(float(config.get(k, 1. if k == 'classification_temperature' else 0.)) == value for k, value in FIXED.items())
    assert config['imgsz'] == 640 and min(source_cfg['weights']) > 0
    epoch = int(source.get('best_epoch', source.get('epoch')))
    assert int(candidate.get('best_epoch', candidate.get('epoch'))) == epoch
    run = ROOT/'outputs'/source_cfg['run_name']
    with (run/'history.csv').open(encoding='utf-8-sig') as f:
        history = list(csv.DictReader(f))
    assert [int(r['epoch']) for r in history] == list(range(1, source_cfg['epochs']+1))
    assert source_cfg['epochs'] == 60 and 1 <= epoch <= len(history)
    update = read(run/'shared_update_verified.json')
    assert update['shared_stem_changed_after_full_epoch'] is True and update['no_frozen_backbone_warmup'] is True
    split_sha = sha(ROOT/'artifacts/split_manifest.json')
    assert config['split_sha256'] == source_cfg['split_sha256'] == split_sha
    metrics = read(args.evaluation/'metrics.json')
    assert metrics['checkpoint_sha256'] == sha(args.candidate)
    assert metrics['validation_images'] == metrics['backbone_forward_calls'] == 117
    assert metrics['test_data_used'] in [False, 0] and metrics['split_sha256'] == split_sha
    assert all(float(metrics[k]) >= float(read(ROOT/'artifacts/final_model.json')['validation_metrics'][k]) for k in KEYS)
    assert metrics['config']['yolo_architecture'] == config['yolo_architecture']
    args.output_dir.mkdir(parents=True, exist_ok=False)
    target = args.output_dir/'best_joint.pt'
    provenance = {'training_source': str(args.training_source.resolve()), 'training_source_sha256': sha(args.training_source),
                  'inference_candidate': str(args.candidate.resolve()), 'inference_candidate_sha256': sha(args.candidate),
                  'selected_epoch': epoch, 'completed_training_epochs': len(history), 'model_tensors_changed': 0,
                  'all_state_tensors_finite': True, 'registered_studies': receipts}
    torch.save({'model': candidate['model'], 'config': config, 'best_epoch': epoch,
                'validation': source['validation'], 'freeze_provenance': provenance}, target)
    reloaded = torch.load(target, map_location='cpu', weights_only=False)
    assert all(torch.equal(v, reloaded['model'][k]) for k, v in source['model'].items())
    for name in ['history.csv', 'config.json', 'shared_update_verified.json', 'pip_freeze.txt']:
        shutil.copyfile(run/name, args.output_dir/name)
    shutil.copyfile(args.selection_evidence, args.output_dir/'MODEL_SELECTION.md')
    (args.output_dir/'weights_identity.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')
    manifest = {'checkpoint': str(target.resolve()), 'sha256': sha(target),
                'frozen_at': datetime.now(timezone.utc).isoformat(), 'source_run': source_cfg['run_name'],
                'source_epoch': epoch, 'training_epochs_completed': len(history),
                **FIXED, 'det_threshold': .001, 'display_threshold': .25,
                'split_sha256': split_sha, 'validation_images': 117,
                'validation_metrics': {k: metrics[k] for k in KEYS},
                'selection_evidence': str(args.selection_evidence.resolve()), 'test_used_for_selection': False,
                'no_further_model_or_parameter_tuning_after_test_export': True,
                'final_archive_requires_fresh_evaluation': True,
                'identity_evidence': str((args.output_dir/'weights_identity.json').resolve())}
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
