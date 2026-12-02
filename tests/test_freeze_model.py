"""Synthetic protocol fixtures only; no model training, dataset or performance test."""
from argparse import Namespace
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.freeze_model import freeze, sha256

ROOT = Path(__file__).resolve().parents[1]


def main():
    folder = ROOT/'artifacts/tests'/('SYNTHETIC_FREEZE_UNIT_TEST_'+uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    assert folder.resolve().is_relative_to((ROOT/'artifacts/tests').resolve())
    try:
        training, evaluation = folder/'training', folder/'evaluation'
        training.mkdir()
        evaluation.mkdir()
        source = training/'synthetic_tensor_checkpoint.pt'
        state = {'float_parameter': torch.tensor([[1., -2.], [3., 4.]]),
                 'integer_buffer': torch.tensor(7, dtype=torch.int64)}
        torch.save({'model': state, 'config': {'split_sha256': 'a'*64,
                    'run_name': 'SYNTHETIC_UNIT_TEST'}, 'best_epoch': 1}, source)
        (training/'history.csv').write_text('UNIT_TEST_FIXTURE_ONLY\n', encoding='utf-8')
        original_hash = sha256(source)
        common = {'checkpoint_sha256': original_hash, 'validation_images': 117,
                  'test_data_used': False}  # Protocol shape only; no validation data/results.
        fixtures = {'metrics.json': {**common, 'split_sha256': 'a'*64,
                                     'classification_map': .4, 'detection_map50': .3, 'segmentation_miou': .2},
                    'classification_calibration.json': {**common, 'selected_temperature': 2.,
                       'selection': {'temperature': 2., 'classification_map': .4, 'rounded_3dp_map': .4}},
                    'threshold_selection.json': {**common, 'export_threshold': .05, 'display_threshold': .6}}
        for name, value in fixtures.items():
            (evaluation/name).write_text(json.dumps(value), encoding='utf-8')
        args = Namespace(checkpoint=source, evaluation=evaluation,
                         output_dir=folder/'derived', manifest=folder/'synthetic_manifest.json')
        freeze(args)
        result = json.loads(args.manifest.read_text(encoding='utf-8'))
        saved = torch.load(args.output_dir/'best_joint.pt', map_location='cpu', weights_only=False)
        assert sha256(source) == original_hash
        assert all(torch.equal(saved['model'][name], tensor) for name, tensor in state.items())
        assert saved['config']['classification_temperature'] == result['classification_temperature'] == 2.
        assert result['sha256'] == sha256(args.output_dir/'best_joint.pt')
        assert result['derived_checkpoint_requires_independent_evaluation'] is True
        assert 'classification_temperature' not in torch.load(source, weights_only=False)['config']
        identity = json.loads((args.output_dir/'weights_identity.json').read_text(encoding='utf-8'))
        assert identity['tensor_count'] == 2 and identity['changed_weights'] == 0
        try:
            freeze(args)
        except FileExistsError:
            pass
        else:
            raise AssertionError('Existing derived output was overwritten')
        broken = {**fixtures['metrics.json'], 'checkpoint_sha256': '0'*64}
        (evaluation/'metrics.json').write_text(json.dumps(broken), encoding='utf-8')
        bad_args = Namespace(checkpoint=source, evaluation=evaluation,
                             output_dir=folder/'rejected', manifest=folder/'rejected_manifest.json')
        try:
            freeze(bad_args)
        except AssertionError as error:
            assert 'checkpoint mismatch' in str(error)
        else:
            raise AssertionError('Mismatched evidence SHA accepted')
        assert not bad_args.output_dir.exists() and not bad_args.manifest.exists()
        assert sha256(source) == original_hash
    finally:
        # Only this test's verified fresh UUID directory is removed, in Python.
        assert folder.resolve().is_relative_to((ROOT/'artifacts/tests').resolve())
        for path in sorted(folder.rglob('*'), key=lambda p: len(p.parts), reverse=True):
            path.rmdir() if path.is_dir() else path.unlink()
        folder.rmdir()
    message = ('PASS UNIT_TEST ONLY: source SHA unchanged; float/int tensors identical; T2 metadata and actual manifest SHA correct; '
               'existing output and mismatched evidence SHA rejected; no dataset/test access.\n')
    print(message, end='')
    with (ROOT/'artifacts/freeze_model_unit_test.log').open('a', encoding='utf-8') as stream:
        stream.write(message)


if __name__ == '__main__':
    main()
