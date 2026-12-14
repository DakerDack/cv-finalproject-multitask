"""Full shared YOLO/classification/segmentation joint training on course data only."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
import zipfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from torch.utils.data import DataLoader
from src.data import (UnifiedDataset, collate, read_annotations, native_detection_target,
                      rasterize_multilabel_native, restore_mask)
from src.metrics import classification_ap, detection_ap50, SegmentationConfusion
from src.yolo_joint import YOLOJointNet, YOLOJointLoss, decode_yolo
from scripts.train import json_safe
from scripts.train_research import RotationDataset, train_epoch


@torch.inference_mode()
def validate(net, loader, criterion, device):
    net.eval(); labels = []; scores = []; predictions = {}; truth = {}
    segmentation = SegmentationConfusion(); sums = {}; count = 0
    annotations, images = read_annotations('data', 'train')
    regions = {i: [] for i in loader.dataset.ids}
    for region in annotations['segmentation']['annotations']:
        if region['image_id'] in regions:
            regions[region['image_id']].append(region)
    for batch in loader:
        result = net(batch['images'].to(device))
        loss, parts = criterion(result, batch)
        n = len(batch['targets']); count += n
        for key, value in {'loss': loss, **parts}.items():
            sums[key] = sums.get(key, 0.)+float(value)*n
        labels.extend(batch['class_targets'].numpy())
        scores.extend(result['classification'].sigmoid().cpu().numpy())
        metas = [t['metadata'] for t in batch['targets']]
        decoded = decode_yolo(result['detection'], metas)
        masks = result['segmentation'].argmax(1).cpu().numpy().astype(np.uint8)
        for i, target in enumerate(batch['targets']):
            iid = target['image_id']; predictions[iid] = decoded[i]
            truth[iid] = native_detection_target(loader.dataset.boxes[iid])
            native = restore_mask(masks[i], metas[i])
            segmentation.add(native, rasterize_multilabel_native(images[iid], regions[iid]))
    class_ap, class_mean = classification_ap(labels, scores)
    det_ap, det_mean, gt = detection_ap50(predictions, truth)
    seg = segmentation.report()
    return {'classification_map': class_mean, 'detection_map50': det_mean, 'segmentation_miou': seg['miou'],
            'class_AP': class_ap, 'detection_AP50': det_ap, 'detection_gt_count': gt,
            'segmentation': seg, 'validation_losses': {k: v/count for k, v in sums.items()},
            'detection_conf_threshold': .001}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', type=Path, required=True)
    args = p.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    out = Path('outputs')/cfg['run_name']; out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    random.seed(cfg['seed']); np.random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    split_path = Path('artifacts/split_manifest.json')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    source_split = json.loads(Path(cfg['source_split']).read_text(encoding='utf-8'))
    assert len(split['train_ids']) == 468 and len(split['val_ids']) == 117
    assert set(split['train_ids']).isdisjoint(split['val_ids'])
    assert set(split['train_ids']) == set(source_split['train_ids']) and set(split['val_ids']) == set(source_split['val_ids'])
    device = torch.device('cuda:0')
    net = YOLOJointNet(init_detector=cfg['init_detector']).to(device)
    initial_encoder = {k: v.detach().cpu().clone() for k, v in net.encoder.state_dict().items()}
    groups = [[], [], [], []]
    for name, parameter in net.named_parameters():
        if parameter.requires_grad:
            group = (1 if name.startswith('encoder.model.23.') else
                     (0 if name.startswith('encoder.') else (2 if name.startswith('class_head.') else 3)))
            groups[group].append(parameter)
    assert len({id(p) for g in groups for p in g}) == sum(p.requires_grad for p in net.parameters())
    rates = [cfg['backbone_lr'], cfg['detector_lr'], cfg['classifier_lr'], cfg['head_lr']]
    opt = torch.optim.AdamW([{'params': g, 'lr': rate} for g, rate in zip(groups, rates)], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: .03+.97*(1+math.cos(math.pi*ep/cfg['epochs']))/2)
    scaler = torch.amp.GradScaler('cuda')
    criterion = YOLOJointLoss(net, cfg['weights'])
    base = UnifiedDataset('data', ids=split['train_ids'], imgsz=cfg['imgsz'], augment=True)
    train_data = RotationDataset(base) if cfg['rotation90'] else base
    train_loader = DataLoader(train_data, batch_size=cfg['batch_size'], shuffle=True, num_workers=0, pin_memory=True, collate_fn=collate)
    val_loader = DataLoader(UnifiedDataset('data', ids=split['val_ids'], imgsz=cfg['imgsz']),
                            batch_size=cfg['batch_size'], shuffle=False, num_workers=0, collate_fn=collate)
    import ultralytics
    config = {**cfg, 'model_type': 'yolo_joint', 'architecture': 'SharedYOLO11s_3Task_Joint',
              'yolo_architecture': net.architecture, 'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
              'parameters': sum(p.numel() for p in net.parameters()),
              'cls_weight': cfg['weights'][0], 'det_weight': cfg['weights'][1], 'seg_weight': cfg['weights'][2],
              'initial_checkpoint_sha256': hashlib.sha256(Path(cfg['init_detector']).read_bytes()).hexdigest(),
              'source_split_sha256': hashlib.sha256(Path(cfg['source_split']).read_bytes()).hexdigest(),
              'pretrained_source': 'Existing course YOLO11s detector trained on identical 468 IDs; historical COCO initialization. Independent MIL classification towers copy detector class towers; segmentation head random. No new datasets or weight downloads.',
              'classifier_type': 'independent_multiscale_spatial_towers_global_max_MIL',
              'learning_rates': {'shared': rates[0], 'detection_head': rates[1], 'classification_head': rates[2], 'new_segmentation_head': rates[3]},
              'parameter_groups': [sum(p.numel() for p in g) for g in groups],
              'detector_internal_gains': {'box': 7.5, 'cls': .5, 'dfl': 1.5},
              'detector_class_weights': None if criterion.detector_loss.class_weights is None else criterion.detector_loss.class_weights.detach().cpu().flatten().tolist(),
              'runtime': {'torch': torch.__version__, 'cuda': torch.version.cuda, 'ultralytics': ultralytics.__version__,
                          'gpu': torch.cuda.get_device_name(), 'python': sys.version, 'numpy': np.__version__,
                          'torch_threads': torch.get_num_threads(), 'deterministic_algorithms': torch.are_deterministic_algorithms_enabled()},
              'command': [sys.executable, *sys.argv]}
    (out/'config.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    with zipfile.ZipFile(out/'source.zip', 'x') as z:
        for folder in ['src', 'scripts', 'tests']:
            for path in Path(folder).glob('*.py'):
                z.write(path, path)
        z.write(args.config, 'research_job.json'); z.write(split_path, split_path)
    (out/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')
    print(json.dumps(config, ensure_ascii=False), flush=True)
    best = -float('inf'); rows = []
    for epoch in range(1, cfg['epochs']+1):
        tic = time.perf_counter()
        stats = train_epoch(net, train_loader, criterion, opt, scaler, device, ema=None)
        metrics = validate(net, val_loader, criterion, device)
        with (out/'metrics_by_epoch.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(json_safe({'epoch': epoch, **metrics}), ensure_ascii=False)+'\n')
        score = float(np.mean([metrics[k] for k in ['classification_map', 'detection_map50', 'segmentation_miou']]))
        row = {'epoch': epoch, 'lr': opt.param_groups[0]['lr'], 'lr_new_heads': opt.param_groups[3]['lr'],
               **{'train_'+k: float(v) for k, v in stats.items()},
               **{'val_'+k: float(v) for k, v in metrics['validation_losses'].items()},
               'val_cls_mAP': metrics['classification_map'], 'val_det_mAP50': metrics['detection_map50'],
               'val_seg_mIoU': metrics['segmentation_miou'], 'val_mean_score': score,
               'elapsed_seconds': time.perf_counter()-tic, 'peak_gpu_mb': torch.cuda.max_memory_allocated()/2**20}
        rows.append(row)
        with (out/'history.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader(); writer.writerows(rows)
        if score > best:
            best = score
            torch.save({'model': net.state_dict(), 'config': config, 'best_epoch': epoch, 'validation': metrics}, out/'best_joint.pt')
            (out/'best_metrics.json').write_text(json.dumps(json_safe(metrics), ensure_ascii=False, indent=2), encoding='utf-8')
        # Preserve the Pareto candidates as well as the mean-selected one.
        candidates = out/'checkpoints'; candidates.mkdir(exist_ok=True)
        dominated = any(all(old[k] >= row[k] for k in ['val_cls_mAP', 'val_det_mAP50', 'val_seg_mIoU']) and
                        any(old[k] > row[k] for k in ['val_cls_mAP', 'val_det_mAP50', 'val_seg_mIoU']) for old in rows[:-1])
        if not dominated:
            torch.save({'model': net.state_dict(), 'config': config, 'best_epoch': epoch, 'validation': metrics}, candidates/f'epoch_{epoch:03d}.pt')
        scheduler.step()
        torch.save({'model': net.state_dict(), 'config': config, 'epoch': epoch, 'validation': metrics,
                    'optimizer': opt.state_dict(), 'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                    'rng_state': {'python': random.getstate(), 'numpy': np.random.get_state(),
                                  'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}}, out/'last_joint.pt')
        if epoch == 1:
            assert not torch.equal(net.encoder.model[0].conv.weight.detach().cpu(), initial_encoder['model.0.conv.weight'])
            (out/'shared_update_verified.json').write_text(json.dumps({'shared_stem_changed_after_full_epoch': True,
                'all_three_losses_positive_weight': cfg['weights'], 'no_frozen_backbone_warmup': True}), encoding='utf-8')
            del initial_encoder
        print(f"Epoch {epoch}/{cfg['epochs']} cls={row['val_cls_mAP']:.6f} det={row['val_det_mAP50']:.6f} seg={row['val_seg_mIoU']:.6f} best_mean={best:.6f}", flush=True)
    print('Finished', out, flush=True)


if __name__ == '__main__':
    main()
