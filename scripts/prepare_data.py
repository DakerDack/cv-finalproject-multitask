"""Unpack the course's *nested* data zip without overwriting existing data."""
import argparse
import io
import json
from pathlib import Path
import zipfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import check_data,build_id_split


def extract_safe(z:zipfile.ZipFile, destination:Path, *, strip_train=False):
    for item in z.infolist():
        if item.is_dir():continue
        name=Path(item.filename)
        if name.is_absolute() or '..' in name.parts:raise ValueError('Unsafe path '+str(name))
        rel=name
        # train.zip includes train/, test.zip includes images/ and JSON directly.
        target=destination/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.read_bytes()!=z.read(item):
                raise FileExistsError(f'Existing path differs: {target}. Not overwritten.')
            continue
        target.write_bytes(z.read(item))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--bundle',required=True,help='老师的 数据和测试脚本.zip')
    p.add_argument('--data-root',default='data')
    p.add_argument('--split-file',default='artifacts/split_manifest.json')
    p.add_argument('--previous-split',default=None,help='Optional split_manifest.json from Experiment 5 for exact baseline comparability')
    args=p.parse_args()
    root=Path(args.data_root).resolve();root.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.bundle) as outer:
        paths=[s for s in outer.namelist() if s.endswith('/train.zip') or s.endswith('/test.zip')]
        if len(paths)!=2:raise ValueError('Expected nested train.zip and test.zip')
        for name in paths:
            with zipfile.ZipFile(io.BytesIO(outer.read(name))) as inner:
                extract_safe(inner,root if name.endswith('train.zip') else root/'test')
    train,train_images,test,test_images=check_data(root)
    print('Data checked:',len(train_images),'training +',len(test_images),'test images')
    print('Classification labels:',len(train['classification']['image_labels']))
    print('Detection boxes:',len(train['detection']['annotations']))
    print('Segmentation regions:',len(train['segmentation']['annotations']))
    split_file=Path(args.split_file);split_file.parent.mkdir(parents=True,exist_ok=True)
    if args.previous_split:
        previous=json.loads(Path(args.previous_split).read_text(encoding='utf-8-sig'))
        tr=set(int(i) for i in previous['train_ids']);va=set(int(i) for i in previous['val_ids'])
        assert tr.isdisjoint(va) and tr|va==set(train_images)
        split_file.write_text(json.dumps(previous,indent=2,ensure_ascii=False),encoding='utf-8')
        split=previous
    else:
        split=build_id_split(root,split_file,seed=42)
    print('TRAIN/VAL:',len(split['train_ids']),len(split['val_ids']))
    print('Saved split:',split_file.resolve())

if __name__=='__main__':main()
