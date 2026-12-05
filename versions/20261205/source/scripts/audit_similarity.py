"""Flag train/validation visual-neighbor risks without changing the frozen split."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    split_path = Path('artifacts/split_manifest.json')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    ann = json.loads(Path('data/train/annotations_classification.json').read_text(encoding='utf-8'))
    info = {int(im['id']): im for im in ann['images']}
    tiny, hashes, payloads = {}, {}, {}
    for iid in sorted(info):
        path = Path('data/train')/info[iid]['file_name']
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
        low = cv2.dct(small)[:8, :8].flatten()[1:]
        hashes[iid] = low > np.median(low)
        tiny[iid] = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        payloads[iid] = hashlib.sha256(path.read_bytes()).hexdigest()
    pairs = []
    for val in split['val_ids']:
        for train in split['train_ids']:
            distance = int(np.count_nonzero(hashes[val] != hashes[train]))
            if distance <= 10:
                a, b = tiny[val].ravel(), tiny[train].ravel()
                correlation = float(np.corrcoef(a, b)[0, 1]) if min(a.std(), b.std()) else None
                pairs.append({'train_id': train, 'val_id': val, 'phash_hamming_63': distance,
                              'thumbnail_gray_correlation': correlation,
                              'byte_identical': payloads[val] == payloads[train]})
    pairs.sort(key=lambda row: (row['phash_hamming_63'], -(row['thumbnail_gray_correlation'] or 0)))
    report = {'split_sha256': hashlib.sha256(split_path.read_bytes()).hexdigest(),
              'scope': 'Only 585 labeled course images; no test image access; no split or image changes.',
              'comparisons': len(split['train_ids'])*len(split['val_ids']),
              'method': '63-bit DCT perceptual hash; flag distance <=10. Thumbnail Pearson correlation is supplemental.',
              'cross_split_byte_identical': sum(payloads[a] == payloads[b] for a in split['train_ids'] for b in split['val_ids']),
              'flagged_pairs': pairs,
              'limitations': 'Low hash distance is a similarity flag, not proof of duplicate, common geographic source or leakage. Large distance does not exclude crops/rotations/neighboring tiles. Geographic provenance is unavailable.'}
    (args.output/'similarity.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if pairs:
        rows = []
        for pair in pairs[:16]:
            images = []
            for field in ['train_id', 'val_id']:
                iid = pair[field]
                image = cv2.imread(str(Path('data/train')/info[iid]['file_name']))
                image = cv2.resize(image, (256, 220))
                cv2.rectangle(image, (0, 0), (256, 28), (255, 255, 255), -1)
                cv2.putText(image, f'{field}={iid}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1)
                images.append(image)
            row = np.hstack(images)
            cv2.putText(row, f"d={pair['phash_hamming_63']}", (440, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
            rows.append(row)
        cv2.imwrite(str(args.output/'flagged_pairs.jpg'), np.vstack(rows))
    print(json.dumps({k: report[k] for k in ['comparisons', 'cross_split_byte_identical']}))
    print('Similarity flags:', len(pairs))


if __name__ == '__main__':
    main()
