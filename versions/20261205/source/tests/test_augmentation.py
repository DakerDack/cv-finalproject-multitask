"""Check that both training flips transform images, masks and boxes together."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.data import UnifiedDataset

def main():
    base=UnifiedDataset('data',imgsz=128)
    aug=UnifiedDataset('data',imgsz=128,augment=True)
    a=base[0]
    for values,axes in [([.1,.9],[-1]),([.9,.1],[-2]),([.1,.1],[-2,-1])]:
        with patch('numpy.random.random',side_effect=values):b=aug[0]
        assert torch.equal(b['image'],torch.flip(a['image'],axes))
        assert torch.equal(b['mask'],torch.flip(a['mask'],axes))
        expected=a['boxes'].clone()
        if -1 in axes:expected[:,[0,2]]=128-expected[:,[2,0]]
        if -2 in axes:expected[:,[1,3]]=128-expected[:,[3,1]]
        assert torch.equal(b['boxes'],expected)
        assert torch.equal(b['cls'],a['cls'])
    print('PASS synchronized horizontal/vertical/both image-mask-box flips')

if __name__=='__main__':main()
