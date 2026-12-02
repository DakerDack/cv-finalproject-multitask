"""Measure local latency of one joint checkpoint on one real validation image.

This is a latency measurement, not an accuracy experiment or a hidden test score.
"""
import argparse,json,statistics,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import torch
from src.inference import JointPredictor

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--image',type=Path,required=True)
    p.add_argument('--device',default='auto')
    p.add_argument('--repeats',type=int,default=10)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.repeats<1:raise ValueError('--repeats must be positive')
    torch.set_num_threads(4)
    bgr=cv2.imread(str(args.image))
    if bgr is None:raise ValueError('Real input image is missing or unreadable')
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    predictor=JointPredictor(args.checkpoint,args.device)
    calls=[0]
    def count(module,inputs,outputs):calls[0]+=1
    hook=predictor.model.backbone.register_forward_hook(count)
    for _ in range(3):predictor.predict(rgb)
    if predictor.device.type=='cuda':torch.cuda.reset_peak_memory_stats()
    pipeline=[];network=[]
    for _ in range(args.repeats):
        tic=time.perf_counter();r=predictor.predict(rgb);pipeline.append(time.perf_counter()-tic)
        network.append(r['elapsed_seconds'])
        assert r['mask'].shape==rgb.shape[:2]
    hook.remove()
    assert calls[0]==3+args.repeats
    def summary(values):return {'median_seconds':statistics.median(values),'min_seconds':min(values),'max_seconds':max(values),'samples':values}
    report={'checkpoint':str(args.checkpoint.resolve()),'real_validation_image':str(args.image.resolve()),
            'device':str(predictor.device),'input_size':predictor.imgsz,'warmup':3,'measured_repeats':args.repeats,
            'one_backbone_call_per_prediction':True,'parameters':sum(x.numel() for x in predictor.model.parameters()),
            'checkpoint_bytes':args.checkpoint.stat().st_size,'torch_threads':torch.get_num_threads(),
            'network_and_decoding':summary(network),'full_pipeline_including_render':summary(pipeline),
            'peak_allocated_cuda_mb':torch.cuda.max_memory_allocated()/2**20 if predictor.device.type=='cuda' else None,
            'limitations':'Single validation image, local warm latency under current laptop power/thermal state; no independent-model speed comparison or accuracy claim.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['device','input_size','parameters','network_and_decoding']},indent=2))

if __name__=='__main__':main()
