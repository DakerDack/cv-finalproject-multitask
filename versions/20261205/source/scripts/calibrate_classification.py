"""Select one global confidence temperature on held-out validation logits.

Selection preserves continuous macro-AP, maximizes three-decimal macro-AP,
then uses binary NLL as a tie breaker. NLL can be worse than untransformed
probabilities: this is quantization-aware confidence scaling, not a claim of
improved probability calibration.
No hidden test images or labels are read.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from src.metrics import classification_ap

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation',type=Path,required=True)
    args=p.parse_args();root=args.evaluation
    metrics=json.loads((root/'metrics.json').read_text(encoding='utf-8'))
    records=json.loads((root/'validation_predictions_and_truth.json').read_text(encoding='utf-8'))
    assert len(records)==117
    logits=np.asarray([r['classification_logits'] for r in records],dtype=np.float64)
    labels=np.asarray([r['class_targets'] for r in records])
    rows=[]
    for temperature in [.75,1.,1.25,1.5,2.,2.5,3.]:
        scaled=logits/temperature
        nll=float((np.logaddexp(0,scaled)-labels*scaled).mean())
        scores=torch.sigmoid(torch.tensor(logits,dtype=torch.float32)/temperature).numpy()
        _,ap=classification_ap(labels,scores);_,rounded=classification_ap(labels,np.round(scores,3))
        rows.append({'temperature':temperature,'binary_NLL':nll,'classification_map':ap,'rounded_3dp_map':rounded})
    baseline=next(r for r in rows if r['temperature']==1.)
    eligible=[r for r in rows if r['classification_map']>=baseline['classification_map']-1e-4]
    best_rounded=max(r['rounded_3dp_map'] for r in eligible)
    chosen=min((r for r in eligible if r['rounded_3dp_map']>=best_rounded-1e-10),key=lambda r:r['binary_NLL'])
    result={'checkpoint_sha256':metrics['checkpoint_sha256'],'validation_images':117,
            'selected_temperature':chosen['temperature'],'selection':chosen,'uncalibrated':baseline,
            'candidates':rows,'selection_rule':'Preserve continuous AP within 1e-4; maximize validation 3dp macro-AP; tie break by lower binary NLL; same scalar for all ten labels. NLL degradation is disclosed.',
            'test_data_used':False,'note':'Sigmoid(logit/T), one shared forward, original joint weights unchanged; disclose validation calibration and finite-split selection uncertainty.'}
    (root/'classification_calibration.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
