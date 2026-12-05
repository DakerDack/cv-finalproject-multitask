"""Explicit inference-only decision calibration for a single shared checkpoint."""
import torch
from .yolo_joint import YOLOJointNet


def calibrate_outputs(outputs, det_prior=0., seg_prior=0., background_bias=0., class_mix=0.):
    """Pure output transform; preserve the raw outputs for paired comparisons."""
    if not (det_prior or seg_prior or background_bias or class_mix):
        return outputs
    result = dict(outputs)
    probability = result['classification'].float().sigmoid().clamp_min(1e-6)
    if det_prior:
        decoded, raw = result['detection']
        calibrated = decoded.float().clone()
        values, labels = calibrated[:, 4:].max(1)
        prior = probability.gather(1, labels).pow(det_prior)
        calibrated[:, 4:] = 0
        calibrated[:, 4:].scatter_(1, labels[:, None], (values*prior)[:, None])
        result['detection'] = (calibrated, raw)
    if seg_prior or background_bias:
        logits = result['segmentation'].float().clone()
        logits[:, 0] += background_bias
        if seg_prior:
            logits[:, 1:] += seg_prior*probability.log()[:, :, None, None]
        result['segmentation'] = logits
    if class_mix:
        assert 0 <= class_mix <= 1
        raw = outputs['detection'][1]
        detector_logits = raw['scores'].float().amax(dim=2)
        result['classification'] = (1-class_mix)*outputs['classification'].float()+class_mix*detector_logits
    return result


class YOLOInferenceNet(YOLOJointNet):
    def __init__(self, config):
        super().__init__(architecture=config['yolo_architecture'])
        self.det_prior = float(config.get('detection_image_prior_alpha', 0.))
        self.seg_prior = float(config.get('segmentation_image_prior_gamma', 0.))
        self.background_bias = float(config.get('segmentation_background_bias', 0.))
        self.class_mix = float(config.get('classification_detection_logit_mix_beta', 0.))
        assert 0 <= self.class_mix < 1, 'The independently trained image head must contribute'

    def forward(self, images):
        result = super().forward(images)
        if not (self.det_prior or self.seg_prior or self.background_bias or self.class_mix):
            return result
        if self.training:
            raise RuntimeError('Use the raw joint model for training; this adapter calibrates inference only')
        return calibrate_outputs(result, self.det_prior, self.seg_prior, self.background_bias, self.class_mix)
