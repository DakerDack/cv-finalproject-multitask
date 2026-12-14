"""Optional deeper FCOS towers, retaining the identical jointly trained backbone."""
import re
import torch
from .fcos import FCOSDetectionHead
from .model import UnifiedMultiTaskNet


def build_model(config):
    model = UnifiedMultiTaskNet(pretrained=False, fpn_channels=config.get('fpn_channels', 96),
                                detector=config.get('detector', 'fcos'))
    depth = config.get('fcos_num_convs', 2)
    if depth not in (2, 4):
        raise ValueError('Research protocol supports only the registered 2/4 tower depths')
    if depth == 4:
        if model.detector != 'fcos':
            raise ValueError('FCOS depth applies only to the FCOS architecture')
        # Preserve the subsequent sampler/dropout RNG stream for paired controls.
        with torch.random.fork_rng(devices=[]):
            model.fcos_head = FCOSDetectionHead(config.get('fpn_channels', 96), num_convs=4)
    return model


def load_initial_weights(model, state):
    """Copy all existing task/backbone tensors; initialize only new tower blocks."""
    missing = set(model.state_dict())-set(state)
    allowed = {name for name in model.state_dict() if re.match(
        r'fcos_head\.(classification_head|regression_head)\.conv\.(6|7|9|10)\.', name)}
    if missing:
        assert missing == allowed and len(missing) == 16, sorted(missing)
    loaded = model.load_state_dict(state, strict=not missing)
    assert not loaded.unexpected_keys and set(loaded.missing_keys) == missing
    return sorted(missing)
