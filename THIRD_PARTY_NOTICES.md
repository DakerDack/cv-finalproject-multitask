# Method and implementation attribution

ResNet: He et al., CVPR 2016, https://arxiv.org/abs/1512.03385
FPN: Lin et al., CVPR 2017, https://arxiv.org/abs/1612.03144
FCOS: Tian et al., ICCV 2019, https://arxiv.org/abs/1904.01355

The detector reuses torchvision 0.26.0 FCOSHead and compute_loss; custom code supplies four-scale shared-network integration, assignment and output adaptation. It is not a pretrained FCOS detector, and not YOLO.
Torchvision source/license: https://github.com/pytorch/vision/tree/v0.26.0
Shared ResNet18 initialization: torchvision ResNet18_Weights.IMAGENET1K_V1.

At the project owner's explicit request, the complete course/team materials (including dataset, teacher PDFs/templates and delivery media) are distributed as one public Release handoff attachment. They are outside the Git source tree. Pending student identity fields are not invented. The original submission checker copies are preserved without modifications for prediction format verification.
No fabricated member attribution or license grant for third-party course materials is implied.
