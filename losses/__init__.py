from .adversarial import DiscriminatorAdversarialLoss, GeneratorAdversarialLoss
from .feature_matching import WeakFeatureMatchingLoss
from .functional import (
    make_blurred_l1_loss,
    make_l1_loss,
    r1_reg_loss,
)
from .gaze import GazeLoss
from .identity import IdentityLoss
from .perceptual import VGGPerceptualLoss
from .smirk import SMIRKMotionLoss
from .vgg import get_vgg_layer_names

__all__ = [
    "DiscriminatorAdversarialLoss",
    "GazeLoss",
    "GeneratorAdversarialLoss",
    "IdentityLoss",
    "SMIRKMotionLoss",
    "VGGPerceptualLoss",
    "WeakFeatureMatchingLoss",
    "get_vgg_layer_names",
    "make_blurred_l1_loss",
    "make_l1_loss",
    "r1_reg_loss",
]
