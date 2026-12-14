"""训练检查点与部署模型共享的轻量格式约定。"""

# v9: InSwapper residual normalization changes forward semantics without changing weight shapes.
CHECKPOINT_VERSION = 9

ONNX_CONTRACT = {
    "swapface.format": "3",
    "swapface.face_alignment": "ffhq",
    "swapface.identity_alignment": "arcface112",
    "swapface.color": "RGB",
    "swapface.range": "[-1,1]",
}
