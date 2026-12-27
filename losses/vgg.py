from collections.abc import Sequence

from torch import Tensor, nn
from torchvision.models import get_model
from torchvision.models.vgg import cfgs as _VGG_CFGS

_VGG_CFG_KEYS: dict[str, str] = {
    "vgg11": "A",
    "vgg13": "B",
    "vgg16": "D",
    "vgg19": "E",
}


def _build_layer_names(cfg_key: str) -> tuple[str, ...]:
    names: list[str] = []
    block = 1
    conv = 1
    for entry in _VGG_CFGS[cfg_key]:
        if entry == "M":
            names.append(f"pool{block}")
            block += 1
            conv = 1
        else:
            names.extend((f"conv{block}_{conv}", f"relu{block}_{conv}"))
            conv += 1
    return tuple(names)


VGG_LAYER_NAMES: dict[str, tuple[str, ...]] = {
    name: _build_layer_names(cfg_key) for name, cfg_key in _VGG_CFG_KEYS.items()
}


def get_vgg_layer_names(vgg_type: str) -> tuple[str, ...]:
    """返回指定 VGG 型号的可选特征层名称，顺序与网络执行顺序一致。"""
    try:
        return VGG_LAYER_NAMES[vgg_type]
    except KeyError as exc:
        supported = ", ".join(VGG_LAYER_NAMES)
        raise ValueError(f"Unsupported VGG type: {vgg_type!r}. Supported types: {supported}") from exc


class VGGFeatureExtractor(nn.Module):
    """从冻结 torchvision VGG 中提取指定中间层特征。

    只保留到最深请求层为止的特征子网络；所有 ReLU 均关闭原地模式，防止后续层修改
    已经捕获的 ReLU 前卷积特征。"""

    def __init__(self, layer_names: Sequence[str], vgg_type: str) -> None:
        super().__init__()
        if not layer_names:
            raise ValueError("layer_names must not be empty")
        if len(set(layer_names)) != len(layer_names):
            raise ValueError(f"layer_names must not contain duplicates: {list(layer_names)}")

        available_layer_names = get_vgg_layer_names(vgg_type)
        unknown_layers = [name for name in layer_names if name not in available_layer_names]
        if unknown_layers:
            raise ValueError(f"Unknown {vgg_type} layer names: {unknown_layers}")

        vgg_features = get_model(vgg_type, weights="DEFAULT").features
        if not isinstance(vgg_features, nn.Sequential):
            raise TypeError(f"Expected VGG features to be nn.Sequential, got {type(vgg_features).__name__}")

        vgg_features.eval().requires_grad_(False)
        for layer in vgg_features:
            if isinstance(layer, nn.ReLU):
                layer.inplace = False

        self.selected_layers = tuple(sorted(available_layer_names.index(name) for name in layer_names))
        self._selected_layer_set = frozenset(self.selected_layers)
        self.features = vgg_features[: self.selected_layers[-1] + 1]

    def forward(self, x: Tensor) -> list[Tensor]:
        features: list[Tensor] = []
        for idx, layer in enumerate(self.features):
            x = layer(x)
            if idx in self._selected_layer_set:
                features.append(x)
        return features
