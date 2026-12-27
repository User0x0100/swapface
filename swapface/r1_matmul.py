"""ROCm R1 convolution path: unfold + matmul avoids slow conv gradgrad kernels."""

import copy
from types import MethodType

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _r1_matmul_conv2d(self: nn.Conv2d, x: Tensor) -> Tensor:
    columns = F.unfold(
        x,
        kernel_size=self.kernel_size,
        dilation=self.dilation,
        padding=self.padding,
        stride=self.stride,
    )
    result = torch.matmul(self.weight.flatten(1), columns)
    if self.bias is not None:
        result = result + self.bias.to(result.dtype).view(1, -1, 1)
    height = (x.shape[-2] + 2 * self.padding[0] - self.dilation[0] * (self.kernel_size[0] - 1) - 1) // self.stride[0] + 1
    width = (x.shape[-1] + 2 * self.padding[1] - self.dilation[1] * (self.kernel_size[1] - 1) - 1) // self.stride[1] + 1
    return result.reshape(x.shape[0], self.out_channels, height, width)


def make_r1_matmul_discriminator(discriminator: nn.Module) -> nn.Module:
    """Keep a separate forward implementation while sharing every parameter and buffer."""
    r1_model = copy.deepcopy(discriminator)
    for name, parameter in discriminator.named_parameters(remove_duplicate=False):
        module_path, _, parameter_name = name.rpartition(".")
        r1_model.get_submodule(module_path).register_parameter(parameter_name, parameter)
    for name, buf in discriminator.named_buffers(remove_duplicate=False):
        module_path, _, buffer_name = name.rpartition(".")
        submodule = r1_model.get_submodule(module_path)
        persistent = buffer_name not in submodule._non_persistent_buffers_set
        submodule.register_buffer(buffer_name, buf, persistent=persistent)
    for name, module in r1_model.named_modules():
        if isinstance(module, nn.Conv2d):
            if module.groups != 1 or module.padding_mode != "zeros" or isinstance(module.padding, str):
                raise ValueError(
                    f"make_r1_matmul_discriminator 仅支持 groups=1、padding_mode='zeros' 且整数 padding 的 Conv2d，"
                    f"模块 {name!r} 为 groups={module.groups}, padding_mode={module.padding_mode!r}, padding={module.padding!r}"
                )
            module.forward = MethodType(_r1_matmul_conv2d, module)
    return r1_model
