# Code adapted from https://github.com/henzler/neuraltexture/blob/master/code/custom_ops/noise/noise.py

from torch import nn
from torch.autograd import Function
import plan2scene.texture_gen.utils.neural_texture_helper as utils_nt
import torch
import numpy as np
from torch.autograd import gradcheck

# Try to import CUDA version, fallback to CPU version for Apple Silicon
try:
    import noise_cuda
    USE_CUDA = True
except ImportError:
    from . import noise_cpu
    USE_CUDA = False


class NoiseFunction(Function):
    @staticmethod
    def forward(ctx, position, seed):
        ctx.save_for_backward(position, seed)
        if USE_CUDA and position.is_cuda:
            noise = noise_cuda.forward(position, seed)
        else:
            noise = noise_cpu.forward(position, seed)
        return noise

    @staticmethod
    def backward(ctx, grad_noise):
        position, seed = ctx.saved_tensors
        if USE_CUDA and position.is_cuda:
            d_position_bilinear = noise_cuda.backward(position, seed)
        else:
            d_position_bilinear = noise_cpu.backward(position, seed)

        d_position = torch.stack([torch.zeros_like(d_position_bilinear), d_position_bilinear], dim=0)

        return grad_noise.unsqueeze(2) * d_position, None


class Noise(nn.Module):
    def __init__(self):
        super(Noise, self).__init__()

    def forward(self, position, seed):
        noise = NoiseFunction.apply(position.contiguous(), seed.contiguous())
        return noise
