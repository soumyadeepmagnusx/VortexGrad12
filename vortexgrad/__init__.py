"""VortexGrad: Minimal Tensor Autograd, Muon Optimizer, and Rectified Flow Matching."""

from .tensor import Tensor, concat, cross_entropy, is_grad_enabled, mse_loss, no_grad, stack
from .nn import (
    FlowMLP,
    GELU,
    LayerNorm,
    Linear,
    Module,
    RMSNorm,
    ReLU,
    ScaledDotProductAttention,
    Sequential,
    SiLU,
    SinusoidalTimeEmbedding,
    Tanh,
)
from .optim import AdamW, Lion, Muon, Optimizer, SGD, zeropower_via_newtonschulz5
from .flow import RectifiedFlow, sample_dataset

__all__ = [
    "Tensor",
    "concat",
    "stack",
    "mse_loss",
    "cross_entropy",
    "no_grad",
    "is_grad_enabled",
    "Module",
    "Linear",
    "LayerNorm",
    "RMSNorm",
    "ScaledDotProductAttention",
    "Sequential",
    "SiLU",
    "GELU",
    "Tanh",
    "ReLU",
    "SinusoidalTimeEmbedding",
    "FlowMLP",
    "Optimizer",
    "SGD",
    "AdamW",
    "Lion",
    "Muon",
    "zeropower_via_newtonschulz5",
    "RectifiedFlow",
    "sample_dataset",
]
