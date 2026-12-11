"""Lightweight neural network building blocks built on VortexGrad Tensors."""

from __future__ import annotations

from typing import Iterator
import numpy as np

from .tensor import Tensor, concat, no_grad


class Module:
    """Base class for all neural network layers and models."""

    training: bool = True

    def train(self, mode: bool = True) -> Module:
        """Set module and all submodules to training (True) or eval (False) mode."""
        for mod in self._modules():
            mod.training = bool(mode)
        return self

    def eval(self) -> Module:
        """Set module and all submodules to evaluation mode."""
        return self.train(False)

    def _modules(self) -> list[Module]:
        mods: list[Module] = []
        seen: set[int] = set()

        def _walk(obj: object) -> None:
            if isinstance(obj, Module):
                if id(obj) not in seen:
                    seen.add(id(obj))
                    mods.append(obj)
                    for val in obj.__dict__.values():
                        _walk(val)
            elif isinstance(obj, (list, tuple)):
                for item in obj:
                    _walk(item)
            elif isinstance(obj, dict):
                for item in obj.values():
                    _walk(item)

        _walk(self)
        return mods

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        seen: set[int] = set()
        for value in self.__dict__.values():
            for p in self._collect_params(value):
                if id(p) not in seen:
                    seen.add(id(p))
                    params.append(p)
        return params

    @classmethod
    def _collect_params(cls, obj: object) -> Iterator[Tensor]:
        if isinstance(obj, Tensor):
            if obj.requires_grad:
                yield obj
        elif isinstance(obj, Module):
            yield from obj.parameters()
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                yield from cls._collect_params(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                yield from cls._collect_params(item)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def num_parameters(self) -> int:
        """Return total number of trainable scalar elements."""
        return sum(p.size for p in self.parameters())

    def state_dict(self) -> dict[str, np.ndarray]:
        return {f"p{i}": p.data.copy() for i, p in enumerate(self.parameters())}

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        params = self.parameters()
        if len(state) != len(params):
            raise ValueError(f"Expected {len(params)} tensors, got {len(state)}.")
        with no_grad():
            for i, p in enumerate(params):
                key = f"p{i}"
                if key not in state:
                    raise KeyError(f"Missing parameter key '{key}'.")
                arr = np.asarray(state[key], dtype=p.data.dtype)
                if arr.shape != p.shape:
                    raise ValueError(f"Shape mismatch for '{key}': expected {p.shape}, got {arr.shape}.")
                p.data[...] = arr


class Linear(Module):
    """Affine transformation y = x @ W.T + b with Kaiming-style initialization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        rng: np.random.Generator | None = None,
        label: str = "",
    ) -> None:
        gen = rng if rng is not None else np.random.default_rng()
        scale = np.sqrt(2.0 / in_features)
        w_data = gen.normal(0.0, scale, size=(out_features, in_features))
        self.weight = Tensor(w_data, requires_grad=True, label=f"{label}.W" if label else "W")
        self.bias = (
            Tensor(np.zeros(out_features), requires_grad=True, label=f"{label}.b" if label else "b")
            if bias
            else None
        )

    def __call__(self, x: Tensor) -> Tensor:
        out = x @ self.weight.T
        return out + self.bias if self.bias is not None else out


class Embedding(Module):
    """Lookup table mapping integer token indices to dense vectors."""

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        rng: np.random.Generator | None = None,
        label: str = "emb",
    ) -> None:
        gen = rng if rng is not None else np.random.default_rng()
        w_data = gen.normal(0.0, 0.02, size=(num_embeddings, embedding_dim))
        self.weight = Tensor(w_data, requires_grad=True, label=f"{label}.W")

    def __call__(self, indices: np.ndarray | list[int] | tuple[int, ...]) -> Tensor:
        idx = np.asarray(indices, dtype=np.int64)
        return self.weight[idx]


class SiLU(Module):
    def __call__(self, x: Tensor) -> Tensor:
        return x.silu()


class GELU(Module):
    def __call__(self, x: Tensor) -> Tensor:
        return x.gelu()


class Tanh(Module):
    def __call__(self, x: Tensor) -> Tensor:
        return x.tanh()


class ReLU(Module):
    def __call__(self, x: Tensor) -> Tensor:
        return x.relu()


class LeakyReLU(Module):
    def __init__(self, negative_slope: float = 0.01) -> None:
        self.negative_slope = negative_slope

    def __call__(self, x: Tensor) -> Tensor:
        return x.leaky_relu(self.negative_slope)


class ELU(Module):
    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha

    def __call__(self, x: Tensor) -> Tensor:
        return x.elu(self.alpha)


def xavier_normal_(
    tensor: Tensor,
    gain: float = 1.0,
    *,
    rng: np.random.Generator | None = None,
) -> Tensor:
    """In-place Glorot/Xavier normal initialization for 2D+ weight tensors."""
    if tensor.ndim < 2:
        raise ValueError("xavier_normal_ requires at least 2 dimensions.")
    fan_out, fan_in = tensor.shape[0], tensor.shape[1]
    receptive = int(np.prod(tensor.shape[2:])) if tensor.ndim > 2 else 1
    std = gain * np.sqrt(2.0 / ((fan_in + fan_out) * receptive))
    gen = rng if rng is not None else np.random.default_rng()
    with no_grad():
        tensor.data[...] = gen.normal(0.0, std, size=tensor.shape)
    return tensor


def orthogonal_(
    tensor: Tensor,
    gain: float = 1.0,
    *,
    rng: np.random.Generator | None = None,
) -> Tensor:
    """In-place semi-orthogonal matrix initialization via QR decomposition."""
    if tensor.ndim < 2:
        raise ValueError("orthogonal_ requires at least 2 dimensions.")
    rows, cols = tensor.shape[0], int(np.prod(tensor.shape[1:]))
    gen = rng if rng is not None else np.random.default_rng()
    flat = gen.normal(0.0, 1.0, size=(rows, cols))
    if rows < cols:
        flat = flat.T
    q, r = np.linalg.qr(flat, mode="reduced")
    d = np.diag(r)
    q *= np.where(d >= 0.0, 1.0, -1.0)
    if rows < cols:
        q = q.T
    with no_grad():
        tensor.data[...] = (gain * q).reshape(tensor.shape)
    return tensor


def kaiming_normal_(
    tensor: Tensor,
    a: float = 0.0,
    nonlinearity: str = "relu",
    *,
    rng: np.random.Generator | None = None,
) -> Tensor:
    """In-place Kaiming/He normal initialization (fan-in)."""
    if tensor.ndim < 2:
        raise ValueError("kaiming_normal_ requires at least 2 dimensions.")
    fan_in = tensor.shape[1] * (int(np.prod(tensor.shape[2:])) if tensor.ndim > 2 else 1)
    if nonlinearity == "leaky_relu":
        gain = np.sqrt(2.0 / (1.0 + a * a))
    elif nonlinearity in ("relu", "silu", "gelu"):
        gain = np.sqrt(2.0)
    else:
        gain = 1.0
    std = gain / np.sqrt(fan_in)
    gen = rng if rng is not None else np.random.default_rng()
    with no_grad():
        tensor.data[...] = gen.normal(0.0, std, size=tensor.shape)
    return tensor


def zeros_(tensor: Tensor) -> Tensor:
    """Fill `tensor` in-place with zeros under `no_grad()`."""
    with no_grad():
        tensor.data.fill(0.0)
    return tensor


def ones_(tensor: Tensor) -> Tensor:
    """Fill `tensor` in-place with ones under `no_grad()`."""
    with no_grad():
        tensor.data.fill(1.0)
    return tensor


class Dropout(Module):
    """Inverted dropout layer active only when `self.training` is True."""

    def __init__(self, p: float = 0.5, *, rng: np.random.Generator | None = None) -> None:
        if not 0.0 <= p < 1.0:
            raise ValueError("Dropout probability p must satisfy 0.0 <= p < 1.0.")
        self.p = float(p)
        self._rng = rng if rng is not None else np.random.default_rng()

    def __call__(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = (self._rng.random(x.shape) >= self.p).astype(x.dtype) / keep
        return x * mask


class LayerNorm(Module):
    """Standard Layer Normalization over the trailing feature dimension."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        self.dim = dim
        self.eps = eps
        self.weight = Tensor(np.ones(dim), requires_grad=True, label="ln.gamma")
        self.bias = Tensor(np.zeros(dim), requires_grad=True, label="ln.beta")

    def __call__(self, x: Tensor) -> Tensor:
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        var = (centered * centered).mean(axis=-1, keepdims=True)
        normed = centered * ((var + self.eps) ** -0.5)
        return normed * self.weight + self.bias


class RMSNorm(Module):
    """Root Mean Square Layer Normalization used in modern Transformer blocks."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.dim = dim
        self.eps = eps
        self.weight = Tensor(np.ones(dim), requires_grad=True, label="rms.gamma")

    def __call__(self, x: Tensor) -> Tensor:
        inv_rms = ((x * x).mean(axis=-1, keepdims=True) + self.eps) ** -0.5
        return x * inv_rms * self.weight


class ScaledDotProductAttention(Module):
    """Differentiable scaled dot-product attention with optional causal masking."""

    def __call__(self, q: Tensor, k: Tensor, v: Tensor, *, causal: bool = False) -> Tensor:
        d_k = float(q.shape[-1])
        perm = tuple(range(k.ndim - 2)) + (k.ndim - 1, k.ndim - 2)
        scores = (q @ k.transpose(perm)) * (d_k ** -0.5)
        if causal:
            t_q, t_k = scores.shape[-2], scores.shape[-1]
            mask = np.triu(np.full((t_q, t_k), -1e9, dtype=scores.dtype), k=1)
            scores = scores + mask
        weights = scores.softmax(axis=-1)
        return weights @ v


class SwiGLU(Module):
    """SwiGLU gated feed-forward block: down(silu(gate(x)) * up(x))."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        bias: bool = False,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        gen = rng if rng is not None else np.random.default_rng()
        hd = hidden_dim if hidden_dim is not None else dim * 4
        self.gate_proj = Linear(dim, hd, bias=bias, rng=gen, label="swiglu.gate")
        self.up_proj = Linear(dim, hd, bias=bias, rng=gen, label="swiglu.up")
        self.down_proj = Linear(hd, dim, bias=bias, rng=gen, label="swiglu.down")

    def __call__(self, x: Tensor) -> Tensor:
        return self.down_proj(self.gate_proj(x).silu() * self.up_proj(x))


class TransformerBlock(Module):
    """Pre-norm causal Transformer block with multi-head attention and SwiGLU FFN."""

    def __init__(
        self,
        dim: int,
        num_heads: int = 2,
        hidden_dim: int | None = None,
        causal: bool = True,
        *,
        rng: np.random.Generator | None = None,
    ) -> None:
        if dim % num_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by num_heads ({num_heads}).")
        gen = rng if rng is not None else np.random.default_rng()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.causal = causal

        self.norm1 = RMSNorm(dim)
        self.q_proj = Linear(dim, dim, bias=False, rng=gen, label="attn.q")
        self.k_proj = Linear(dim, dim, bias=False, rng=gen, label="attn.k")
        self.v_proj = Linear(dim, dim, bias=False, rng=gen, label="attn.v")
        self.o_proj = Linear(dim, dim, bias=False, rng=gen, label="attn.o")
        self.attn = ScaledDotProductAttention()

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, hidden_dim=hidden_dim, bias=False, rng=gen)

    def __call__(self, x: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(bsz, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        ctx = (
            self.attn(q, k, v, causal=self.causal)
            .transpose(0, 2, 1, 3)
            .reshape(bsz, seq_len, dim)
        )
        x = x + self.o_proj(ctx)
        return x + self.ffn(self.norm2(x))


class Sequential(Module):
    """Sequential container that chains modules in order."""

    def __init__(self, *layers: Module) -> None:
        self.layers = list(layers)

    def __call__(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class SinusoidalTimeEmbedding(Module):
    """Fixed Fourier time embedding mapping t in [0, 1] to (B, dim)."""

    def __init__(self, dim: int, max_freq: float = 8.0) -> None:
        if dim % 2 != 0:
            raise ValueError("SinusoidalTimeEmbedding dim must be even.")
        self.dim = dim
        half = dim // 2
        self.freqs = np.geomspace(1.0, max_freq, num=half) * np.pi

    def __call__(self, t: Tensor) -> Tensor:
        t_col = t.reshape(-1, 1)
        angles = t_col * Tensor(self.freqs[None, :], requires_grad=False, dtype=t.data.dtype)
        return concat([angles.sin(), angles.cos()], axis=-1)


class FlowMLP(Module):
    """Time-conditioned residual MLP predicting velocity v_theta(x_t, t) for Rectified Flow."""

    def __init__(
        self,
        data_dim: int = 2,
        hidden_dim: int = 64,
        time_dim: int = 16,
        num_layers: int = 3,
        seed: int = 42,
    ) -> None:
        if num_layers < 2:
            raise ValueError("num_layers must be at least 2.")
        rng = np.random.default_rng(seed)
        self.data_dim = data_dim
        self.hidden_dim = hidden_dim
        self.time_dim = time_dim
        self.time_embed = SinusoidalTimeEmbedding(time_dim)

        self.in_proj = Linear(data_dim + time_dim, hidden_dim, rng=rng, label="in_proj")
        self.hidden_layers = [
            Linear(hidden_dim, hidden_dim, rng=rng, label=f"block_{i}")
            for i in range(num_layers - 1)
        ]
        self.out_proj = Linear(hidden_dim, data_dim, rng=rng, label="out_proj")
        # Near-zero output init stabilizes early rectified flow vector fields.
        self.out_proj.weight.data *= 0.1

    def __call__(self, x: Tensor, t: Tensor) -> Tensor:
        t_feat = self.time_embed(t)
        h = self.in_proj(concat([x, t_feat], axis=-1)).silu()
        for layer in self.hidden_layers:
            h = h + layer(h).silu()
        return self.out_proj(h)

    def export_json_weights(self) -> dict[str, object]:
        """Export architecture + float weights for zero-backend browser inference."""
        def _serialize_linear(layer: Linear) -> dict[str, object]:
            return {
                "w": np.round(layer.weight.data, 6).tolist(),
                "b": np.round(layer.bias.data, 6).tolist() if layer.bias is not None else None,
            }

        return {
            "data_dim": self.data_dim,
            "hidden_dim": self.hidden_dim,
            "time_dim": self.time_dim,
            "freqs": np.round(self.time_embed.freqs, 6).tolist(),
            "in_proj": _serialize_linear(self.in_proj),
            "hidden_layers": [_serialize_linear(layer) for layer in self.hidden_layers],
            "out_proj": _serialize_linear(self.out_proj),
        }
