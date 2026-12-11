"""Train a tiny causal TransformerBlock on a next-token sequence prediction task."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vortexgrad import (
    Embedding,
    Linear,
    Module,
    Muon,
    RMSNorm,
    Tensor,
    TransformerBlock,
    WarmupCosineLR,
    accuracy,
    clip_grad_norm_,
    cross_entropy,
    no_grad,
)


class TinyCausalLM(Module):
    def __init__(self, vocab_size: int = 8, seq_len: int = 6, dim: int = 16, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.tok_emb = Embedding(vocab_size, dim, rng=rng, label="tok")
        self.pos_emb = Tensor(rng.normal(0.0, 0.05, size=(1, seq_len, dim)), requires_grad=True, label="pos")
        self.block = TransformerBlock(dim=dim, num_heads=2, hidden_dim=dim * 2, causal=True, rng=rng)
        self.norm_f = RMSNorm(dim)
        self.lm_head = Linear(dim, vocab_size, bias=False, rng=rng, label="head")

    def __call__(self, tokens: np.ndarray) -> Tensor:
        h = self.tok_emb(tokens) + self.pos_emb
        h = self.block(h)
        h = self.norm_f(h)
        return self.lm_head(h)


def make_sequence_batch(batch_size: int = 24, seq_len: int = 6, vocab_size: int = 8, seed: int = 9) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, vocab_size, size=(batch_size, 1))
    offsets = np.arange(seq_len + 1)[None, :]
    seq = (starts + offsets) % vocab_size
    return seq[:, :-1], seq[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a tiny causal Transformer in VortexGrad.")
    parser.add_argument("--steps", type=int, default=160)
    args = parser.parse_args()

    x_tok, y_tok = make_sequence_batch(batch_size=32, seq_len=6, vocab_size=8)
    model = TinyCausalLM(vocab_size=8, seq_len=6, dim=16, seed=42)
    opt = Muon(model.parameters(), lr=0.05, adamw_lr=0.02, momentum=0.9)
    sched = WarmupCosineLR(opt, warmup_steps=16, total_steps=args.steps, min_lr_ratio=0.1)

    t0 = time.perf_counter()
    final_loss = 0.0
    for _ in range(args.steps):
        opt.zero_grad()
        logits = model(x_tok).reshape(-1, 8)
        loss = cross_entropy(logits, y_tok.reshape(-1))
        loss.backward()
        clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        sched.step()
        final_loss = loss.item()

    with no_grad():
        eval_logits = model(x_tok).reshape(-1, 8)
        acc = accuracy(eval_logits, y_tok.reshape(-1))

    dt = time.perf_counter() - t0
    print(
        f"[TinyCausalLM] params={model.num_parameters()} | loss={final_loss:.4f} | "
        f"next_token_acc={acc * 100:.1f}% | time={dt:.2f}s"
    )


if __name__ == "__main__":
    main()
