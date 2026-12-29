"""Encoder, EMA target, action-conditioned predictor, and the supervised baseline (HANDOFF §5, Phase 1).

Encoder: a transformer over a scene's bodies, one token per body (`jepa_rbd.data.transitions` features), with an
attention bias per head computed from the pair features (relative position, bounding-sphere gap): the "proximity
edges" of the spec, soft rather than cut off. No contact labels go in.

JEPA: z_t = encoder(x_t); the predictor takes z_t and the frame's action (added to each body's token) and predicts the
target encoder's latents of frame t+1, z̄_{t+1}, under stop-gradient. The target encoder is an EMA copy of the encoder.
Loss: smooth-L1 per latent component, averaged over real bodies. Collapse is watched (`latent_stats`); a VICReg-style
variance/covariance term is there but off by default (weight 0), for if EMA alone collapses.

Supervised baseline: the same encoder plus a per-body head regressing the change of pose and velocity features from t
to t+1 (`dynamics_target`), MSE. Its encoder's latents are probed like the JEPA's.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ..data.transitions import ACTION_DIM, DYN_DIM, PAIR_DIM, STATE_DIM


@dataclass
class ModelConfig:
    dim: int = 128
    depth: int = 4
    heads: int = 4
    predictor_depth: int = 4
    mlp_ratio: float = 4.0
    pair_hidden: int = 32
    vicreg_weight: float = 0.0          # 0: EMA alone (HANDOFF §5)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown model settings: {sorted(unknown)}")
        return cls(**d)


def mlp(inp: int, hidden: int, out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.GELU(), nn.Linear(hidden, out))


class PairBias(nn.Module):
    """(b,B,B,PAIR_DIM) → (b,heads,B,B) additive attention bias; padded keys get −inf."""

    def __init__(self, heads: int, hidden: int):
        super().__init__()
        self.net = mlp(PAIR_DIM, hidden, heads)

    def forward(self, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bias = self.net(pair).permute(0, 3, 1, 2)
        return bias.masked_fill(~mask[:, None, None, :], float("-inf"))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = mlp(dim, int(dim * mlp_ratio), dim)

    def forward(self, x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        b, B, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, B, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(b, B, d))
        return x + self.mlp(self.norm2(x))


class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed = mlp(STATE_DIM, cfg.dim, cfg.dim)
        self.bias = PairBias(cfg.heads, cfg.pair_hidden)
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth))
        self.norm = nn.LayerNorm(cfg.dim)

    def forward(self, x: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """(b,B,STATE_DIM) → (b,B,dim); padded bodies come out as 0."""
        h, bias = self.embed(x), self.bias(pair, mask)
        for blk in self.blocks:
            h = blk(h, bias)
        return self.norm(h) * mask[..., None]

    def hidden(self, x: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor, blocks: int) -> torch.Tensor:
        """(b,B,dim) tokens after the first `blocks` blocks, before the final norm; 0 is the embedding of each body
        alone, before any attention. For probing where in the encoder a label is readable."""
        h, bias = self.embed(x), self.bias(pair, mask)
        for blk in self.blocks[:blocks]:
            h = blk(h, bias)
        return h * mask[..., None]


class Predictor(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.action = mlp(ACTION_DIM, cfg.dim, cfg.dim)
        self.bias = PairBias(cfg.heads, cfg.pair_hidden)
        self.blocks = nn.ModuleList(Block(cfg.dim, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.predictor_depth))
        self.out = nn.Sequential(nn.LayerNorm(cfg.dim), nn.Linear(cfg.dim, cfg.dim))

    def forward(self, z: torch.Tensor, action: torch.Tensor, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h, bias = z + self.action(action), self.bias(pair, mask)
        for blk in self.blocks:
            h = blk(h, bias)
        return self.out(h) * mask[..., None]


def masked_tokens(z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return z[mask]


def effective_rank(z: torch.Tensor) -> float:
    """exp(entropy) of the normalised singular values of the centred (n,d) tokens: 1 = collapsed, d = isotropic."""
    z = z.float() - z.float().mean(0)
    s = torch.linalg.svdvals(z)
    p = s / s.sum().clamp_min(1e-12)
    return float(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum()))


@torch.no_grad()
def latent_stats(z: torch.Tensor, mask: torch.Tensor, prefix: str) -> dict:
    t = masked_tokens(z, mask)
    return {f"{prefix}_erank": effective_rank(t), f"{prefix}_std": float(t.float().std(0).mean())}


def vicreg_terms(t: torch.Tensor) -> torch.Tensor:
    """Variance (hinge at std 1) plus off-diagonal covariance, on (n,d) tokens."""
    t = t - t.mean(0)
    std = torch.sqrt(t.var(0) + 1e-4)
    cov = (t.T @ t) / max(len(t) - 1, 1)
    off = cov - torch.diag(torch.diag(cov))
    return F.relu(1.0 - std).mean() + (off ** 2).sum() / t.shape[1]


class JEPA(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.predictor = Predictor(cfg)

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        mask = batch["mask"]
        z0 = self.encoder(batch["x0"], batch["pair0"], mask)
        pred = self.predictor(z0, batch["action"], batch["pair0"], mask)
        with torch.no_grad():
            z1 = self.target(batch["x1"], batch["pair1"], mask)
        err = F.smooth_l1_loss(pred, z1, reduction="none").mean(-1)
        loss = (err * mask).sum() / mask.sum()
        stats = {"latent_loss": float(loss.detach())}
        if self.cfg.vicreg_weight > 0:
            reg = vicreg_terms(masked_tokens(z0, mask))
            loss = loss + self.cfg.vicreg_weight * reg
            stats["vicreg"] = float(reg)
        return loss, {**stats, **latent_stats(z0, mask, "z"), **latent_stats(z1, mask, "target"),
                      **latent_stats(pred, mask, "pred")}

    @torch.no_grad()
    def ema_update(self, momentum: float) -> None:
        for t, s in zip(self.target.parameters(), self.encoder.parameters()):
            t.lerp_(s, 1.0 - momentum)
        for t, s in zip(self.target.buffers(), self.encoder.buffers()):
            t.copy_(s)

    def latents(self, x, pair, mask):
        """The latents the probes read: the target (EMA) encoder's, as in I-JEPA."""
        return self.target(x, pair, mask)


class Supervised(nn.Module):
    """Same encoder, regressing the next frame's pose and velocity change."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.encoder = Encoder(cfg)
        self.predictor = Predictor(cfg)                 # same capacity as the JEPA's, for a fair comparison
        self.head = nn.Linear(cfg.dim, DYN_DIM)

    def forward(self, batch: dict) -> tuple[torch.Tensor, dict]:
        mask = batch["mask"]
        z0 = self.encoder(batch["x0"], batch["pair0"], mask)
        out = self.head(self.predictor(z0, batch["action"], batch["pair0"], mask))
        err = ((out - batch["target"]) ** 2).mean(-1)
        loss = (err * mask).sum() / mask.sum()
        return loss, {"dyn_loss": float(loss.detach()), **latent_stats(z0, mask, "z")}

    def latents(self, x, pair, mask):
        return self.encoder(x, pair, mask)


def build(kind: str, cfg: ModelConfig) -> nn.Module:
    return {"jepa": JEPA, "supervised": Supervised}[kind](cfg)


def ema_momentum(step: int, total: int, start: float = 0.996, end: float = 1.0) -> float:
    """Cosine from start to end over training (I-JEPA's schedule)."""
    return end - (end - start) * (math.cos(math.pi * min(step / max(total, 1), 1.0)) + 1) / 2


def save(model: nn.Module, kind: str, path, **extra) -> None:
    torch.save({"kind": kind, "model_config": asdict(model.cfg), "state": model.state_dict(), **extra}, path)


def load_model(path, device="cpu") -> tuple[nn.Module, dict]:
    ck = torch.load(path, map_location=device, weights_only=True)    # published files: no pickled code
    model = build(ck["kind"], ModelConfig.from_dict(ck["model_config"]))
    model.load_state_dict(ck["state"])
    return model.to(device).eval(), ck
