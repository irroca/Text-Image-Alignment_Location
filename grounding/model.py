"""Region appearance, language-conditioned geometry and same-image scoring."""

import re

import torch
import torch.nn.functional as F
from torch import nn


def unit(x):
    return F.normalize(x.float(), dim=-1)


def spatial_words(text):
    word = set(re.findall("[a-z]+", text.lower()))
    return [
        bool(word & s)
        for s in [
            {"left", "leftmost"},
            {"right", "rightmost"},
            {"top", "upper", "highest"},
            {"bottom", "lower", "lowest"},
            {"middle", "center", "centre", "central"},
            {"small", "smaller", "smallest", "little"},
            {"big", "bigger", "biggest", "large", "largest"},
        ]
    ]


def absolute(box):
    """Encode normalized xyxy boxes as 11 position and size features."""
    lo, hi = box[..., :2], box[..., 2:]
    center, size = (lo + hi) / 2, (hi - lo).clamp_min(1e-5)
    area = size.prod(-1, keepdim=True)
    return torch.cat(
        (
            2 * center - 1,
            size,
            area.sqrt(),
            (2 * center - 1).abs(),
            2 * lo - 1,
            2 * hi - 1,
        ),
        dim=-1,
    )


def relative(box, visual, cosine, valid, uniform=False):
    """Summarize each box relative to the other valid boxes in the same image."""
    lo, hi = box[..., :2], box[..., 2:]
    size = (hi - lo).clamp_min(1e-5)
    desc = torch.cat(
        ((lo + hi) / 2, size.log(), size.log().sum(-1, keepdim=True)), dim=-1
    )
    difference = desc[:, :, None] - desc[:, None, :]
    scale = box.new_tensor([0.15, 0.15, 0.5, 0.5, 0.7])
    ordering = (difference / scale).tanh()
    # Choose alternative regions by appearance and relevance to the current expression.
    weights = (
        8 * (visual @ visual.transpose(-1, -2))[:, None] + 16 * cosine[:, :, None, :]
    )
    if uniform:
        weights = torch.zeros_like(weights)
    eye = torch.eye(valid.shape[-1], device=valid.device, dtype=torch.bool)
    eligible = valid[:, None, None, :] & ~eye[None, None, :, :]
    weights = weights.masked_fill(~eligible, -1.0e4).softmax(-1) * eligible
    return torch.einsum("bqij,bijh->bqih", weights, ordering)


def rule_score(b):
    a = absolute(b["boxes"])
    left, right, top, bottom, middle, small, big = b["words"].unbind(-1)
    return (
        (right - left)[:, :, None] * a[:, None, :, 0]
        + (bottom - top)[:, :, None] * a[:, None, :, 1]
        - middle[:, :, None] * a[:, None, :, 0].abs()
        + (big - small)[:, :, None] * a[:, None, :, 4]
    )


class Ranker(nn.Module):
    """Score all query/box pairs in a batch of images with frozen SigLIP2 features.

    The variant is stored alongside each checkpoint in fit.json. Crop variants
    use independently encoded views; ROI variants use samples from one patch grid.
    The returned region embeddings are also used by the distillation ablations.
    """

    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.use_crop = variant.startswith("crop")
        self.use_relative = "relative" in variant
        self.use_geometry = not variant.endswith("appearance")
        self.geometry_only = variant == "geometry_only"
        self.mean_readout = "mean" in variant
        if not self.geometry_only:
            if not self.mean_readout:
                self.key = nn.Linear(768, 96)
                self.query = nn.Linear(768, 96)
            self.value = nn.Linear(768, 96)
            self.out = nn.Linear(96, 768)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        if self.use_geometry:
            dim = 11 + 5 * self.use_relative
            self.language = nn.Sequential(
                nn.Linear(768 + 7, 128), nn.GELU(), nn.Linear(128, dim)
            )
            nn.init.zeros_(self.language[-1].weight)
            nn.init.zeros_(self.language[-1].bias)

    def forward(self, b):
        if self.use_crop:
            base = b["tight"] if "tight" in self.variant else b["multi"]
        else:
            base = b["tile_roi"] if "tile" in self.variant else b["roi"]
        text = b["text"]
        cosine = text @ base.transpose(-1, -2)
        visual = base
        if self.geometry_only:
            logits = torch.zeros_like(cosine)
        else:
            if self.use_crop:
                views = (
                    [b["tight"]]
                    if "tight" in self.variant
                    else [b["tight"], b["context"]]
                )
                tokens = torch.stack(views, dim=2) * 27.7
            else:
                key = "tile_tokens" if "tile" in self.variant else "tokens"
                tokens = b[key].float()
            if self.mean_readout:
                pooled = self.value(tokens.mean(-2))
            else:
                q = self.query(base * 27.7)[:, :, None]
                attention = ((q * self.key(tokens)).sum(-1) / 96**0.5).softmax(-1)
                pooled = (attention[..., None] * self.value(tokens)).sum(-2)
            visual = unit(base + self.out(pooled).float() / 8)
            logits = 20 * (text @ visual.transpose(-1, -2))
        if self.use_geometry:
            geometry = absolute(b["boxes"])[:, None].expand(-1, text.shape[1], -1, -1)
            if self.use_relative:
                comp = relative(
                    b["boxes"], base, cosine, b["valid"], "uniform" in self.variant
                )
                geometry = torch.cat((geometry, comp), dim=-1)
            coeff = self.language(torch.cat((text * 8, b["words"]), dim=-1))
            logits = logits + (coeff[:, :, None] * geometry).sum(-1)
        return logits.float().masked_fill(~b["valid"][:, None], -1.0e4), visual
