# Architecture reference: Ronneberger et al., U-Net (2015); local PyTorch implementation.
# Generative objective reference: Deng et al. (2026); adapted loss is in drift_loss.py.
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Network definitions used by the final paper reconstruction pipeline.

The BatchNorm U-Net is the Stage-1 and deterministic Stage-2 architecture.
The GroupNorm/FiLM backbone and DriftUNet are used by hybrid-drift Stage 2.
They preserve the established architectures while being packaged locally for
an independent paper repository.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


WIDTHS = (48, 96, 192, 384)
TIME_DIM = 128


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.BatchNorm2d(cout),
            nn.SiLU(),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.BatchNorm2d(cout),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """U-Net used to predict a residual relative to the condition's base map."""

    def __init__(self, cin: int, widths=WIDTHS, cout: int = 1):
        super().__init__()
        self.enc = nn.ModuleList()
        channels = cin
        for width in widths:
            self.enc.append(ConvBlock(channels, width))
            channels = width
        self.pool = nn.MaxPool2d(2)
        self.mid = ConvBlock(widths[-1], widths[-1] * 2)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        channels = widths[-1] * 2
        for width in reversed(widths):
            self.up.append(nn.ConvTranspose2d(channels, width, 2, 2))
            self.dec.append(ConvBlock(2 * width, width))
            channels = width
        self.head = nn.Conv2d(widths[0], cout, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for encoder in self.enc:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x)
        for up, decoder, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = decoder(torch.cat([x, skip], dim=1))
        return self.head(x)


class FiLMBlock(nn.Module):
    def __init__(self, cin: int, cout: int, tdim: int):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.film = nn.Linear(tdim, 2 * cout)

    def forward(self, x: torch.Tensor, temb: torch.Tensor) -> torch.Tensor:
        hidden = F.silu(self.n1(self.c1(x)))
        scale, bias = self.film(temb)[:, :, None, None].chunk(2, dim=1)
        hidden = hidden * (1 + scale) + bias
        return F.silu(self.n2(self.c2(hidden)))


class FlowUNet(nn.Module):
    def __init__(self, cin: int, cout: int = 2, widths=WIDTHS,
                 tdim: int = TIME_DIM):
        super().__init__()
        self.tdim = tdim
        self.tmlp = nn.Sequential(
            nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.enc = nn.ModuleList()
        channels = cin
        for width in widths:
            self.enc.append(FiLMBlock(channels, width, tdim))
            channels = width
        self.pool = nn.MaxPool2d(2)
        self.mid = FiLMBlock(widths[-1], widths[-1] * 2, tdim)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        channels = widths[-1] * 2
        for width in reversed(widths):
            self.up.append(nn.ConvTranspose2d(channels, width, 2, 2))
            self.dec.append(FiLMBlock(2 * width, width, tdim))
            channels = width
        self.head = nn.Conv2d(widths[0], cout, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
        half = self.tdim // 2
        frequencies = torch.exp(
            -math.log(1e4) * torch.arange(half, device=x.device) / half)
        temb = self.tmlp(torch.cat([
            torch.sin(time[:, None] * frequencies * 1e3),
            torch.cos(time[:, None] * frequencies * 1e3),
        ], dim=1))
        skips = []
        for encoder in self.enc:
            x = encoder(x, temb)
            skips.append(x)
            x = self.pool(x)
        x = self.mid(x, temb)
        for up, decoder, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = decoder(torch.cat([x, skip], dim=1), temb)
        return self.head(x)


class DriftUNet(FlowUNet):
    """One-step drift model with random head initialization for diversity."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        time = torch.zeros(x.shape[0], device=x.device)
        return super().forward(x, time)


@torch.no_grad()
def sample_drift(model: DriftUNet, condition: torch.Tensor, samples: int = 8,
                 seed: int | None = None) -> torch.Tensor:
    """Draw normalized joint SoS/attenuation samples for one condition."""
    height, width = condition.shape[-2:]
    generator = None
    if seed is not None:
        generator = torch.Generator(device=condition.device).manual_seed(seed)
    latent = torch.randn(
        samples, 2, height, width, generator=generator, device=condition.device)
    cond = condition[None].expand(samples, -1, -1, -1)
    output = model(torch.cat([latent, cond], dim=1))
    base = torch.stack([
        condition[0].expand(samples, height, width),
        torch.zeros(samples, height, width, device=condition.device),
    ], dim=1)
    return base + output
