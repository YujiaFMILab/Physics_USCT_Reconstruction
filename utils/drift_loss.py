# MIT License
#
# Copyright (c) 2026 Mingyang Deng, He Li, Tianhong Li, Yilun Du, Kaiming He
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
# Adapted from the drifting objective and reference JAX implementation.
# Copyright (c) 2026 Mingyang Deng, He Li, Tianhong Li, Yilun Du, Kaiming He
# Source: https://github.com/lambertae/drifting
# Complete upstream MIT notice is retained below.
"""Torch port of the drifting loss (Deng et al., "Generative Modeling via
Drifting", arXiv 2602.04770; reference JAX impl github.com/lambertae/drifting).

Semantics (per batch group):
  - targets = [generated (as negatives, self-masked) | data positives]
  - pairwise distances, normalized by their mean -> unit scale (R becomes relative)
  - per radius R: dual softmax over targets/generators, geometric-mean affinity
  - attraction coeffs on positives x (total negative affinity), repulsive
    (negative) coeffs on negatives x (total positive affinity)
  - drift = coeff @ targets - (sum coeff) * gen   (zero-mean force)
  - goal = gen + drift, all under stop-gradient; loss = MSE(gen, goal)

Our conditional regime: each group = one conditioning image, P=1 positive
(the single GT), K generated samples per group — mutual repulsion among the
K samples is what maintains sample diversity around the GT.
"""
import torch
import torch.nn.functional as Fn


def drift_loss(gen, pos, R_list=(0.02, 0.05, 0.2)):
    """gen [B,K,S] (with grad), pos [B,P,S] -> scalar loss, info dict."""
    B, K, S = gen.shape
    P = pos.shape[1]
    with torch.no_grad():
        g = gen.detach()
        tgt = torch.cat([g, pos], 1)                             # [B,K+P,S]
        d = torch.cdist(g, tgt)                                  # [B,K,K+P]
        denom = K*(K+P) - K                                      # exclude self zeros
        scale = (d.sum((1, 2)) / denom).view(B, 1, 1) + 1e-12
        dn = d / scale
        selfmask = Fn.pad(torch.eye(K, device=g.device, dtype=torch.bool), (0, P))
        dn = dn.masked_fill(selfmask[None], 1e4)
        drift = torch.zeros_like(g)
        info = {}
        for R in R_list:
            a_t = torch.softmax(-dn/R, dim=-1)
            a_g = torch.softmax(-dn/R, dim=-2)
            aff = (a_t*a_g).clamp_min(1e-30).sqrt()              # [B,K,K+P]
            aff_neg, aff_pos = aff[..., :K], aff[..., K:]
            c_pos = aff_pos * aff_neg.sum(-1, keepdim=True)
            c_neg = -aff_neg * aff_pos.sum(-1, keepdim=True)
            coeff = torch.cat([c_neg, c_pos], -1)
            step = torch.bmm(coeff, tgt/scale) - coeff.sum(-1, keepdim=True)*(g/scale)
            drift = drift + step
            info[f'drift_R{R:g}'] = step.norm(dim=-1).mean().item()
        goal = g/scale + drift
    # sum over coords (-> value = mean squared drift NORM, human-readable);
    # identical optimization direction under Adam's per-parameter normalization
    loss = ((gen/scale - goal)**2).sum(-1).mean()
    info['drift_total'] = drift.norm(dim=-1).mean().item()
    return loss, info
