# MS-SSIM method: Wang, Simoncelli and Bovik (2003).
# Implementation dependency: https://github.com/VainF/pytorch-msssim (installed, not vendored).
# SPDX-License-Identifier: MIT
# Local modifications: USCT Reconstruction contributors; see README.md.
"""Eight-view D4 inference and fixed-range MS-SSIM."""
from __future__ import annotations
import numpy as np
import torch
from pytorch_msssim import ms_ssim
from utils.models import DriftUNet, sample_drift
from utils.paper_data import MASK
D4=tuple((rotation,flip) for flip in (0,1) for rotation in range(4))
SOS_CENTER=1500.0
SOS_SCALE=50.0
ATTENUATION_SCALE=0.1

def forward_transform(value:torch.Tensor,rotation:int,flip:int) -> torch.Tensor:
    if flip: value=torch.flip(value,dims=(-1,))
    return torch.rot90(value,rotation,dims=(-2,-1))


def inverse_transform(value:torch.Tensor,rotation:int,flip:int) -> torch.Tensor:
    value=torch.rot90(value,-rotation,dims=(-2,-1))
    return torch.flip(value,dims=(-1,)) if flip else value


@torch.inference_mode()
def d4_median(model:DriftUNet,condition:np.ndarray,seed:int):
    tensor=torch.from_numpy(condition).cuda()
    aligned=torch.cat([
        inverse_transform(sample_drift(
            model,forward_transform(tensor,rotation,flip),samples=1,seed=seed+j),
            rotation,flip)
        for j,(rotation,flip) in enumerate(D4)],0)
    samples=aligned.cpu().numpy().astype(np.float32)
    sos_samples=samples[:,0]*np.float32(SOS_SCALE)+np.float32(SOS_CENTER)
    attenuation_samples=samples[:,1]*np.float32(ATTENUATION_SCALE)
    return (np.median(sos_samples,axis=0).astype(np.float32),
            np.median(attenuation_samples,axis=0).astype(np.float32),
            sos_samples,attenuation_samples)


def fixed_range_ms_ssim(prediction:np.ndarray,target:np.ndarray,
                        low:float,high:float,fill:float) -> float:
    mask=MASK>0
    p=np.where(mask,prediction,fill)
    t=np.where(mask,target,fill)
    p=np.clip((p-low)/(high-low),0,1).astype(np.float32)
    t=np.clip((t-low)/(high-low),0,1).astype(np.float32)
    with torch.inference_mode():
        return float(ms_ssim(torch.from_numpy(p)[None,None].cuda(),
                            torch.from_numpy(t)[None,None].cuda(),
                            data_range=1.0,size_average=True).item())

