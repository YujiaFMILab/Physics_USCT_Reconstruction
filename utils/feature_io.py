# SPDX-License-Identifier: MIT
"""Inference feature I/O; no training-fold logic."""
import json,os,tempfile
from pathlib import Path
import numpy as np
from utils.paper_data import PAPER_ROOT,feature_path,physics_channel_indices
def cache_path(arm,record):
    return PAPER_ROOT/"features_2d"/"round2_main"/arm/f"{record['sample_id']}.npz"
def load_input(record:dict):
    path=feature_path("round1",record)
    selected=physics_channel_indices(2,(0,1),(0,1))
    with np.load(path,allow_pickle=False) as cache:
        if str(cache["sample_id"].item()) != record["sample_id"]:
            raise ValueError(f"Sample mismatch: {path}")
        tof=cache["tof"].astype(np.float32)
        channels=cache["physics"].astype(np.float32)[selected]
        rec=cache["rec"]
        if rec.dtype not in (np.dtype(np.complex64),np.dtype(np.complex128)):
            raise TypeError(f"Frequency-domain RF precision failure: {path}")
        rec=rec.astype(np.complex64,copy=False)
    std=channels.reshape(len(selected),-1).std(1)
    if np.any(std<=1e-12) or not np.isfinite(std).all():
        raise FloatingPointError(f"Degenerate Round-1 channel: {path}")
    channels/=std[:,None,None]
    inputs=np.concatenate([((tof-1500.0)/50.0)[None],channels]).astype(np.float32)
    return inputs,rec


def save_atomic(path:Path,**arrays) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(
        prefix=path.stem+".",suffix=".npz",dir=path.parent)
    os.close(descriptor); temporary_path=Path(temporary)
    try:
        np.savez_compressed(temporary_path,**arrays)
        os.replace(temporary_path,path)
    finally:
        temporary_path.unlink(missing_ok=True)

