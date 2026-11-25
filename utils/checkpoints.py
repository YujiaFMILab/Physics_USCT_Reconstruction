# SPDX-License-Identifier: MIT
"""Frozen checkpoint loading for published inference."""
from pathlib import Path
import torch
def load_frozen_model(path: Path, cls, **kwargs):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    provenance = checkpoint.get("provenance", {})
    if provenance.get("test_split_accessed", True):
        raise PermissionError(path)
    model = cls(**kwargs).cuda().eval()
    model.load_state_dict(checkpoint["model_state"])
    model.requires_grad_(False)
    return model

