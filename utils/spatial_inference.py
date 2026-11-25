# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Frozen image pipeline with a live RF translator."""
import numpy as np
import torch
from utils import bp_features as physics
from utils.differentiable_translation import translated_receiver_data
from utils.implicit_helmholtz import complex_backprojection,embed_seed_torch,feature_stack,normalized_selected
from utils.three_d import SELECTED_CHANNELS,SOS_CENTER,SOS_SCALE

@torch.no_grad()
def condition_for_case(translator, stage1, backprojector, case: dict,
                       return_features: bool = False):
    rec, _ = translated_receiver_data(
        translator, case["x3"], case["keep"], case["full"], case["time"],
        batch_size=8, activation_checkpoint=False)
    grid = np.linspace(-physics.FOV / 2, physics.FOV / 2, physics.NPIX)
    first_seed = embed_seed_torch(case["tof"], grid)
    first_field = complex_backprojection(backprojector, first_seed, rec)
    first_features = feature_stack(backprojector, first_field)
    first_input = torch.cat([
        ((case["tof"] - SOS_CENTER) / SOS_SCALE)[None],
        normalized_selected(case["raw_features"], SELECTED_CHANNELS),
        normalized_selected(first_features, SELECTED_CHANNELS),
    ], 0)[None]
    first_prediction = (first_input[:, :1] + stage1(first_input))[0, 0]
    second_seed = embed_seed_torch(first_prediction * SOS_SCALE + SOS_CENTER, grid)
    raw_field = complex_backprojection(backprojector, second_seed, case["raw_rec"])
    translated_field = complex_backprojection(backprojector, second_seed, rec)
    raw_second = feature_stack(backprojector, raw_field)
    translated_second = feature_stack(backprojector, translated_field)
    condition = torch.cat([
        first_prediction[None],
        normalized_selected(raw_second, SELECTED_CHANNELS),
        normalized_selected(translated_second, SELECTED_CHANNELS),
    ], 0)[None]
    value=condition[0].cpu().numpy().astype(np.float32)
    if return_features:
        return value,raw_second.cpu().numpy().astype(np.float32),translated_second.cpu().numpy().astype(np.float32)
    return value

