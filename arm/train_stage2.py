#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Train the joint drift head from scratch with raw arm SoS targets."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import sys
from pathlib import Path

import numpy as np

PAPER = Path(__file__).resolve().parents[1]
SIM = PAPER.parent
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(PAPER))
from arm.common import ARM_REPEAT,N_ARM_VAL,N_HELDOUT
import arm.common as control



def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    args = parser.parse_args()
    breast_dir = HERE / "r2_joint_breast"
    arm_dir = HERE / "r2_joint_arm"
    if len(list(breast_dir.glob("r2_*.npz"))) != 1092:
        raise ValueError("Joint breast round-2 features are incomplete")
    if len(list(arm_dir.glob("r2_*.npz"))) != 280:
        raise ValueError("Joint arm round-2 features are incomplete")
    # The control's loader and train_head are reused verbatim. Unlike the
    # clipped control, clip=None preserves the bone GT in Stage-2 supervision.
    control.HERE = HERE
    breast_x, breast_y = control.load_r2(str(breast_dir), clip=None)
    arm_x, arm_y = control.load_r2(str(arm_dir), clip=None)
    if not np.max(arm_y[:, 0].astype(np.float32) * 50.0 + 1500.0) > 3000.0:
        raise ValueError("Arm Stage-2 labels were unexpectedly clipped")
    nb, na = len(breast_x), len(arm_x)
    x = np.concatenate([breast_x, arm_x])
    y = np.concatenate([breast_y, arm_y])
    train_idx = np.concatenate([
        np.arange(nb - N_HELDOUT),
        np.tile(nb + np.arange(na - N_ARM_VAL), ARM_REPEAT),
    ])
    val_idx = np.concatenate([
        np.arange(nb - N_HELDOUT, nb)[:12],
        (nb + np.arange(na - N_ARM_VAL, na))[:12],
    ])
    print(f"Stage 2 from random initialization: breast={nb}, arm={na}, "
          f"arm_target_max={float(arm_y[:, 0].max() * 50.0 + 1500.0):.1f} m/s", flush=True)
    control.train_head("joint_raw", x, y, train_idx, val_idx, args.epochs,
                       lambda message: print(message, flush=True))
    print("Stage-2 raw joint training complete", flush=True)


if __name__ == "__main__":
    main()
