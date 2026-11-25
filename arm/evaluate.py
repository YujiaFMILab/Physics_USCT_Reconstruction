#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Evaluate the raw-target joint arm model on its fixed 30 validation slices."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import sys,json,argparse
from pathlib import Path
import numpy as np
import torch
from pytorch_msssim import ms_ssim
from scipy.ndimage import binary_fill_holes
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.models import DriftUNet
from utils.inference import d4_median
from utils.paper_data import MASK
HERE=Path(__file__).resolve().parent
SEL=[0,1,3,4,9,10,12,13]
def raw_ms(pred,gt,valid):
    p=np.where(valid,pred,1500).astype(np.float32)
    g=np.where(valid,gt,1500).astype(np.float32)
    with torch.inference_mode():
        return float(ms_ssim(torch.from_numpy((p-1200)/2800)[None,None],
                             torch.from_numpy((g-1200)/2800)[None,None],
                             data_range=1.).item())
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prediction-dir',type=Path,
                        help='Frozen inference NPZs named arm_0250.npz through arm_0279.npz')
    parser.add_argument('--gt-dir',type=Path,
                        help='Original simulation MAT directory; used with --prediction-dir')
    args=parser.parse_args()
    if args.prediction_dir and args.gt_dir is None:
        parser.error('--prediction-dir requires --gt-dir')
    if args.prediction_dir is None:
        model=DriftUNet(cin=11).cuda().eval()
        model.load_state_dict(torch.load(ROOT/'model_weights/arm/stage2.pt',map_location='cpu',weights_only=True))
    split=json.loads((HERE/'arm_split.json').read_text())
    rows=[];fov=MASK>0;examples={}
    for i in range(250,280):
        if args.prediction_dir:
            from utils.three_d import resampled_ground_truth
            with np.load(args.prediction_dir/f'arm_{i:04d}.npz',allow_pickle=False) as z:
                ps=z['sos'].astype(np.float32)
            candidates=list(args.gt_dir.glob(f'gt_slice2D_arm_arm{i+1:04d}.mat'))
            if len(candidates)!=1:raise FileNotFoundError(f'GT for arm {i}')
            gt,_=resampled_ground_truth(candidates[0])
        else:
            with np.load(HERE/'r2_joint_arm'/f'r2_{i:04d}.npz',allow_pickle=False) as z:
                pred=z['pred'].astype(np.float32)
                channels=z['g'].astype(np.float32)[SEL];gt=z['gt'].astype(np.float32)
            channels/=channels.reshape(8,-1).std(1)[:,None,None]+1e-12
            cond=np.concatenate([((pred-1500)/50)[None],channels]).astype(np.float32)
            ps,pa,ss,aa=d4_median(model,cond,i*8)
        bone=binary_fill_holes(gt>1700);valid=fov&~bone
        rows.append({'arm_index':i,'source_map_index':split['val_src'][i-250],
                     'raw_sos_mae_ms':float(np.abs(ps[fov]-gt[fov]).mean()),
                     'raw_ms_ssim':raw_ms(ps,gt,fov),
                     'bone_region_mae_ms':float(np.abs(ps[fov&bone]-gt[fov&bone]).mean()),
                     'nonbone_mae_ms':float(np.abs(ps[valid]-gt[valid]).mean()),
                     'bone_masked_ms_ssim':raw_ms(ps,gt,valid)})
        if i in (250,255,267,279):
            examples[f'arm_{i}_gt']=gt;examples[f'arm_{i}_sos']=ps
    summary={k:float(np.mean([r[k] for r in rows])) for k in rows[0]
             if k not in ('arm_index','source_map_index')}
    (HERE/'evaluation_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (HERE/'evaluation_per_case.json').write_text(json.dumps(rows,indent=2)+'\n')
    np.savez_compressed(HERE/'arm_examples.npz',**examples)
    print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
