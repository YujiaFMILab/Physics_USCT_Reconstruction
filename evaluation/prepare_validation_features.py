#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare frozen validation-only conditions for the original uncertainty study."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import argparse,json,os
from pathlib import Path
os.environ['USCT_FREQS']='0.9,1.1'
os.environ['USCT_EXCL']='63'
for k in ('USCT_DIFF','USCT_XFREQS','USCT_KLP_FRAC'):os.environ.pop(k,None)
import numpy as np
import torch
from utils import bp_features as physics
from utils.paper_data import PAPER_ROOT,feature_path_3d,samples_3d
from utils.three_d import resampled_ground_truth
from utils.translation import TranslatorUNet,augmented_round2_path
from utils.feature_io import save_atomic
from utils.spatial_inference import condition_for_case
from evaluation.evaluate_translator_spatial_paper import load_paper_case
from evaluation.run_main_test import load_unet,stack_channels
from features.generate_3d_round1 import load_rf
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    records=samples_3d(('validation',))
    if args.limit is not None:
        if args.limit<1:ap.error('--limit must be positive')
        records=records[:args.limit]
    translator=TranslatorUNet().cuda().eval()
    ckpt=torch.load(PAPER_ROOT/'model_weights/translator/rf.pt',map_location='cpu',weights_only=False)
    translator.load_state_dict(ckpt['model_state'])
    stage1=load_unet(PAPER_ROOT/'model_weights/translated_3d/stage1.pt',17)
    extractor=physics.WaterBackprojector();bp=physics.SeedBackprojector();tofr=physics.TOFRecon()
    for i,record in enumerate(records):
        first=feature_path_3d('round1',record)
        if not first.exists():
            rf,tv,dtype,peak=load_rf(Path(record['rf_path']))
            tof=tofr(rf,tv);rec=extractor.extract_rec(rf,tv).astype(np.complex64)
            channels=bp(tof,tofr.gtof,rec,k_lp=(250.,500.),lp_order=8)
            sos,aa=resampled_ground_truth(Path(record['gt_path']))
            save_atomic(first,sample_id=np.asarray(record['sample_id']),split=np.asarray('validation'),
                        tof=physics.resample_to_fov(tof,tofr.gtof).astype(np.float16),
                        physics=stack_channels(channels),rec=rec,gt_sos=sos.astype(np.float16),
                        gt_atten=aa.astype(np.float16),
                        metadata_json=np.asarray(json.dumps({'test_split_accessed':False})))
        second=augmented_round2_path(record)
        if second.exists():
            print('exists',record['sample_id'],flush=True);continue
        case=load_paper_case(record,torch.device('cuda'))
        cond,raw,translated=condition_for_case(translator,stage1,bp,case,return_features=True)
        save_atomic(second,sample_id=np.asarray(record['sample_id']),split=np.asarray('validation'),
                    stage1_prediction=(cond[0]*50+1500).astype(np.float32),
                    raw_physics=raw,translated_physics=translated,
                    metadata_json=np.asarray(json.dumps({'test_split_accessed':False,
                        'prediction_kind':'full_train_model','crossfit_fold':None,
                        'translator':'original_RF_supervised_seed0'})))
        print(i+1,'/',len(records),record['sample_id'],flush=True)
if __name__=='__main__':main()
