#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate Stage-2 training conditions from one full-training Stage-1 model."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import argparse,json,os
from pathlib import Path
os.environ["USCT_FREQS"]="0.9,1.1"
os.environ["USCT_EXCL"]="63"
for k in ("USCT_DIFF","USCT_XFREQS","USCT_KLP_FRAC"):os.environ.pop(k,None)
import numpy as np
import torch
from utils import bp_features as physics
from utils.models import UNet
from utils.paper_data import PAPER_ROOT,DEFAULT_MANIFEST,samples_2d,samples_3d,feature_path,feature_path_3d,sha256_file
from utils.three_d import stage1_input
from utils.translation import augmented_stage1_input,augmented_round2_path,translated_round1_path
from utils.feature_io import load_input,cache_path,save_atomic
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pipeline',choices=('2d','raw3d','translated3d'),required=True)
    ap.add_argument('--limit',type=int)
    args=ap.parse_args()
    root=PAPER_ROOT
    if args.pipeline=='2d':
        records=samples_2d(('train','validation'))
        ckpt=root/'model_weights/2d/main/target_blur0p8/seed0/best.pt'
        config=root/'configs/main_2d.json';cin=9
        output=lambda r:cache_path('target_blur0p8',r)
    elif args.pipeline=='raw3d':
        records=samples_3d(('train','validation'))
        ckpt=root/'model_weights/3d/transfer_comparison/transfer/stage1/seed0/best.pt'
        config=root/'configs/final_3d_transfer.json';cin=9
        output=lambda r:feature_path_3d('round2',r,'transfer')
    else:
        records=samples_3d(('train','validation'))
        ckpt=root/'model_weights/3d/raw_plus_translated/stage1/seed0/best.pt'
        config=root/'configs/final_3d_translation.json';cin=17
        output=augmented_round2_path
    state=torch.load(ckpt,map_location='cpu',weights_only=False)
    model=UNet(cin=cin).cuda().eval();model.load_state_dict(state['model_state'])
    bp=physics.SeedBackprojector()
    grid=np.linspace(-physics.FOV/2,physics.FOV/2,256)
    def stack(ch):
        return np.stack([physics.resample_to_fov(ch[f][3*b+c],physics.x)
                         for b in range(2) for f in range(2) for c in range(3)]).astype(np.float32)
    checkpoint_hash=sha256_file(ckpt)
    for i,record in enumerate(records):
        if args.limit is not None and i>=args.limit:break
        dst=output(record)
        if dst.exists():
            with np.load(dst,allow_pickle=False) as z:
                meta=json.loads(str(z['metadata_json'].item()))
                if (meta.get('prediction_checkpoint_sha256')!=checkpoint_hash or
                        meta.get('training_recipe')!='full_train_stage1_no_crossfit'):
                    raise ValueError(f'Cache belongs to another training policy/checkpoint: {dst}')
            continue
        if args.pipeline=='2d':
            inputs,rec=load_input(record)
        else:
            first=feature_path_3d('round1',record)
            with np.load(first,allow_pickle=False) as z:rec=z['rec'].astype(np.complex64)
            inputs=stage1_input(record) if args.pipeline=='raw3d' else augmented_stage1_input(record)
        with torch.inference_mode():
            x=torch.from_numpy(inputs[None]).cuda()
            pred=((x[:,:1]+model(x))[0,0].cpu().numpy()*50+1500).astype(np.float32)
        raw_channels=bp(pred,grid,rec,k_lp=(250.,500.),lp_order=8)
        raw_features=stack(raw_channels);raw_resid=np.asarray(bp.last_resid,dtype=np.float32)
        payload={'sample_id':np.asarray(record['sample_id']),'split':np.asarray(record['split']),
                 'stage1_prediction':pred}
        if args.pipeline=='translated3d':
            with np.load(translated_round1_path(record),allow_pickle=False) as z:
                translated_rec=z['rec'].astype(np.complex64)
            translated=bp(pred,grid,translated_rec,k_lp=(250.,500.),lp_order=8)
            payload.update(raw_physics=raw_features,translated_physics=stack(translated),
                           raw_relative_residual=raw_resid,
                           translated_relative_residual=np.asarray(bp.last_resid,dtype=np.float32))
        else:payload.update(physics=raw_features,relative_residual=raw_resid)
        metadata={'prediction_kind':'full_train_model','test_split_accessed':False,
                  'training_recipe':'full_train_stage1_no_crossfit',
                  'prediction_checkpoint_sha256':checkpoint_hash}
        payload['metadata_json']=np.asarray(json.dumps(metadata))
        save_atomic(dst,**payload)
        print(i+1,'/',len(records),record['sample_id'],flush=True)
    count=sum(output(r).exists() for r in records)
    index={'generation_complete':count==len(records),'available_count':count,
           'missing_count':len(records)-count,'test_split_accessed':False,
           'config_sha256':sha256_file(config),'manifest_sha256':sha256_file(DEFAULT_MANIFEST),
           'training_recipe':'full_train_stage1_no_crossfit'}
    index_path=output({'sample_id':'index'}).with_suffix('.json')
    index_path.parent.mkdir(parents=True,exist_ok=True)
    index_path.write_text(json.dumps(index,indent=2)+'\n')
if __name__=='__main__':main()
