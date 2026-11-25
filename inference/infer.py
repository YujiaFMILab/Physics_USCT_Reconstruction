#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""RF MAT/NPZ -> frozen Stage-1/Stage-2 reconstruction and uncertainty maps."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import argparse,json,os
from pathlib import Path
import numpy as np
import torch
from utils.models import UNet,DriftUNet,sample_drift
from utils.paper_data import physics_channel_indices
from utils.inference import d4_median
def state_dict(path):
    ckpt=torch.load(path,map_location="cpu",weights_only=False)
    state=ckpt.get("model_state",ckpt)
    return state
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input",type=Path,required=True)
    ap.add_argument("--stage1",type=Path,required=True)
    ap.add_argument("--stage2",type=Path)
    ap.add_argument("--translator",type=Path,
                    help="Use the 17-channel raw+translated consumer on 3D RF")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--modality",choices=("2d","3d","preprocessed"),default="preprocessed")
    ap.add_argument("--frequencies",default="0.9,1.1")
    ap.add_argument("--seed",type=int,default=0)
    ap.add_argument("--tta",action="store_true")
    args=ap.parse_args()
    if args.translator and (args.modality!="3d" or args.stage2 is None):
        ap.error("Translated inference requires --modality 3d and --stage2")
    if args.translator and args.frequencies!="0.9,1.1":
        ap.error("The frozen translated model requires --frequencies 0.9,1.1")
    os.environ["USCT_FREQS"]=args.frequencies
    os.environ["USCT_EXCL"]="63"
    for key in ("USCT_DIFF","USCT_XFREQS","USCT_KLP_FRAC"):os.environ.pop(key,None)
    from utils import bp_features as physics
    if args.modality=="preprocessed":
        with np.load(args.input,allow_pickle=False) as z:
            raw=z["rf"]
            if raw.dtype not in (np.float32,np.float64):
                raise TypeError("RF must be stored in float32 or float64")
            rf=raw.astype(np.float32)
            tv=z["time"].astype(np.float64)
    else:
        if args.modality=="2d":
            from features.generate_2d_round1 import load_rf
        else:
            from features.generate_3d_round1 import load_rf
        rf,tv,_,_=load_rf(args.input)
    if rf.shape!=(1081,256,64) or not np.isfinite(rf).all():
        raise ValueError(f"Expected finite RF [1081,256,64], got {rf.shape}")
    if not torch.cuda.is_available():raise RuntimeError("The physics path requires CUDA")
    selected=physics_channel_indices(len(physics.FREQS),(0,1),(0,1))
    # Arm features use three bands while the network selects 0.9/1.1 MHz.
    if len(physics.FREQS)==3:selected=[0,1,3,4,9,10,12,13]
    def stack(channels):
        raw=np.stack([physics.resample_to_fov(channels[f][3*b+c],physics.x)
                      for b in range(2) for f in range(len(physics.FREQS)) for c in range(3)]).astype(np.float32)[selected]
        scale=raw.reshape(len(raw),-1).std(1)
        if np.any(scale<=1e-12):raise FloatingPointError("Degenerate RF feature")
        return raw/(scale[:,None,None]+1e-12)
    model=UNet(cin=17 if args.translator else 9).cuda().eval()
    model.load_state_dict(state_dict(args.stage1))
    extractor=physics.WaterBackprojector()
    bp=physics.SeedBackprojector();tofr=physics.TOFRecon()
    tof=tofr(rf,tv);rec=extractor.extract_rec(rf,tv).astype(np.complex64)
    first=bp(tof,tofr.gtof,rec,k_lp=(250.,500.))
    # Match the frozen feature cache convention (RF itself remains float32).
    tof256=physics.resample_to_fov(tof,tofr.gtof).astype(np.float16).astype(np.float32)
    if args.translator:
        from utils.translation import (TranslatorUNet,load_rf_array,SOURCE_T0,
            SOURCE_T1,TIME_DECIMATION,TX_SKIP,dead_transmitters,acquisition_scale)
        from utils.spatial_inference import condition_for_case
        raw,times,_=load_rf_array(args.input)
        crop=raw[SOURCE_T0:SOURCE_T1]
        dead=dead_transmitters(crop)|TX_SKIP
        keep=np.asarray([i for i in range(64) if i not in dead],dtype=np.int16)
        if len(keep)<32:raise ValueError("Too few usable transmitters")
        scale=acquisition_scale(crop,keep)
        x3=np.ascontiguousarray(crop[:,:,keep].transpose(2,1,0)[:,:,::2]/np.float32(scale))
        raw_features=np.stack([physics.resample_to_fov(first[f][3*b+c],physics.x)
                              for b in range(2) for f in range(2) for c in range(3)]).astype(np.float32)
        translator=TranslatorUNet().cuda().eval()
        translator.load_state_dict(state_dict(args.translator))
        case={"x3":torch.from_numpy(x3[:,None]).cuda(),"keep":keep,
              "full":torch.from_numpy(np.ascontiguousarray(raw[::2]/np.float32(scale))).cuda(),
              "time":times[::2],"tof":torch.from_numpy(tof256).cuda(),
              "raw_features":torch.from_numpy(raw_features).cuda(),
              "raw_rec":torch.from_numpy(rec.astype(np.complex64)).cuda()}
        cond=condition_for_case(translator,model,bp,case)
        p1=cond[0]*50+1500
    else:
        x=np.concatenate([((tof256-1500)/50)[None],stack(first)]).astype(np.float32)
        with torch.inference_mode():
            tensor=torch.from_numpy(x[None]).cuda()
            p1=((tensor[:,:1]+model(tensor))[0,0].cpu().numpy()*50+1500).astype(np.float32)
    result={"sos":p1.astype(np.float32),"tof":tof256}
    if args.stage2:
        head=DriftUNet(cin=19 if args.translator else 11).cuda().eval()
        head.load_state_dict(state_dict(args.stage2))
        grid=np.linspace(-physics.FOV/2,physics.FOV/2,256)
        if not args.translator:
            second=bp(p1.astype(np.float64),grid,rec,k_lp=(250.,500.))
            cond=np.concatenate([((p1-1500)/50)[None],stack(second)]).astype(np.float32)
        if args.tta:
            ps,pa,ss,aa=d4_median(head,cond,args.seed*8)
        else:
            samples=sample_drift(head,torch.from_numpy(cond).cuda(),samples=1,seed=args.seed).cpu().numpy()
            ss=samples[:,0]*50+1500;aa=samples[:,1]*.1;ps=ss[0];pa=aa[0]
        result.update(sos=ps.astype(np.float32),attenuation=pa.astype(np.float32),
                      sos_uncertainty=ss.std(0).astype(np.float32),
                      attenuation_uncertainty=aa.std(0).astype(np.float32))
    result["result_json"]=np.asarray(json.dumps({
        "stage1":str(args.stage1),"stage2":str(args.stage2),
        "inference":"D4 median" if args.tta else "single latent",
        "input":str(args.input),"seed":args.seed}))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.output,**result)
    print(args.output)
if __name__=="__main__":main()
