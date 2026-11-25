# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Train hybrid-Drift Stage 2 for one selected Stage-1 target."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))

import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from utils.drift_loss import drift_loss
from utils.models import DriftUNet, sample_drift
from utils.paper_data import (
    DEFAULT_MANIFEST, MASK, PAPER_ROOT, feature_path,
    physics_channel_indices, require_conda_environment, samples_2d, sha256_file,
)

ARMS=("target_blur0p8",)
CONFIG_PATH=PAPER_ROOT / "configs" / "main_2d.json"
FINAL_CONFIG_PATH=PAPER_ROOT / "configs" / "final_2d.json"
SOS_CENTER=1500.0
SOS_SCALE=50.0
ATTENUATION_SCALE=0.1
FEATURE_NOISE=0.03
R_LIST=(0.02,0.05,0.2,1.0)
EMA_DECAY=0.999
LAMBDA_BLURRED_L1=10.0
TRAIN_SAMPLES=4
BLUR_SIGMA=0.8


def round2_path(arm,record):
    return PAPER_ROOT/"features_2d"/"round2_main"/arm/f"{record['sample_id']}.npz"


def config_path(arm):
    return CONFIG_PATH


class Stage2Dataset(Dataset):
    def __init__(self,inputs:np.ndarray,targets:np.ndarray,
                 indices:np.ndarray,augment:bool):
        self.inputs=inputs; self.targets=targets
        self.indices=indices; self.augment=augment
        self.mask=torch.from_numpy(MASK)
    def __len__(self): return len(self.indices)
    def __getitem__(self,item):
        index=int(self.indices[item])
        inputs=torch.from_numpy(self.inputs[index].astype(np.float32))
        targets=torch.from_numpy(self.targets[index].astype(np.float32))
        mask=self.mask[None].clone()
        if self.augment:
            rotation=int(torch.randint(0,4,()).item())
            if rotation:
                inputs=torch.rot90(inputs,rotation,(1,2))
                targets=torch.rot90(targets,rotation,(1,2))
                mask=torch.rot90(mask,rotation,(1,2))
            if bool(torch.rand(())<0.5):
                inputs=torch.flip(inputs,(2,))
                targets=torch.flip(targets,(2,))
                mask=torch.flip(mask,(2,))
            inputs[1:]+=FEATURE_NOISE*torch.randn_like(inputs[1:])
        return inputs,targets,mask


def load_arrays(arm:str,manifest_path:Path,report):
    train_records=samples_2d(("train",),manifest_path)
    validation_records=samples_2d(("validation",),manifest_path)
    records=train_records+validation_records
    selected=physics_channel_indices(2,(0,1),(0,1))
    inputs=np.empty((len(records),9,256,256),dtype=np.float16)
    targets=np.empty((len(records),2,256,256),dtype=np.float16)
    for index,record in enumerate(records):
        r2=round2_path(arm,record)
        r1=feature_path("round1",record)
        if not r2.is_file():
            raise FileNotFoundError(f"Missing {r2}")
        with np.load(r2,allow_pickle=False) as second:
            if str(second["sample_id"].item()) != record["sample_id"]:
                raise ValueError(f"Round-2 sample mismatch: {r2}")
            prediction=second["stage1_prediction"].astype(np.float32)
            channels=second["physics"].astype(np.float32)[selected]
            metadata=json.loads(str(second["metadata_json"].item()))
            expected_kind="full_train_model"
            if metadata["prediction_kind"] != expected_kind:
                raise ValueError(f"Wrong prediction kind in {r2}")
        std=channels.reshape(len(selected),-1).std(1)
        if np.any(std<=1e-12) or not np.isfinite(std).all():
            raise FloatingPointError(f"Degenerate Round-2 channel: {r2}")
        channels/=std[:,None,None]
        with np.load(r1,allow_pickle=False) as first:
            sos=first["gt_sos"].astype(np.float32)
            attenuation=first["gt_atten"].astype(np.float32)
        inputs[index]=np.concatenate([
            ((prediction-SOS_CENTER)/SOS_SCALE)[None],channels]).astype(np.float16)
        targets[index]=np.stack([
            (sos-SOS_CENTER)/SOS_SCALE,
            attenuation/ATTENUATION_SCALE]).astype(np.float16)
        if (index+1)%100==0 or index+1==len(records):
            report(f"loaded {index+1}/{len(records)} {arm} Round-2 caches")
    return records,inputs,targets,len(train_records),selected


def make_blur(sigma:float,device="cuda"):
    radius=int(np.ceil(3*sigma))
    kernel=np.exp(-0.5*(np.arange(-radius,radius+1)/sigma)**2)
    kernel/=kernel.sum()
    tensor=torch.tensor(kernel,dtype=torch.float32,device=device)
    def blur(image):
        result=F.conv2d(image,tensor.view(1,1,1,-1),padding=(0,radius))
        return F.conv2d(result,tensor.view(1,1,-1,1),padding=(radius,0))
    return blur


def save_atomic(payload:dict,path:Path) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(
        prefix=path.stem+".",suffix=".pt",dir=path.parent)
    os.close(descriptor); temporary_path=Path(temporary)
    try:
        torch.save(payload,temporary_path)
        os.replace(temporary_path,path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    require_conda_environment()
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=ARMS,default="target_blur0p8")
    parser.add_argument("--seed",type=int,choices=(0,),required=True)
    parser.add_argument("--manifest",type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument("--epochs",type=int,default=200)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    round2_index=round2_path(args.arm,{"sample_id":"index"}).with_suffix(".json")
    index_payload=json.loads(round2_index.read_text())
    if not index_payload.get("generation_complete",False):
        raise RuntimeError(f"Incomplete Round-2 cache: {round2_index}")
    if (index_payload.get("available_count"),index_payload.get("missing_count")) != (1072,0):
        raise RuntimeError(f"Unexpected Round-2 inventory: {round2_index}")
    if index_payload.get("manifest_sha256") != sha256_file(args.manifest):
        raise RuntimeError(f"Round-2/master manifest mismatch: {round2_index}")
    if index_payload.get("config_sha256") != sha256_file(config_path(args.arm)):
        raise RuntimeError(f"Round-2/config mismatch: {round2_index}")
    if index_payload.get("test_split_accessed") is not False:
        raise PermissionError(f"Invalid test provenance: {round2_index}")
    output_dir=(PAPER_ROOT / "model_weights" / "2d" / "main" /
                args.arm / "stage2_drift" / f"seed{args.seed}")
    best_path=output_dir / "best.pt"; last_path=output_dir / "last.pt"
    log_path=PAPER_ROOT / "logs" / f"stage2_drift_{args.arm}_seed{args.seed}.jsonl"
    output_dir.mkdir(parents=True,exist_ok=True)
    if best_path.is_file() and not args.resume:
        raise FileExistsError(f"Existing checkpoint: {best_path}")
    log=log_path.open("a")
    def report(message:str,**fields):
        print(message,flush=True)
        payload={"time":time.strftime("%Y-%m-%dT%H:%M:%S"),
                 "message":message,**fields}
        log.write(json.dumps(payload,sort_keys=True)+"\n"); log.flush()

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed); random.seed(args.seed)
    records,inputs,targets,ntrain,selected=load_arrays(args.arm,args.manifest,report)
    validation_count=len(records)-ntrain
    if (ntrain,validation_count)!=(952,120):
        raise RuntimeError(f"Unexpected counts: {ntrain}, {validation_count}")
    train_loader=DataLoader(
        Stage2Dataset(inputs,targets,np.arange(ntrain),True),
        batch_size=8,shuffle=True,num_workers=args.workers,pin_memory=True,
        persistent_workers=args.workers>0,
        generator=torch.Generator().manual_seed(args.seed))
    model=DriftUNet(cin=11).cuda(); ema=DriftUNet(cin=11).cuda()
    ema.load_state_dict(model.state_dict())
    for parameter in ema.parameters(): parameter.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=1e-5)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=args.epochs)
    mask_bool=torch.from_numpy(MASK>0).cuda()
    mask_float=torch.from_numpy(MASK).cuda()[None,None]
    blur=make_blur(BLUR_SIGMA)
    provenance={
        "experiment":("stage1_gdl_ablation_final_stage2"
                      if args.arm.startswith("gdl_") else
                      "stage1_target_ablation_final_stage2"),
        "arm":args.arm,"seed":args.seed,
        "round2_index":str(round2_index.resolve()),
        "round2_index_sha256":sha256_file(round2_index),
        "manifest_sha256":sha256_file(args.manifest),
        "config_sha256":sha256_file(config_path(args.arm)),
        "final_2d_config_sha256":sha256_file(FINAL_CONFIG_PATH),
        "train_sample_ids":[r["sample_id"] for r in records[:ntrain]],
        "validation_sample_ids":[r["sample_id"] for r in records[ntrain:]],
        "train_prediction_kind":"full_train_model",
        "validation_prediction_kind":"full_train_model",
        "physics_channel_indices":selected,
        "drift_supervision_target":"raw GT SoS + raw GT attenuation",
        "target_blurred_before_drift_loss":False,
        "radii":list(R_LIST),"K":TRAIN_SAMPLES,
        "blurred_l1_sigma_px":BLUR_SIGMA,
        "blurred_l1_weight":LAMBDA_BLURRED_L1,
        "blur_scope":"auxiliary ensemble-mean SoS term only; never the drift target",
        "feature_noise_sigma":FEATURE_NOISE,
        "ema":EMA_DECAY,"runtime_environment":"ut",
        "checkpoint_selection":"complete validation mean-of-4 raw-SoS MAE",
        "test_split_accessed":False,
    }
    start_epoch=0; best=float("inf")
    if args.resume and last_path.is_file():
        state=torch.load(last_path,map_location="cuda",weights_only=False)
        prior=state["provenance"]
        if (prior.get("arm") != args.arm or
                prior.get("seed") != args.seed or
                prior.get("round2_index_sha256") != sha256_file(round2_index) or
                prior.get("config_sha256") != sha256_file(config_path(args.arm))):
            raise ValueError(f"Resume configuration differs from {last_path}")
        model.load_state_dict(state["model_state"])
        ema.load_state_dict(state["ema_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        start_epoch=int(state["epoch"]); best=float(state["best_validation_mae_ms"])
    report("initialized hybrid-Drift Stage 2",arm=args.arm,seed=args.seed,
           epochs=args.epochs,train=ntrain,validation=validation_count,
           parameters=sum(p.numel() for p in model.parameters()),
           test_split_accessed=False)

    def embed(images):
        return images[:,:,mask_bool].reshape(images.shape[0],-1)

    @torch.no_grad()
    def validation_metrics():
        ema.eval(); sos_abs=0.0; attenuation_abs=0.0; pixels=0
        for local_index,index in enumerate(range(ntrain,len(records))):
            condition=torch.from_numpy(inputs[index].astype(np.float32)).cuda()
            samples=sample_drift(
                ema,condition,samples=4,
                seed=args.seed*100000+local_index)
            estimate= samples.mean(0)
            target=torch.from_numpy(targets[index].astype(np.float32)).cuda()
            sos_abs+=float((estimate[0]-target[0]).abs()[mask_bool].sum())
            attenuation_abs+=float((estimate[1]-target[1]).abs()[mask_bool].sum())
            pixels+=int(mask_bool.sum())
        return (sos_abs/pixels*SOS_SCALE,
                attenuation_abs/pixels*ATTENUATION_SCALE)

    for epoch in range(start_epoch,args.epochs):
        started=time.time(); model.train(); total_values=[]; drift_values=[]; l1_values=[]
        for condition,target,mask in train_loader:
            condition=condition.cuda(non_blocking=True)
            target=target.cuda(non_blocking=True)
            mask=mask.cuda(non_blocking=True)
            batch,_,height,width=condition.shape
            latent=torch.randn(batch,TRAIN_SAMPLES,2,height,width,device="cuda")
            repeated=condition[:,None].expand(
                -1,TRAIN_SAMPLES,-1,-1,-1).reshape(
                    batch*TRAIN_SAMPLES,-1,height,width)
            output=model(torch.cat([
                latent.reshape(batch*TRAIN_SAMPLES,2,height,width),repeated],1))
            base=torch.stack([condition[:,0],torch.zeros_like(condition[:,0])],1)
            generated=base[:,None]+output.reshape(
                batch,TRAIN_SAMPLES,2,height,width)
            embedded_generated=embed(generated.reshape(
                batch*TRAIN_SAMPLES,2,height,width)).reshape(batch,TRAIN_SAMPLES,-1)
            # The joint drift target is the raw GT tensor loaded above. Blur is
            # applied only in the separate low-frequency first-moment term.
            embedded_raw_target=embed(target).reshape(batch,1,-1)
            drift,info=drift_loss(
                embedded_generated,embedded_raw_target,R_LIST)
            mean_sos=generated[:,:,0].mean(1,keepdim=True)
            blurred_l1=((blur(mean_sos)-blur(target[:,:1])).abs()*mask).sum()/mask.sum()
            loss=drift+LAMBDA_BLURRED_L1*blurred_l1
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total_values.append(float(loss.detach()))
            drift_values.append(float(drift.detach()))
            l1_values.append(float(blurred_l1.detach())*SOS_SCALE)
            with torch.no_grad():
                for ema_parameter,model_parameter in zip(ema.parameters(),model.parameters()):
                    ema_parameter.mul_(EMA_DECAY).add_(model_parameter,alpha=1-EMA_DECAY)
                for ema_buffer,model_buffer in zip(ema.buffers(),model.buffers()):
                    ema_buffer.copy_(model_buffer)
        scheduler.step()
        evaluate=((epoch+1)%10==0 or epoch+1==args.epochs)
        fields={
            "epoch":epoch+1,"train_total":float(np.mean(total_values)),
            "train_drift":float(np.mean(drift_values)),
            "train_blurred_sos_l1_ms":float(np.mean(l1_values)),
            "elapsed_seconds":time.time()-started,
        }
        if evaluate:
            validation_sos,validation_attenuation=validation_metrics()
            fields.update({
                "validation_raw_sos_mae_ms":validation_sos,
                "validation_raw_attenuation_mae":validation_attenuation,
            })
            if validation_sos<best:
                best=validation_sos
                save_atomic({"model_state":ema.state_dict(),"epoch":epoch+1,
                             "validation_raw_sos_mae_ms":validation_sos,
                             "validation_raw_attenuation_mae":validation_attenuation,
                             "provenance":provenance},best_path)
                fields["best_saved"]=True
        fields["best_validation_mae_ms"]=best
        report(f"epoch {epoch+1:03d}/{args.epochs}",**fields)
        if (epoch+1)%10==0 or epoch+1==args.epochs:
            save_atomic({
                "model_state":model.state_dict(),"ema_state":ema.state_dict(),
                "optimizer_state":optimizer.state_dict(),
                "scheduler_state":scheduler.state_dict(),"epoch":epoch+1,
                "best_validation_mae_ms":best,"provenance":provenance,
            },last_path)
    report("hybrid-Drift Stage 2 complete",best_checkpoint=str(best_path),
           best_validation_mae_ms=best)


if __name__ == "__main__":
    main()
