# SPDX-License-Identifier: MIT
#!/usr/bin/env python3
"""Train matched scratch/transfer hybrid-Drift Stage 2 on 3D features."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import argparse,json,os,random,tempfile,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader,Dataset
from utils.drift_loss import drift_loss
from utils.models import DriftUNet,sample_drift
from utils.paper_data import (DEFAULT_MANIFEST,MASK,PAPER_ROOT,feature_path_3d,
    require_conda_environment,samples_3d,sha256_file)
from utils.three_d import (ATTENUATION_SCALE,CONFIG_PATH,SOS_CENTER,SOS_SCALE,
    TRAINED_REGIMES,normalized_channels,verify_initialization_artifact)

R_LIST=(0.02,0.05,0.2,1.0)
MODEL_ROOT=PAPER_ROOT/"model_weights"/"3d"/"transfer_comparison"


class Stage2Dataset(Dataset):
    def __init__(self,inputs,targets,indices,augment):
        self.inputs=inputs; self.targets=targets; self.indices=indices
        self.augment=augment; self.mask=torch.from_numpy(MASK)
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
                inputs=torch.flip(inputs,(2,)); targets=torch.flip(targets,(2,))
                mask=torch.flip(mask,(2,))
        return inputs,targets,mask


def load_arrays(regime,manifest,report):
    train_records=samples_3d(("train",),manifest)
    validation_records=samples_3d(("validation",),manifest)
    records=train_records+validation_records
    inputs=np.empty((len(records),9,256,256),dtype=np.float16)
    targets=np.empty((len(records),2,256,256),dtype=np.float16)
    for index,record in enumerate(records):
        r2=feature_path_3d("round2",record,regime)
        r1=feature_path_3d("round1",record)
        with np.load(r2,allow_pickle=False) as second:
            if str(second["sample_id"].item())!=record["sample_id"]:
                raise ValueError(f"Round-2 sample mismatch: {r2}")
            prediction=second["stage1_prediction"].astype(np.float32)
            channels=normalized_channels(second["physics"])
            metadata=json.loads(str(second["metadata_json"].item()))
            expected="full_train_model"
            if metadata["prediction_kind"]!=expected or metadata["test_split_accessed"]:
                raise ValueError(f"Wrong Round-2 provenance: {r2}")
        with np.load(r1,allow_pickle=False) as first:
            sos=first["gt_sos"].astype(np.float32)
            attenuation=first["gt_atten"].astype(np.float32)
            if first["gt_sos"].dtype!=np.float16 or first["gt_atten"].dtype!=np.float16:
                raise TypeError(f"Frozen GT-cache contract failure: {r1}")
        inputs[index]=np.concatenate([
            ((prediction-SOS_CENTER)/SOS_SCALE)[None],channels]).astype(np.float16)
        targets[index]=np.stack([
            (sos-SOS_CENTER)/SOS_SCALE,
            attenuation/ATTENUATION_SCALE]).astype(np.float16)
        if (index+1)%100==0 or index+1==len(records):
            report(f"loaded {index+1}/{len(records)} {regime} Round-2 caches")
    return records,inputs,targets,len(train_records)


def make_blur(sigma,device="cuda"):
    radius=int(np.ceil(3*sigma))
    kernel=np.exp(-0.5*(np.arange(-radius,radius+1)/sigma)**2); kernel/=kernel.sum()
    tensor=torch.tensor(kernel,dtype=torch.float32,device=device)
    def blur(image):
        value=F.conv2d(image,tensor.view(1,1,1,-1),padding=(0,radius))
        return F.conv2d(value,tensor.view(1,1,-1,1),padding=(radius,0))
    return blur


def save_atomic(payload,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temporary=tempfile.mkstemp(prefix=path.stem+".",suffix=".pt",dir=path.parent)
    os.close(descriptor); temporary=Path(temporary)
    try:
        torch.save(payload,temporary); os.replace(temporary,path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    require_conda_environment()
    parser=argparse.ArgumentParser()
    parser.add_argument("--regime",choices=TRAINED_REGIMES,required=True)
    parser.add_argument("--seed",type=int,choices=(0,),required=True)
    parser.add_argument("--manifest",type=Path,default=DEFAULT_MANIFEST)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--check-only",action="store_true")
    args=parser.parse_args()
    cfg=json.loads(CONFIG_PATH.read_text()); stage=cfg["stage2_hybrid_drift"]
    epochs=int(stage["epochs"]); scheduler_tmax=int(stage["scheduler"]["T_max_epochs"])
    if epochs!=200 or scheduler_tmax!=epochs:
        raise RuntimeError("Stage-2 epoch/scheduler contract must be 200/200")
    index_path=PAPER_ROOT/"features_3d"/"round2"/args.regime/"index.json"
    index=json.loads(index_path.read_text())
    if not index["generation_complete"] or index["available_count"]!=675:
        raise RuntimeError(f"Incomplete Round-2 cache: {index_path}")
    if index["manifest_sha256"]!=sha256_file(args.manifest) or index["config_sha256"]!=sha256_file(CONFIG_PATH):
        raise ValueError("Round-2 provenance mismatch")
    if index["test_split_accessed"]:
        raise PermissionError("Invalid test provenance")
    output=MODEL_ROOT/args.regime/"stage2"/f"seed{args.seed}"
    best_path=output/"best.pt"; last_path=output/"last.pt"
    epoch80_path=output/"epoch080.pt"; final_path=output/"final.pt"
    output.mkdir(parents=True,exist_ok=True)
    if best_path.is_file() and not (args.resume or args.check_only):
        raise FileExistsError(best_path)
    log=(PAPER_ROOT/"logs"/f"train_3d_stage2_{args.regime}_seed{args.seed}.jsonl").open("a")
    def report(message,**fields):
        print(message,flush=True)
        log.write(json.dumps({"time":time.strftime("%Y-%m-%dT%H:%M:%S"),
          "message":message,**fields},sort_keys=True)+"\n"); log.flush()

    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed); random.seed(args.seed)
    records,inputs,targets,ntrain=load_arrays(args.regime,args.manifest,report)
    if (ntrain,len(records)-ntrain)!=(555,120): raise RuntimeError("Stage-2 count mismatch")
    model=DriftUNet(cin=11).cuda()
    init_path=None; init_hash=None
    if args.regime=="transfer":
        init_path=verify_initialization_artifact("stage2")
        model.load_state_dict(torch.load(init_path,map_location="cpu",weights_only=False)["model_state"])
        init_hash=sha256_file(init_path)
    ema=DriftUNet(cin=11).cuda(); ema.load_state_dict(model.state_dict())
    for parameter in ema.parameters(): parameter.requires_grad_(False)
    if args.check_only:
        condition=torch.from_numpy(inputs[0].astype(np.float32)).cuda()
        with torch.inference_mode(): result=sample_drift(ema,condition,samples=1,seed=0)
        if result.shape!=(1,2,256,256): raise RuntimeError(result.shape)
        report("check-only passed",regime=args.regime,initialization=str(init_path) if init_path else "random")
        return
    loader=DataLoader(Stage2Dataset(inputs,targets,np.arange(ntrain),True),
      batch_size=int(stage["batch_size"]),shuffle=True,num_workers=args.workers,
      pin_memory=True,persistent_workers=args.workers>0,
      generator=torch.Generator().manual_seed(args.seed))
    optimizer=torch.optim.AdamW(model.parameters(),
      lr=float(stage["learning_rate"][args.regime]),weight_decay=float(stage["weight_decay"]))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=scheduler_tmax,
      eta_min=float(stage["scheduler"]["eta_min"]))
    mask_bool=torch.from_numpy(MASK>0).cuda()
    blur=make_blur(float(stage["hybrid_blur_sigma_px"]))
    provenance={"experiment":"final_3d_transfer_stage2","regime":args.regime,"seed":args.seed,
      "upstream_stage1_seed":0,"round2_index":str(index_path.resolve()),
      "round2_index_sha256":sha256_file(index_path),
      "manifest_sha256":sha256_file(args.manifest),"config_sha256":sha256_file(CONFIG_PATH),
      "initialization":str(init_path.resolve()) if init_path else "random",
      "initialization_sha256":init_hash,"train_prediction_kind":"full_train_model",
      "validation_prediction_kind":"full_train_model",
      "drift_supervision_target":"raw GT SoS + raw GT attenuation",
      "target_blurred_before_drift_loss":False,"radii":list(R_LIST),
      "K":int(stage["training_samples"]),
      "blurred_l1_sigma_px":float(stage["hybrid_blur_sigma_px"]),
      "blurred_l1_weight":float(stage["hybrid_blurred_sos_l1_weight"]),
      "feature_noise_sigma":float(stage["feature_noise_sigma"]),
      "ema":float(stage["ema"]),"scheduler":{"type":"CosineAnnealingLR","T_max":scheduler_tmax,
        "eta_min":float(stage["scheduler"]["eta_min"])},
      "checkpoint_selection":"complete validation mean-of-4 raw-SoS MAE",
      "runtime_environment":"ut","test_split_accessed":False}
    start_epoch=0; best=float("inf")
    if args.resume:
        if not last_path.is_file(): raise FileNotFoundError(last_path)
        saved=torch.load(last_path,map_location="cuda",weights_only=False)
        if saved["provenance"]["config_sha256"]!=sha256_file(CONFIG_PATH):
            raise ValueError("Cannot resume after config change")
        model.load_state_dict(saved["model_state"]); ema.load_state_dict(saved["ema_state"])
        optimizer.load_state_dict(saved["optimizer_state"]); scheduler.load_state_dict(saved["scheduler_state"])
        if scheduler.T_max!=scheduler_tmax: raise RuntimeError("Resumed scheduler T_max mismatch")
        start_epoch=int(saved["epoch"]); best=float(saved["best_validation_mae_ms"])
    report("initialized 3D hybrid-Drift Stage 2",regime=args.regime,seed=args.seed,
      epochs=epochs,scheduler_T_max=scheduler.T_max,initialization=provenance["initialization"],
      train=ntrain,validation=len(records)-ntrain,test_split_accessed=False)

    def embed(images):
        return images[:,:,mask_bool].reshape(images.shape[0],-1)

    @torch.inference_mode()
    def validation_metrics():
        ema.eval(); sos_abs=0.0; attenuation_abs=0.0; pixels=0
        for local,index in enumerate(range(ntrain,len(records))):
            condition=torch.from_numpy(inputs[index].astype(np.float32)).cuda()
            samples=sample_drift(ema,condition,samples=4,seed=args.seed*100000+local)
            estimate=samples.mean(0)
            target=torch.from_numpy(targets[index].astype(np.float32)).cuda()
            sos_abs+=float((estimate[0]-target[0]).abs()[mask_bool].sum())
            attenuation_abs+=float((estimate[1]-target[1]).abs()[mask_bool].sum())
            pixels+=int(mask_bool.sum())
        return sos_abs/pixels*SOS_SCALE,attenuation_abs/pixels*ATTENUATION_SCALE

    K=int(stage["training_samples"]); ema_decay=float(stage["ema"])
    weight=float(stage["hybrid_blurred_sos_l1_weight"])
    for epoch in range(start_epoch,epochs):
        started=time.time(); model.train(); total_values=[]; drift_values=[]; l1_values=[]
        for condition,target,mask in loader:
            condition=condition.cuda(non_blocking=True); target=target.cuda(non_blocking=True)
            mask=mask.cuda(non_blocking=True); batch,_,height,width=condition.shape
            latent=torch.randn(batch,K,2,height,width,device="cuda")
            repeated=condition[:,None].expand(-1,K,-1,-1,-1).reshape(batch*K,-1,height,width)
            output=model(torch.cat([latent.reshape(batch*K,2,height,width),repeated],1))
            base=torch.stack([condition[:,0],torch.zeros_like(condition[:,0])],1)
            generated=base[:,None]+output.reshape(batch,K,2,height,width)
            embedded_generated=embed(generated.reshape(batch*K,2,height,width)).reshape(batch,K,-1)
            embedded_target=embed(target).reshape(batch,1,-1)
            drift,_=drift_loss(embedded_generated,embedded_target,R_LIST)
            mean_sos=generated[:,:,0].mean(1,keepdim=True)
            blurred_l1=((blur(mean_sos)-blur(target[:,:1])).abs()*mask).sum()/mask.sum()
            loss=drift+weight*blurred_l1
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            total_values.append(float(loss.detach())); drift_values.append(float(drift.detach()))
            l1_values.append(float(blurred_l1.detach())*SOS_SCALE)
            with torch.no_grad():
                for ep,mp in zip(ema.parameters(),model.parameters()):
                    ep.mul_(ema_decay).add_(mp,alpha=1-ema_decay)
                for eb,mb in zip(ema.buffers(),model.buffers()): eb.copy_(mb)
        scheduler.step(); fields={"epoch":epoch+1,
          "train_total":float(np.mean(total_values)),"train_drift":float(np.mean(drift_values)),
          "train_blurred_sos_l1_ms":float(np.mean(l1_values)),
          "learning_rate":optimizer.param_groups[0]["lr"],
          "elapsed_seconds":time.time()-started}
        if (epoch+1)%10==0 or epoch+1==epochs:
            val_sos,val_atten=validation_metrics()
            fields.update({"validation_raw_sos_mae_ms":val_sos,
              "validation_raw_attenuation_mae":val_atten})
            if val_sos<best:
                best=val_sos; fields["best_saved"]=True
                save_atomic({"model_state":ema.state_dict(),"epoch":epoch+1,
                  "validation_raw_sos_mae_ms":val_sos,
                  "validation_raw_attenuation_mae":val_atten,
                  "provenance":provenance},best_path)
            save_atomic({"model_state":model.state_dict(),"ema_state":ema.state_dict(),
              "optimizer_state":optimizer.state_dict(),"scheduler_state":scheduler.state_dict(),
              "epoch":epoch+1,"best_validation_mae_ms":best,
              "provenance":provenance},last_path)
            if epoch+1==80:
                save_atomic({"model_state":ema.state_dict(),"epoch":80,
                  "validation_raw_sos_mae_ms":val_sos,
                  "validation_raw_attenuation_mae":val_atten,
                  "provenance":provenance},epoch80_path)
        fields["best_validation_mae_ms"]=best
        report(f"epoch {epoch+1:03d}/{epochs}",**fields)
    save_atomic({"model_state":ema.state_dict(),"epoch":epochs,
      "best_validation_mae_ms":best,"provenance":provenance},final_path)
    report("3D Stage-2 training complete",regime=args.regime,seed=args.seed,
      best_checkpoint=str(best_path),best_validation_mae_ms=best)


if __name__=="__main__":
    main()
