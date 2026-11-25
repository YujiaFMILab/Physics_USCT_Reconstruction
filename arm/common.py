# SPDX-License-Identifier: MIT
"""Shared arm dataset/training contracts; raw-target joint run only."""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
from pathlib import Path
import os,sys,time,json
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from utils.models import UNet,DriftUNet,WIDTHS,sample_drift
from utils.paper_data import MASK
from utils.drift_loss import drift_loss
HERE=Path(__file__).resolve().parent
FEAT=Path(os.environ.get("USCT_ARM_BREAST_FEATURES",str(ROOT/"data/arm_breast_features")))
MODELS=HERE/"model_weights"
SEL=[0,1,3,4,9,10,12,13]
GT_BLUR_V2=0.8
LAM_GDL=2.0
N_HELDOUT=48
N_ARM_VAL=30
ARM_REPEAT=4
ATT_SCALE=0.1
DEV="cuda"
EMA_DECAY=0.999
R_LIST=(0.02,0.05,0.2,1.0)
LAM=10.0
KTR=4
def drift_sample(model,cond,K=4,seed=None):
    return sample_drift(model,cond,samples=K,seed=seed)
def make_blur():
    r=3
    k=np.exp(-.5*(np.arange(-r,r+1)/.8)**2);k/=k.sum()
    kt=torch.tensor(k,dtype=torch.float32,device=DEV)
    def blur(x):
        return F.conv2d(F.conv2d(x,kt.view(1,1,1,-1),padding=(0,r)),
                        kt.view(1,1,-1,1),padding=(r,0))
    return blur
class BPDS(Dataset):
    def __init__(self,X,Y,idx,augment):
        self.X,self.Y,self.idx,self.aug=X,Y,idx,augment
    def __len__(self):return len(self.idx)
    def __getitem__(self,i):
        k=self.idx[i];x=torch.from_numpy(self.X[k].astype(np.float32))
        y=torch.from_numpy(self.Y[k].astype(np.float32))
        if y.ndim==2:y=y[None]
        m=torch.from_numpy(MASK)[None].clone()
        if self.aug:
            r=np.random.randint(4)
            x,y,m=(torch.rot90(a,r,(-2,-1)) for a in (x,y,m))
            if np.random.rand()<.5:x,y,m=(torch.flip(a,(-1,)) for a in (x,y,m))
        return x,y,m
class RefDS(BPDS):
    def __getitem__(self,i):
        x,y,m=super().__getitem__(i)
        if self.aug:x[1:]+=.03*torch.randn_like(x[1:])
        return x,y,m
def load_all_v2():
    files=sorted(FEAT.glob("slice_*.npz"))
    if len(files)!=1092:raise ValueError("Arm experiment requires its original 1092 breast feature maps")
    X,Y=[],[]
    for i,p in enumerate(files):
        with np.load(p) as z,np.load(FEAT/f"hf_{i:04d}.npz") as zh:
            tof=(z["tof"].astype(np.float32)-1500)/50
            groups=[]
            for g in (z["g"].astype(np.float32),zh["g"].astype(np.float32)):
                groups.append(g/(g.reshape(9,-1).std(1)[:,None,None]+1e-12))
            gt=gaussian_filter(z["gt"].astype(np.float32),.8)
        X.append(np.concatenate([tof[None],*groups]).astype(np.float16))
        Y.append(((gt-1500)/50).astype(np.float16))
    return np.stack(X),np.stack(Y)
def load_r2(dirname, clip=None):
    X, Y = [], []
    for f in sorted((HERE/dirname).glob('r2_*.npz')):
        z = np.load(f)
        pred = (z['pred'].astype(np.float32)-1500.0)/50.0
        g = z['g'].astype(np.float32)[SEL]
        g = g/(g.reshape(len(SEL), -1).std(1)[:, None, None]+1e-12)
        gt = z['gt'].astype(np.float32)
        if clip: gt = np.minimum(gt, clip)
        X.append(np.concatenate([pred[None], g]).astype(np.float16))
        Y.append(np.stack([(gt-1500.0)/50.0,
                           z['atten'].astype(np.float32)/ATT_SCALE]).astype(np.float16))
    return np.stack(X), np.stack(Y)


def train_head(tag, X, Y, tr_idx, va_idx, epochs, log):
    torch.manual_seed(0); np.random.seed(0)
    tr = DataLoader(RefDS(X, Y, tr_idx, True), batch_size=8, shuffle=True,
                    num_workers=4, pin_memory=True, persistent_workers=True)
    va_sub = va_idx[np.linspace(0, len(va_idx)-1, min(8, len(va_idx))).astype(int)]
    cin = 2+X.shape[1]
    model = DriftUNet(cin=cin).to(DEV)
    ema = DriftUNet(cin=cin).to(DEV); ema.load_state_dict(model.state_dict())
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    mten = torch.from_numpy(MASK).to(DEV) > 0
    blur = make_blur()
    def embed(x): return x[:, :, mten].reshape(x.shape[0], -1)
    def seval():
        ema.eval(); ms = []
        for si in va_sub:
            cond = torch.from_numpy(X[si].astype(np.float32)).to(DEV)
            xs = drift_sample(ema, cond, K=4, seed=int(si))
            gt = torch.from_numpy(Y[si][0].astype(np.float32)).to(DEV)
            ms.append((xs[:, 0].mean(0)-gt)[mten].abs().mean().item()*50)
        return np.mean(ms)
    best = np.inf
    for ep in range(epochs):
        model.train(); t = time.time()
        for Xb, Yb, mb in tr:
            Xb, Yb, mb = Xb.to(DEV), Yb.to(DEV), mb.to(DEV)
            B, _, H, W = Xb.shape
            z = torch.randn(B, KTR, 2, H, W, device=DEV)
            c = Xb[:, None].expand(-1, KTR, -1, -1, -1).reshape(B*KTR, -1, H, W)
            out = model(torch.cat([z.reshape(B*KTR, 2, H, W), c], 1))
            base = torch.stack([Xb[:, 0], torch.zeros_like(Xb[:, 0])], 1)
            x = base[:, None] + out.reshape(B, KTR, 2, H, W)
            gen = embed(x.reshape(B*KTR, 2, H, W)).reshape(B, KTR, -1)
            pos = embed(Yb).reshape(B, 1, -1)
            d_loss, _ = drift_loss(gen, pos, R_LIST)
            mean_sos = x[:, :, 0].mean(1, keepdim=True)
            l1b = ((blur(mean_sos)-blur(Yb[:, :1])).abs()*mb).sum()/mb.sum()
            loss = d_loss + LAM*l1b
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(EMA_DECAY).add_(pm, alpha=1-EMA_DECAY)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
        sched.step()
        if (ep+1) % 10 == 0 or ep+1 == epochs:
            s = seval(); tg = ''
            if s < best:
                best = s
                (HERE/'model_weights').mkdir(exist_ok=True)
                torch.save(ema.state_dict(), HERE/f'model_weights/drift_{tag}.pt')
                tg = ' *saved*'
            log(f'[{tag}] ep{ep+1:03d} sampled MAE {s:.3f} best {best:.3f} '
                f'({time.time()-t:.0f}s/ep){tg}')
    log(f'[{tag}] best {best:.3f} -> model_weights/drift_{tag}.pt')

