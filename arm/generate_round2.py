# SPDX-License-Identifier: MIT
"""Round-2 features for the two-stage generalization matrix.

The drift head is conditioned on [stage-1 prediction, round-2 backprojection AT
that prediction], so each training config needs its own round-2 set:
  --domain arm    --s1 <ckpt>   : REC re-extracted from the arm RF (~4 s/slice)
  --domain breast --s1 <ckpt>   : REC reused from bp_data slice_*.npz 'rec'

Output npz per slice: pred (fp16), g (18ch fp32), gt, atten — same keys the
drift trainers expect. Arm gt is UNCLIPPED here; clipping happens in training.

Run: python gen_r2_matrix.py --domain arm --s1 model_weights/stage1_arm_only.pt --out r2_armonly_arm
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import sys, time, argparse
from pathlib import Path
import numpy as np, torch, scipy.io as sio

HERE = Path(__file__).parent
SIM = HERE.parent
import os
os.environ["USCT_FREQS"]="0.9,1.1,1.3"
sys.path.insert(0,str(HERE.parent))
from utils import bp_features as BF
from utils.bp_features import WaterBackprojector,SeedBackprojector,TOFRecon,resample_to_fov
from utils.models import UNet,WIDTHS
from arm.common import SEL,FEAT,MODELS

DEV = 'cuda'
G256 = np.linspace(-BF.FOV/2, BF.FOV/2, 256)


def s1_predict(s1, tof256, g18):
    g = g18[SEL]
    g = g/(g.reshape(len(SEL), -1).std(1)[:, None, None]+1e-12)
    with torch.no_grad():
        X = np.concatenate([((tof256-1500)/50)[None], g]).astype(np.float32)
        return tof256 + 50*s1(torch.from_numpy(X[None]).to(DEV))[0, 0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--domain', required=True, choices=['arm', 'breast'])
    ap.add_argument('--s1', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=0)
    a = ap.parse_args()
    OUT = HERE/a.out; OUT.mkdir(exist_ok=True)
    s1 = UNet(cin=1+len(SEL), widths=WIDTHS).to(DEV)
    p = Path(a.s1)
    s1.load_state_dict(torch.load(p if p.is_absolute() else HERE/p, weights_only=True))
    s1.eval()
    sbp = SeedBackprojector()
    t0 = time.time(); done = 0

    if a.domain == 'arm':
        from arm.generate_round1 import list_slices, load_rf
        wbp, tofr = WaterBackprojector(), TOFRecon()
        slices = list_slices()
        if a.n: slices = slices[:a.n]
        for si, (rff, gtf) in enumerate(slices):
            fout = OUT/f'r2_{si:04d}.npz'
            if fout.exists(): continue
            z = np.load(Path(os.environ.get('USCT_ARM_FEATURES',str(HERE/'features')))/f'arm_{si:04d}.npz')
            rf, tv = load_rf(rff)
            REC = wbp.extract_rec(rf, tv); del rf
            pred = s1_predict(s1, z['tof'].astype(np.float32), z['g'].astype(np.float32))
            chs2 = sbp(pred.astype(np.float64), G256, REC, k_lp=(250., 500.))
            g18 = np.stack([resample_to_fov(ch[3*ki+c], BF.x)
                            for ki in range(2) for ch in chs2 for c in range(3)]).astype(np.float32)
            np.savez_compressed(fout, pred=pred.astype(np.float16), g=g18,
                                gt=z['gt'], atten=z['atten'])
            done += 1
            if done % 20 == 0: print(f'[{si+1}/{len(slices)}] {(time.time()-t0)/done:.1f}s/sl', flush=True)
    else:
        files = sorted(FEAT.glob('slice_*.npz'))
        if a.n: files = files[:a.n]
        for si, f in enumerate(files):
            fout = OUT/f'r2_{si:04d}.npz'
            if fout.exists(): continue
            z = np.load(f)
            zh = np.load(FEAT/f'hf_{si:04d}.npz')
            zr = np.load(FEAT/f'r2n_{si:04d}.npz')          # for atten
            g18 = np.concatenate([z['g'].astype(np.float32), zh['g'].astype(np.float32)])
            pred = s1_predict(s1, z['tof'].astype(np.float32), g18)
            REC = z['rec'].astype(np.complex128)
            chs2 = sbp(pred.astype(np.float64), G256, REC, k_lp=(250., 500.))
            g2 = np.stack([resample_to_fov(ch[3*ki+c], BF.x)
                           for ki in range(2) for ch in chs2 for c in range(3)]).astype(np.float32)
            np.savez_compressed(fout, pred=pred.astype(np.float16), g=g2,
                                gt=z['gt'], atten=zr['atten'])
            done += 1
            if done % 50 == 0: print(f'[{si+1}/{len(files)}] {(time.time()-t0)/done:.1f}s/sl', flush=True)
    print('r2 generation complete ->', OUT)


if __name__ == '__main__':
    main()
