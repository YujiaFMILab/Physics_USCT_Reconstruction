# SPDX-License-Identifier: MIT
"""Round-1 features for the simulated ARM set — breast-pipeline conventions.

Deliberately NO amplitude calibration (amp_calib is a property of the
collaborator's real ring; this study is sim-vs-sim generalization) and the same
19-channel layout the breast stage-1 consumes: TOF + two demodulation banks
(k_lp 250/500) x 3 freqs x [Re, Im, |B|].

Arm files store 64 Tx directly (no [::4]); time is saved at 12 MHz, so the
standard [::2] -> 6 MHz decimation applies.

Resumable. Run: python gen_arm_features.py
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import sys, time, json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np, scipy.io as sio

HERE = Path(__file__).parent
SIM = HERE.parent
import os
os.environ["USCT_FREQS"]="0.9,1.1,1.3"
sys.path.insert(0,str(HERE.parent))
from utils import bp_features as BF
from utils.bp_features import WaterBackprojector,SeedBackprojector,TOFRecon,resample_to_fov

SRC = Path(os.environ.get('USCT_ARM_RF', str(HERE.parent/'data/arm_2D/train')))
OUT = HERE/'features'; OUT.mkdir(exist_ok=True)
(HERE/'logs').mkdir(exist_ok=True)
LOG = open(HERE/'logs/gen_arm.log', 'a')
def log(m):
    print(m); LOG.write(m+'\n'); LOG.flush()


def list_slices():
    out = []
    for gtf in sorted(SRC.glob('gt_slice2D_arm_*.mat')):
        rff = gtf.parent/gtf.name.replace('gt_slice2D_arm_', 'kWave2D_arm_')
        if rff.exists():
            out.append((str(rff), str(gtf)))
    return out


def load_rf(rff):
    d = sio.loadmat(rff)
    rf = d['full_dataset'][::2].astype(np.float32)     # (1081,256,64) @6 MHz
    tv = d['time'].ravel().astype(np.float64)[::2]
    return rf, tv


def main():
    slices = list_slices()
    log(f'=== gen_arm_features: {len(slices)} slices ===')
    json.dump(slices, open(OUT/'slices.json', 'w'))
    wbp, sbp, tofr = WaterBackprojector(), SeedBackprojector(), TOFRecon()
    gt_grid = (np.arange(800)-799/2)*290e-6
    pool = ThreadPoolExecutor(1); fut = None
    t0 = time.time(); done = 0
    for si, (rff, gtf) in enumerate(slices):
        fout = OUT/f'arm_{si:04d}.npz'
        if fout.exists():
            continue
        if fut is None:
            fut = pool.submit(load_rf, rff)
        rf, tv = fut.result(); fut = None
        for sj in range(si+1, len(slices)):
            if not (OUT/f'arm_{sj:04d}.npz').exists():
                fut = pool.submit(load_rf, slices[sj][0]); break
        tof = tofr(rf, tv)
        REC = wbp.extract_rec(rf, tv)
        chs = sbp(tof, tofr.gtof, REC, k_lp=(250., 500.))
        g18 = np.stack([resample_to_fov(ch[3*ki+c], BF.x)
                        for ki in range(2) for ch in chs for c in range(3)]).astype(np.float32)
        d = sio.loadmat(gtf)
        np.savez_compressed(fout,
                            tof=resample_to_fov(tof, tofr.gtof).astype(np.float16),
                            g=g18,
                            gt=resample_to_fov(d['gt_sos_slice'].astype(np.float64), gt_grid).astype(np.float16),
                            atten=resample_to_fov(d['gt_atten_slice'].astype(np.float64), gt_grid).astype(np.float16),
                            rff=rff)
        done += 1
        if done % 20 == 0 or done <= 2:
            el = time.time()-t0
            log(f'[{si+1}/{len(slices)}] {el:.0f}s ({el/done:.1f}s/slice)')
    log('=== gen_arm_features complete ===')


if __name__ == '__main__':
    main()
