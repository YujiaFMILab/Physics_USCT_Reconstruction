# SPDX-License-Identifier: MIT
"""Prepare arm SoS maps for k-Wave simulation on OUR ring geometry.

Source: arm_train_speed.mat — 7153 maps, 480x480, water = 1500.0 exactly,
SoS 1333-3703 (fat / muscle / skin / BONE with marrow). No dx in the file; the
source paper states a ~22 cm ring and a 480x480 operator grid, so
ARM_DX = 220/480 = 0.458 mm is INFERRED (median object then ~87 mm — adult
upper arm). Kept as an explicit parameter.

For each selected map:
  * resample 480^2 @ ARM_DX -> our 800^2 @ 290 um grid (bilinear, physical
    coordinates, water fill outside)
  * synthesize density and attenuation from SoS (only SoS is provided):
      water         rho 1000,  alpha 0.002
      soft (<1650)  rho 950 + 0.77*(sos-1450)   [fat ~950, muscle ~1050]
                    alpha 0.45
      bone (>=1650) rho 1900, alpha 6.0         [dB/MHz/cm at 1 MHz, y~1 units]
  * smooth sigma 1.5 px (tames Gibbs at
    the bone step under the k-space method)
  * save input mat (cMap/rhoMap/aaMap, single) for MATLAB + gt mat with the
    UNCLIPPED SoS (bone label clipping happens at training time, not here)

Selection: fixed-seed permutation of the 7153; first 250 = train, next 30 = val
(recorded in arm_split.json).

Run: python prep_arm_maps.py
"""

import sys as _sys
from pathlib import Path as _Path
_RELEASE_ROOT = _Path(__file__).resolve().parents[1]
if str(_RELEASE_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_RELEASE_ROOT))
import json
import os
from pathlib import Path
import h5py
import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter, map_coordinates

HERE = Path(__file__).parent
OUT = Path(os.environ.get('USCT_ARM_MAP_OUTPUT', str(HERE.parent/'data/arm_2D')))
(OUT/'inputs').mkdir(parents=True, exist_ok=True)
(OUT/'train').mkdir(exist_ok=True)

ARM_DX = 0.220/480          # m; INFERRED (see docstring)
OUR_DX = 290e-6
N_GRID = 800
N_TRAIN, N_VAL = 250, 30

rng = np.random.default_rng(20260810)
perm = rng.permutation(7153)
sel = perm[:N_TRAIN+N_VAL]
json.dump(dict(arm_dx_mm=ARM_DX*1e3, note='dx inferred: ~22cm ring / 480 grid',
               train_src=[int(x) for x in sel[:N_TRAIN]],
               val_src=[int(x) for x in sel[N_TRAIN:]]),
          open(HERE/'arm_split.json', 'w'), indent=1)

g_src = (np.arange(480)-479/2)*ARM_DX
g_our = (np.arange(N_GRID)-(N_GRID-1)/2)*OUR_DX
CI = np.interp(g_our, g_src, np.arange(480), left=-1, right=-1)
GI, GJ = np.meshgrid(CI, CI, indexing='ij')
inside = (GI >= 0) & (GJ >= 0)

with h5py.File(Path(os.environ['USCT_ARM_SOURCE_MAPS']), 'r') as h:
    ds = h['sos']
    for k, src in enumerate(sel):
        pid = f'arm{k+1:04d}'
        fin = OUT/'inputs'/f'{pid}_input.mat'
        fgt = OUT/'train'/f'gt_slice2D_arm_{pid}.mat'
        if fin.exists() and fgt.exists():
            continue
        sos = np.array(ds[:, :, int(src)], dtype=np.float64)
        # synthesize at SOURCE resolution, then resample all three consistently
        soft = sos < 1650
        rho = np.where(soft, 950 + 0.77*(sos-1450), 1900.0)
        rho[sos == 1500.0] = 1000.0
        aa = np.where(soft, 0.45, 6.0)
        aa[sos == 1500.0] = 0.002
        def emb(img, fill):
            o = np.full((N_GRID, N_GRID), fill)
            o[inside] = map_coordinates(img, [GI[inside], GJ[inside]],
                                        order=1, mode='nearest')
            return gaussian_filter(o, 1.5)
        cMap = emb(sos, 1500.0); rhoMap = emb(rho, 1000.0); aaMap = np.maximum(emb(aa, 0.002), 0.001)
        sio.savemat(fin, dict(cMap=cMap.astype(np.float32),
                              rhoMap=rhoMap.astype(np.float32),
                              aaMap=aaMap.astype(np.float32),
                              arm_src_index=int(src)), do_compression=True)
        sio.savemat(fgt, dict(gt_sos_slice=cMap.astype(np.float32),
                              gt_atten_slice=aaMap.astype(np.float32),
                              dx=OUR_DX, arm_src_index=int(src)), do_compression=True)
        if (k+1) % 25 == 0 or k < 2:
            print(f'[{k+1}/{len(sel)}] {pid} (src {src})  '
                  f'c [{cMap.min():.0f},{cMap.max():.0f}]', flush=True)
print('prep complete:', len(sel), 'maps ->', OUT)
