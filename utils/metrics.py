# MS-SSIM method: Wang, Simoncelli and Bovik (2003); see references.bib.
# SPDX-License-Identifier: MIT
# Local modifications: Yujia Wu; see README.md.
"""Physical errors and paper fixed-range SoS/attenuation metrics."""
import numpy as np
from scipy.ndimage import gaussian_filter
from utils.paper_data import MASK
from utils.inference import fixed_range_ms_ssim
METRICS=("sos_mae_ms","sos_rmse_ms","sos_bias_ms","sos_blur0p8_mae_ms","sos_detail_mae_ms","sos_ms_ssim","attenuation_mae","attenuation_rmse","attenuation_ms_ssim","d4_sos_spread_ms","d4_attenuation_spread")

def joint_metrics(ps,pa,sos,atten,ss,aa):
    mask=MASK>0; error=ps[mask]-sos[mask]; aerror=pa[mask]-atten[mask]
    detail=lambda x: gaussian_filter(x,0.8)-gaussian_filter(x,2.5)
    return {"sos_mae_ms":float(np.mean(np.abs(error))),
      "sos_rmse_ms":float(np.sqrt(np.mean(error**2))),
      "sos_bias_ms":float(np.mean(error)),
      "sos_blur0p8_mae_ms":float(np.mean(np.abs(ps[mask]-gaussian_filter(sos,0.8)[mask]))),
      "sos_detail_mae_ms":float(np.mean(np.abs(detail(ps)[mask]-detail(sos)[mask]))),
      "sos_ms_ssim":fixed_range_ms_ssim(ps,sos,1400,1600,1500),
      "attenuation_mae":float(np.mean(np.abs(aerror))),
      "attenuation_rmse":float(np.sqrt(np.mean(aerror**2))),
      "attenuation_ms_ssim":fixed_range_ms_ssim(pa,atten,0.0,0.21,0.0),
      "d4_sos_spread_ms":float(ss.std(0)[mask].mean()),
      "d4_attenuation_spread":float(aa.std(0)[mask].mean())}


def sos_metrics(pred,target):
    mask=MASK>0; error=pred[mask]-target[mask]
    detail=lambda x: gaussian_filter(x,0.8)-gaussian_filter(x,2.5)
    return {"sos_mae_ms":float(np.mean(np.abs(error))),
      "sos_rmse_ms":float(np.sqrt(np.mean(error**2))),
      "sos_bias_ms":float(np.mean(error)),
      "sos_blur0p8_mae_ms":float(np.mean(np.abs(pred[mask]-gaussian_filter(target,0.8)[mask]))),
      "sos_detail_mae_ms":float(np.mean(np.abs(detail(pred)[mask]-detail(target)[mask]))),
      "sos_ms_ssim":fixed_range_ms_ssim(pred,target,1400,1600,1500)}


def summarize(rows,keys):
    return {key:float(np.mean([row[key] for row in rows])) for key in keys}

