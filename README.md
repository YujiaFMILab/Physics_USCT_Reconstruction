# Physics-guided ultrasound tomography reconstruction

Main training, inference, and evaluation code for joint speed-of-sound (SoS) and acoustic-attenuation reconstruction, including the 3D-to-2D RF translator. One seed of each selected network is supplied.

## Structure

| Folder | Contents |
|---|---|
| training/ | Main 2D/3D, translator, and spatial fine-tuning trainers; training runner |
| features/ | RF caching and first/second FWI feature generation |
| inference/ | Reconstruction of one RF file and weight verification |
| evaluation/ | Frozen test evaluation and uncertainty analysis |
| arm/ | Joint breast–arm training, feature preparation, and evaluation |
| utils/ | Networks, Helmholtz physics, losses, and shared I/O |
| model_weights/ | Supplied single-seed checkpoints |
| configs/ | Main-method settings |
| simulations/ | Optional MATLAB k-Wave simulation scripts |

Run all commands from this directory. Python module commands below keep imports consistent across folders.

## Setup

Tested with Python 3.12, PyTorch 2.6.0/CUDA 12.4, and a 24-GB NVIDIA RTX 4090.

    conda create -n usct python=3.12 pip
    conda activate usct
    pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    pip install -r requirements.txt
    python -m inference.verify_weights

Set paths to the external calibration and RF/GT datasets:

    export RECON_CALIBRATION=/path/to/CalibrationPos_PURE_v2.mat
    export RECON_DATA_ROOT=/path/to/dataset_root

The calibration contains pos_ele with 256 positions (in-plane MATLAB columns 1 and 3). Dataset paths in paper_split_seed20260909.json resolve under RECON_DATA_ROOT; for example, RECON_DATA_ROOT/Simulations/dense_2D/....

**RF must remain float32 or float64. Do not convert RF to float16.** Frequency-domain RF uses complex64 or complex128. The datasets and calibration are separate research inputs and are not bundled.

## Supplied weights

All checkpoints use model seed 0.

| Network | Weight files |
|---|---|
| 2D reconstruction | model_weights/2d/stage1.pt, stage2.pt |
| Raw 3D reconstruction | model_weights/3d/stage1.pt, stage2.pt |
| Raw + translated 3D reconstruction | model_weights/translated_3d/stage1.pt, stage2.pt |
| RF translator | model_weights/translator/rf.pt |
| Spatially fine-tuned translator | model_weights/translator/spatial.pt |
| Joint breast–arm reconstruction | model_weights/arm/stage1.pt, stage2.pt |

Checksums are in model_weights/checkpoints.json. One seed reproduces single-seed predictions and scores, not the paper's average and standard deviation across model seeds.

## Inference

A 2D MAT contains full_dataset [2161,256,256] and time; a 3D MAT uses [2161,256,64]. The loaders decimate time by two and use 64 transmitters. Prepared NPZ input uses float32 rf [1081,256,64] and float64 time.

### 2D

    python -m inference.infer \
      --input /path/to/2d_RF.mat --modality 2d \
      --stage1 model_weights/2d/stage1.pt --stage2 model_weights/2d/stage2.pt \
      --tta --output results/example_2d.npz

### Raw 3D

    python -m inference.infer \
      --input /path/to/3d_RF.mat --modality 3d \
      --stage1 model_weights/3d/stage1.pt --stage2 model_weights/3d/stage2.pt \
      --tta --output results/example_3d.npz

### Raw + translated 3D

    python -m inference.infer \
      --input /path/to/3d_RF.mat --modality 3d \
      --stage1 model_weights/translated_3d/stage1.pt \
      --stage2 model_weights/translated_3d/stage2.pt \
      --translator model_weights/translator/spatial.pt \
      --tta --output results/example_translated.npz

Outputs include float32 SoS, attenuation, TOF, and metadata. With Stage 2, aligned-output standard deviations are also saved as uncertainty maps. TTA uses eight D4 views and their pixelwise median; omitting --tta uses one latent prediction.

## Training

The main trainers are under training/. The runner creates a separate workspace so new training does not overwrite the supplied weights.

    python -m training.run 2d --work-dir training_runs/main
    python -m training.run raw3d --work-dir training_runs/main
    python -m training.run translated3d --work-dir training_runs/main
    python -m training.run spatial --work-dir training_runs/spatial

Add --dry-run to inspect the sequence. Individual trainers support --resume. The driver does not silently overwrite completed checkpoints.

2D Stage 1 starts from scratch for 250 epochs; Stage 2 trains for 200 epochs. Raw and translated 3D reconstruction initialize from 2D weights and train for 200 epochs per stage. RF translator training runs for 100 epochs. Configs preserve the associated learning rates, losses, and scheduler horizons.

Stage 1 uses Gaussian-0.8 SoS targets; Stage 2 uses **raw SoS and raw attenuation targets**. The hybrid loss smooths only the auxiliary ensemble-mean SoS L1 term.

Cross-fitting is not included. Public training recipes use the single full-training Stage-1 model to prepare Stage-2 conditions. This differs from the original out-of-fold paper training process, so fresh training is not guaranteed to recover the identical checkpoint. The supplied weights retain the original inference results. The public spatial recipe freezes the distributed reconstruction consumer.

## Evaluation and uncertainty

    python -m evaluation.run_main_test --phase features
    python -m evaluation.run_main_test --phase evaluate
    python -m evaluation.evaluate_translator_spatial_paper --split test --translator epoch16

The feature phase creates target-free test caches. Evaluation uses the original GT MAT maps. The included manifest keeps every phantom's slices in one split.

Physical errors use raw values within the 62-mm-radius FOV. Breast MS-SSIM uses fixed ranges of 1400–1600 m/s for SoS and 0–0.21 for attenuation. Arm raw MS-SSIM uses 1200–4000 m/s. Display color windows do not change physical MAE.

To reproduce uncertainty analyses with the original translated-3D model:

    python -m evaluation.prepare_validation_features
    python -m evaluation.evaluate_tta_uncertainty_3d
    python -m evaluation.evaluate_latent_uncertainty_3d --draws 32

These report variability/error correlation on simulations. TTA variation combines transforms and latent draws; it is not a calibrated confidence interval.

## Arm

For arm RF already prepared as rf [1081,256,64]:

    python -m inference.infer \
      --input /path/to/arm.npz --modality preprocessed \
      --frequencies 0.9,1.1,1.3 \
      --stage1 model_weights/arm/stage1.pt --stage2 model_weights/arm/stage2.pt \
      --tta --output results/arm_case.npz

Original arm MAT files have 64 transmitters and can use --modality 3d for time-only decimation; this names the RF loader shape, not the simulation dimensionality.

The original arm cohort and split are in arm/arm_split.json. Evaluate saved predictions with:

    python -m arm.evaluate \
      --prediction-dir results/arm --gt-dir /path/to/arm_2D/train

Name prediction files arm_0250.npz through arm_0279.npz and use their arm index as the inference --seed. The evaluator also accepts the original arm second-update caches if supplied under arm/r2_joint_arm/.

For joint training, set USCT_ARM_FEATURES and USCT_ARM_BREAST_FEATURES to the original 280-arm and 1,092-breast feature directories:

    python -m training.run arm --work-dir training_runs/arm

The arm model is trained from scratch for 250/200 epochs with unclipped SoS targets. Its original breast cohort differs from the newer paper split. The breast cache directory contains slice_*, hf_*, and r2n_* NPZs in its original order. Source-map preparation is in arm/prepare_maps.py.

## Optional simulations

The MATLAB scripts require an external k-Wave installation. Set KWAVE_ROOT, USCT_PHANTOM_ROOT, USCT_SIM_OUTPUT, USCT_KWAVE_TEMP, and RECON_CALIBRATION. The arm script additionally uses USCT_SIM_INPUT. Simulation parameters are retained in the scripts; exact paper evaluation requires the original selected RF/GT cohort.

## License and attribution

Project contributions are under [MIT](LICENSE). Complete upstream MIT notices are embedded in the affected source-file headers:

- Helmholtz solver and preprocessing: [Rehman Ali's WaveformInversionUST](https://github.com/rehmanali1994/WaveformInversionUST), copyright 2023 Rehman Ali; adapted in utils/helmholtz_fwi.py, helmholtz_gpu.py, and bp_features.py.
- Drifting objective: [Deng and colleagues](https://github.com/lambertae/drifting), copyright 2026 Mingyang Deng, He Li, Tianhong Li, Yilun Du, and Kaiming He; adapted in utils/drift_loss.py.
