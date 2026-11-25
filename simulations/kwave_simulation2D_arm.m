% SPDX-License-Identifier: MIT
% Simulation adapter by Yujia Wu.
% Calls external k-Wave; cite Treeby and Cox (2010), see references.bib.
clc; clearvars; close all;

%% ———————————————— ARM (OpenWave) 2D SIMULATION on OUR ring ————————————————
% Maps prepared by arm/prepare_maps.py (resampled to our 800^2 grid,
% density/attenuation synthesized from SoS). This script only runs the k-Wave
% transmit loop using the calibrated ring and standard RF file format.
%
% BONE CHANGES THE NUMERICS twice over (debug_arm_1tx.m, single-Tx isolation):
%   1) wave CFL: c_max ~3700 at the usual 12 MHz timestep gives CFL 1.06.
%   2) the FRACTIONAL-LAPLACIAN ABSORPTION term at bone alpha (~6 dB/MHz/cm)
%      is EXPLICITLY UNSTABLE at 24 MHz - blows up at 7.3 us, before the wave
%      even reaches the arm. No-absorption and capped-alpha runs are stable at
%      24 MHz; c_ref=1540 is WORSE (2.8 us). 48 MHz is stable with the honest
%      alpha, so we simulate at 48 MHz and SAVE EVERY 4th SAMPLE -> files are
%      format-identical to the 12 MHz convention (2161 samples). Decimation
%      without a filter is safe: source band <3 MHz vs 6 MHz saved Nyquist.
%
% ARM_LIMIT env var (optional): process only the first N maps (preview runs).
%
% Absorption: alpha_power = 1.5 with alpha_0 rescaled for stable simulation.
% aaMap holds the intended y~1 alpha at
% 1 MHz; k-Wave is fed aaMap*A_SCALE. Bone alpha ~6 dB/MHz/cm leaves a small
% residual advance on through-bone paths (~-0.07 us per dB/MHz at y=1.5) —
% negligible next to the real refraction physics of bone.

kWavePath = getenv('KWAVE_ROOT');
addpath(kWavePath)

baseDir      = getenv('USCT_SIM_INPUT');
inDir        = fullfile(baseDir, 'arm_2D', 'inputs');
destBasePath = fullfile(baseDir, 'arm_2D', 'train');
ARM_VER      = 2;    % v2: sound_speed_ref = 1540 (see below)

%% ————————————— Simulation parameters —————————————
center_freq = 1.5e6;
f_sim       = 48e6;          % SIMULATION rate; saved rate is 12 MHz (see header)
save_every  = 4;
nCycles     = 5;
Amp_scaler  = 5e3;
endTime_us  = 180;
PML_size    = 20;
PML_alpha   = 2;
ALPHA_POWER = 1.5;
A_SCALE     = (center_freq/1e6)^(1.01 - ALPHA_POWER);
fprintf('Absorption: alpha_power %.2f, alpha_0 rescaled by %.4f\n', ALPHA_POWER, A_SCALE);

dx = 290e-6; Nx = 800; Ny = 800;
kgrid = kWaveGrid(Nx, dx, Ny, dx);
dt = 1/f_sim;
kgrid.t_array = 0:dt:(endTime_us*1e-6);
nT = length(kgrid.t_array);
fprintf('Time: %d steps at %.0f MHz (dt %.2f ns), saving every %d -> %d samples at %.0f MHz\n', ...
    nT, f_sim/1e6, dt*1e9, save_every, numel(1:save_every:nT), f_sim/save_every/1e6);

kwave_temp_dir = getenv('USCT_KWAVE_TEMP');
if ~exist(kwave_temp_dir,'dir'), mkdir(kwave_temp_dir); end
setenv('HDF5_USE_FILE_LOCKING','FALSE'); setenv('TMPDIR', kwave_temp_dir);

%% ————————————— Ring elements (same calibration as all other sims) ————————
load(fullfile(baseDir, 'CalibrationPos_PURE_v2.mat'), 'pos_ele');
x_m = pos_ele(:,1) - mean(pos_ele(:,1));
y_m = pos_ele(:,3) - mean(pos_ele(:,3));
fprintf('Ring radius: %.2f mm\n', mean(sqrt(x_m.^2+y_m.^2))*1e3);

allElems = 1:256; numAllElem = 256;
txElems  = 1:4:256; numTx = numel(txElems);
elem_ix = zeros(256,1); elem_iy = zeros(256,1);
for idx = allElems
    [~, elem_ix(idx)] = min(abs(kgrid.x_vec - x_m(idx)));
    [~, elem_iy(idx)] = min(abs(kgrid.y_vec - y_m(idx)));
end
elem_ind = sub2ind([Nx, Ny], elem_ix, elem_iy);
array_mask = false(Nx, Ny); array_mask(elem_ind) = true;
masked_lin = find(array_mask);
[~, elem_to_maskpos] = ismember(elem_ind, masked_lin);
numMaskPts = numel(masked_lin);

tx_signal = -Amp_scaler * toneBurst(f_sim, center_freq, nCycles);
len_tx = length(tx_signal);
e_pulse = tx_signal(:).^2;
centroid_idx = sum((0:len_tx-1)' .* e_pulse) / sum(e_pulse);
t_offset = -centroid_idx * dt;
fprintf('Pulse %d samples at %.0f MHz, t_offset %.3f us\n', len_tx, f_sim/1e6, t_offset*1e6);

sensor.mask = array_mask; sensor.record = {'p'};

%% ======================== PHANTOM LOOP ========================
files = dir(fullfile(inDir, 'arm*_input.mat'));
lim = str2double(getenv('ARM_LIMIT'));
if ~isnan(lim) && lim > 0, files = files(1:min(lim, numel(files))); end
fprintf('%d prepared arm maps to process\n', numel(files));
for pIdx = 1:numel(files)
    [~, base] = fileparts(files(pIdx).name);
    phantomID = erase(base, '_input');
    outFile = fullfile(destBasePath, sprintf('kWave2D_arm_%s.mat', phantomID));
    if exist(outFile, 'file')
        prev = whos('-file', outFile);
        if any(strcmp({prev.name}, 'arm_ver'))
            q = load(outFile, 'arm_ver');
            if q.arm_ver == ARM_VER, fprintf('[SKIP] %s\n', phantomID); continue; end
        end
        fprintf('[REDO] %s\n', phantomID);
    end
    tPh = tic;
    M = load(fullfile(inDir, files(pIdx).name));
    medium.sound_speed = double(M.cMap);
    medium.density     = double(M.rhoMap);
    medium.alpha_coeff = double(M.aaMap) * A_SCALE;
    medium.alpha_power = ALPHA_POWER;
    medium.alpha_mode  = 'no_dispersion';
    % c_ref: the default (max = bone ~3700) is unconditionally stable but makes
    % WATER numerically dispersive: measured +2.2 us late on pure-water paths
    % (-1.6%% apparent speed) - the same class of systematic timing corruption
    % as the alpha_power bug. c_ref = 1540 puts water/soft tissue near-exact;
    % at 48 MHz it is stable by the k-space criterion
    % sin(c_ref*k_max*dt/2) = 0.173 < c_ref/c_max = 0.416 (2.4x margin).
    % Bone-INTERIOR propagation becomes dispersive instead, which is acceptable:
    % through-bone picks are gated out downstream and bone reflection/shadowing
    % is impedance-driven.
    medium.sound_speed_ref = 1540;

    % With k-Wave's default c_ref = max(c) the k-space scheme is
    % UNCONDITIONALLY STABLE; the cost of a bone-level c_ref is DISPERSION
    % error for slower media, which no bound here can check. It is validated
    % empirically instead: water-path traveltimes of the first phantom are
    % ray-trace checked (OpenWave_Arm/check_arm_sim.py) before the batch is
    % allowed to continue.
    cfl = max(medium.sound_speed(:))*dt/dx;
    fprintf('\n=== %s (%d/%d)  c [%d,%d]  CFL %.2f ===\n', phantomID, pIdx, ...
        numel(files), round(min(medium.sound_speed(:))), ...
        round(max(medium.sound_speed(:))), cfl);

    nSave = numel(1:save_every:nT);
    full_dataset = zeros(nSave, numAllElem, numTx, 'single');
    input_args = {'PMLInside', false, 'PMLSize', PML_size, 'PMLAlpha', PML_alpha, ...
                  'PlotSim', false, 'DataCast', 'single', 'DataPath', kwave_temp_dir};
    source = struct(); source.p_mask = array_mask;
    tSim = tic;
    for k = 1:numTx
        src_p = zeros(numMaskPts, len_tx);
        src_p(elem_to_maskpos(txElems(k)), :) = tx_signal;
        source.p = src_p;
        sd = kspaceFirstOrder2DG(kgrid, medium, source, sensor, input_args{:});
        p = sd.p(elem_to_maskpos, 1:save_every:end);      % [256 x nSave] at 12 MHz
        full_dataset(:, :, k) = single(p');
        clear sd src_p p;
        if mod(k,16)==0 || k==1
            fprintf('    Tx %3d/%d (%.2f s/Tx)\n', k, numTx, toc(tSim)/k);
        end
    end
    if any(~isfinite(full_dataset(:))), error('%s: non-finite RF (instability?)', phantomID); end

    tsub = kgrid.t_array(1:save_every:end);
    time = single(tsub(:) + t_offset);
    tx_elements = int32(txElems(:));
    alpha_power = ALPHA_POWER; alpha_scale = A_SCALE; arm_ver = ARM_VER;
    arm_src_index = M.arm_src_index;
    save(outFile, 'full_dataset', 'time', 't_offset', 'tx_elements', ...
         'alpha_power', 'alpha_scale', 'arm_ver', 'arm_src_index', '-v7');
    clear full_dataset;
    fprintf('  done in %.1f min  (ETA %d left: %.1f h)\n', toc(tPh)/60, ...
        numel(files)-pIdx, (numel(files)-pIdx)*toc(tPh)/3600);
end
fprintf('\n*** ARM simulation finished. ***\n');
