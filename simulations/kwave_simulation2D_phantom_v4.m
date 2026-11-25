% SPDX-License-Identifier: MIT
% Simulation adapter by Yujia Wu.
% Calls external k-Wave; cite Treeby and Cox (2010), see references.bib.
clc; clearvars; close all;

%% ———————————————————— Setup ————————————————————
% 2D COUNTERPART to kwave_simulation3D_phantom_v3.m
%
% Goal: For datasplit 1, run 2D simulations on the EXACT SAME z-planes that
% the 3D script samples, so that for each (phantom, z-plane) pair we have a
% matched 2D vs 3D comparison.  Differences are:
%   - 2D grid + 2D line/ring array (kspaceFirstOrder2D) instead of 3D.
%   - FULL transmission: all 256 elements transmit (txElems = 1:256),
%     instead of the sparse 1:4:256 used in 3D.
%   - The "z-offset" no longer shifts a 3D volume; instead we extract the
%     2D XY cross-section of the phantom at the SAME phantom_z_idx the 3D
%     script would see, and embed that 2D slice into the 2D grid.
%
% The phantom_z_idx for each plane is computed identically to the 3D script
% (phantom_z_idx = round(Nz_p/2) - z_off), so the slices line up exactly.

kWavePath = getenv('KWAVE_ROOT');
addpath(kWavePath)

phantomBasePath = getenv('USCT_PHANTOM_ROOT');
destBasePath = getenv('USCT_SIM_OUTPUT');
% destBasePath_3D = getenv('USCT_SIM_INPUT'); for check purposes only
%% ————————————— Universal Simulation Parameters —————————————
center_freq = 1.5e6;
f_sampling  = 12e6;
nCycles     = 5;
Amp_scaler  = 5e3;

endTime_us  = 180;
PML_size    = 20;
PML_alpha   = 2;     % standard 2D value (3D used 50 for its thick-slab stability)

%% ————————————————— Grid & Domain —————————————————
% Match 3D in-plane resolution & extent exactly.
dx = 290e-6;

Lx = 0.23; Ly = 0.23;
Nx = round(Lx / dx);
Ny = round(Ly / dx);

% Make grid dimensions PML-friendly (small prime factors) — same rule as 3D.
while max(factor(Nx + 2*PML_size)) > 7, Nx = Nx + 1; end
while max(factor(Ny + 2*PML_size)) > 7, Ny = Ny + 1; end

fprintf('Grid: Nx=%d  Ny=%d  (%.1f x %.1f mm)\n', ...
    Nx, Ny, Nx*dx*1e3, Ny*dx*1e3);
fprintf('  Computed grid (incl PML): %d x %d  (factors: %s | %s)\n', ...
    Nx+2*PML_size, Ny+2*PML_size, ...
    mat2str(factor(Nx+2*PML_size)), mat2str(factor(Ny+2*PML_size)));

%% ————————————— Create k-Wave Grid —————————————
kgrid = kWaveGrid(Nx, dx, Ny, dx);
dt    = 1 / f_sampling;
t_end = endTime_us * 1e-6;
kgrid.t_array = 0:dt:t_end;
num_time_steps = length(kgrid.t_array);
fprintf('Time array: %d steps, dt=%.2e s, total time=%.1f µs\n', ...
    num_time_steps, dt, t_end*1e6);

%% ————————————— k-Wave GPU temp dir + leaked-FD cleanup —————————————
% ROOT CAUSE of the earlier H5Fopen crashes + "memory not going down" +
% "setdiff.m now inaccessible":
%   The previous temp dir (a previous temporary directory) was a tmpfs mount, i.e.
%   RAM-backed. Every HDF5 temp file k-Wave wrote there consumed physical RAM,
%   not disk. The leaked HDF5 file descriptors kept those files resident, RAM
%   filled, and (a) HDF5 writes started failing ("Reason: Unknown"), and
%   (b) the kernel evicted MATLAB's own memory-mapped toolbox files
%   (the setdiff.m error). It was a RAM leak, not a disk leak.
%
% FIX:
%   1) Put k-Wave's temp files on a REAL LOCAL DISK (ext4/xfs), never tmpfs
%      or a network mount. Verify with:  df -hT <dir>
%   2) Disable HDF5 file locking, which avoids the "Reason: Unknown" open
%      failures on some filesystems.
%   3) Because a real disk is large, the leaked-FD reclaim only needs to run
%      occasionally (per z-plane), so the slow /proc scan no longer dominates.
kwave_temp_dir = getenv('USCT_KWAVE_TEMP');
if ~exist(kwave_temp_dir, 'dir'), mkdir(kwave_temp_dir); end
fprintf('k-Wave temp dir: %s\n', kwave_temp_dir);

% Sanity guard: refuse to run on a RAM-backed (tmpfs) temp dir, which is what
% caused the earlier RAM exhaustion. (Best-effort; skips if df is unavailable.)
[st, fstype] = system(sprintf('df -PT "%s" 2>/dev/null | tail -1 | awk ''{print $2}''', kwave_temp_dir));
fstype = strtrim(fstype);
if st == 0 && (strcmpi(fstype, 'tmpfs') || strcmpi(fstype, 'devtmpfs'))
    error(['kwave_temp_dir is on %s (RAM-backed). This will exhaust RAM and ' ...
           'crash. Point kwave_temp_dir at a real local disk (ext4/xfs).'], fstype);
elseif st == 0 && ~isempty(fstype)
    fprintf('  temp dir filesystem: %s\n', fstype);
end

% Disable HDF5 file locking (prevents "HDF5 Library error. Reason: Unknown"
% on filesystems whose locking semantics HDF5 dislikes).
setenv('HDF5_USE_FILE_LOCKING', 'FALSE');

% Route any scratch I/O to the temp dir as well.
setenv('TMPDIR', kwave_temp_dir);

% How often to reclaim leaked HDF5 disk (in Tx events). On a real disk this
% can be infrequent; the reclaim's /proc scan is the only slow part, so we
% run it once per z-plane by default (after the Tx loop) and optionally every
% CLEAN_EVERY Tx as a safety valve if disk is tight. 0 disables per-Tx clean.
CLEAN_EVERY = 0;          % 0 = only clean once per z-plane (fast). Set >0 if disk is tight.

% Pre-clean any leftovers from a previous crashed run.
cleanKWaveTemp(kwave_temp_dir);

%% ————————————— Load & Center Ring Elements —————————————
% Same calibration positions as 3D; here we only need the in-plane (x,y)
% coordinates because the 2D ring lives in the XY plane.
load(getenv('RECON_CALIBRATION'), 'pos_ele');
x_m = pos_ele(:,1) - mean(pos_ele(:,1));
y_m = pos_ele(:,3) - mean(pos_ele(:,3));
fprintf('Ring radius: %.1f mm\n', mean(sqrt(x_m.^2 + y_m.^2))*1e3);

%% ——————————————— Element Selection ———————————————
allElems   = 1:256;
numAllElem = numel(allElems);
txElems    = 1:256;          % FULL transmission (all 256 elements)
numTx      = numel(txElems);
fprintf('FULL transmission: %d Tx elements, %d Rx elements\n', numTx, numAllElem);

%% ——————————— Build 2D Ring Array ———————————
% In 2D, each transducer element is represented as a point on the ring
% circle (single grid pixel).  We map each element's (x,y) position to the
% nearest grid index and build a binary mask.  Element k corresponds to
% the k-th entry of the linear index list elem_ind.
%
% NOTE: With dx=290 µm and 256 elements on a 75 mm-radius ring, adjacent
% elements are ~1.8 mm apart, so each maps to a distinct pixel.

% Grid coordinate vectors (centered, matching kgrid.x_vec / y_vec).
x_vec = kgrid.x_vec;   % [Nx x 1]
y_vec = kgrid.y_vec;   % [Ny x 1]

elem_ix = zeros(numAllElem, 1);
elem_iy = zeros(numAllElem, 1);
for idx = allElems
    [~, elem_ix(idx)] = min(abs(x_vec - x_m(idx)));
    [~, elem_iy(idx)] = min(abs(y_vec - y_m(idx)));
end
elem_ind = sub2ind([Nx, Ny], elem_ix, elem_iy);

% Check for collisions (two elements landing on the same pixel).
if numel(unique(elem_ind)) < numAllElem
    warning('%d element(s) collided onto shared pixels at this resolution.', ...
        numAllElem - numel(unique(elem_ind)));
end

% Binary mask covering all element pixels (used for both source & sensor).
array_mask = false(Nx, Ny);
array_mask(elem_ind) = true;

% Mapping from element index -> position within the masked, column-major
% ordered sensor/source data.  k-Wave orders active points by linear index.
masked_lin = find(array_mask);                 % sorted linear indices
[~, elem_to_maskpos] = ismember(elem_ind, masked_lin);
numMaskPts = numel(masked_lin);

%% ——————————————————— Transmit Pulse ———————————————————
tx_signal = -Amp_scaler * toneBurst(f_sampling, center_freq, nCycles);
len_tx    = length(tx_signal);
save('tx_signal.mat','tx_signal')

%% ——————————————————— Emission t=0 offset ———————————————————
% DAS / TOF reconstruction assumes the saved time axis is zeroed at the pulse
% EMISSION center (energy centroid), not the first sample of the burst. Without
% this, every arrival is recorded late by ~half the pulse (~1.6 us = ~2.5 mm
% range error), which defocuses DAS. Measured from the actual signal so it
% stays correct if nCycles / center_freq change.
e_pulse      = tx_signal(:).^2;
centroid_idx = sum((0:len_tx-1)' .* e_pulse) / sum(e_pulse);   % 0-based
t_offset     = -centroid_idx * dt;
fprintf('Pulse: %d samples (%.2f us), energy centroid %.3f us -> t_offset %.3f us\n', ...
    len_tx, len_tx*dt*1e6, centroid_idx*dt*1e6, t_offset*1e6);

%% ——————————————— Discover All Phantoms ———————————————
phantomFiles = dir(fullfile(phantomBasePath, 'phantom_*.mat'));
phantomIDs   = cell(1, numel(phantomFiles));
for fi = 1:numel(phantomFiles)
    [~, fname] = fileparts(phantomFiles(fi).name);
    phantomIDs{fi} = fname(9:end);
end
fprintf('Found %d phantom(s) to simulate.\n', numel(phantomIDs));

%% ————————————— Sensor Definition —————————————
sensor.mask   = array_mask;
sensor.record = {'p'};

%% ——————————— Multi-Plane Z-Slice Configuration ———————————
% Identical plane-selection logic to the 3D script so the SAME phantom
% cross-sections are simulated.  In 3D, z_off shifts the embedded volume;
% here we directly extract the phantom XY slice at:
%     phantom_z_idx = round(Nz_p/2) - z_off
% which is exactly the slice the 3D ring plane sees.
numPlanes = 4;
chest_margin_voxels  = 20;    % small margin from chest wall (z=1 end)
nipple_margin_voxels = 40;    % large margin from nipple     (z=Nz_p end)
fprintf('Multi-plane config: %d planes, nipple margin=%d, chest margin=%d voxels\n', ...
    numPlanes, nipple_margin_voxels, chest_margin_voxels);

%% ========================================================================
%                        MAIN PHANTOM LOOP
%  ========================================================================
for pIdx = 1:numel(phantomIDs)
    phantomID   = phantomIDs{pIdx};
    phantomFile = fullfile(phantomBasePath, sprintf('phantom_%s.mat', phantomID));
    phantomTimer = tic;

    fprintf('\n============================================================\n');
    fprintf('  Phantom %s  (%d / %d)\n', phantomID, pIdx, numel(phantomIDs));
    fprintf('============================================================\n');

    %% --- 1. Load phantom data -------------------------------------------
    data = load(phantomFile);
    pSOS = double(data.C);
    pRho = double(data.density);
    pAA  = double(data.normalized_atten);
    [Nx_p, Ny_p, Nz_p] = size(pSOS);

    c0   = pSOS(1,1,1);
    rho0 = pRho(1,1,1);
    aa0  = pAA(1,1,1);
    fprintf('  Background: c0=%.1f m/s, rho0=%.1f kg/m^3\n', c0, rho0);
    fprintf('  Phantom: %d x %d x %d voxels  SOS=[%.1f, %.1f] m/s\n', ...
        Nx_p, Ny_p, Nz_p, min(pSOS(:)), max(pSOS(:)));

    %% --- 2. Compute z-offsets for this phantom (SAME as 3D) -------------
    pz_center = round(Nz_p / 2);
    z_off_max = pz_center - chest_margin_voxels;              % toward chest wall (low z)
    z_off_min = pz_center - (Nz_p - nipple_margin_voxels);    % toward nipple (high z)

    if z_off_max <= z_off_min
        warning('Phantom %s z-extent (%d) too small for requested margins. Using single center plane.', ...
            phantomID, Nz_p);
        z_offsets_voxels = 0;
    else
        z_offsets_voxels = round(linspace(z_off_min, z_off_max, numPlanes));
    end

    pz_slices = pz_center - z_offsets_voxels;   % phantom z-index per plane
    fprintf('  z-offsets: [%s] voxels\n', num2str(z_offsets_voxels));
    fprintf('  → phantom slices: [%s] / %d  (1=chest, %d=nipple)\n', ...
        num2str(pz_slices), Nz_p, Nz_p);

    %% --- 3. Output directory --------------------------------------------
    destPath = fullfile(destBasePath, phantomID);
    if ~exist(destPath, 'dir'), mkdir(destPath); end

    %% --- RESUME: skip phantom if ALL z-plane outputs exist --------------
    allPlanesDone = true;
    for zChk = 1:numel(z_offsets_voxels)
        chkFile = fullfile(destPath, ...
            sprintf('kWave2D_phantom_%s_zoff%+d.mat', phantomID, z_offsets_voxels(zChk)));
        if ~exist(chkFile, 'file'), allPlanesDone = false; break; end
    end
    if allPlanesDone
        fprintf('  [SKIP] All %d z-planes already complete for phantom %s\n', ...
            numel(z_offsets_voxels), phantomID);
        continue;
    end

    %% --- 4. Loop over z-planes ------------------------------------------
    for zIdx = 1:numel(z_offsets_voxels)
        z_off         = z_offsets_voxels(zIdx);
        phantom_z_idx = pz_center - z_off;   % SAME slice the 3D ring sees
        planeTimer    = tic;

        fprintf('\n  --- Z-plane %d/%d  (offset = %+d voxels, phantom z-slice %d/%d) ---\n', ...
            zIdx, numel(z_offsets_voxels), z_off, phantom_z_idx, Nz_p);

        % --- RESUME: skip this z-plane if its output already exists -------
        outFile = fullfile(destPath, ...
            sprintf('kWave2D_phantom_%s_zoff%+d.mat', phantomID, z_off));
        if exist(outFile, 'file')
            fprintf('    [SKIP] Output already exists: %s\n', outFile);
            continue;
        end

        % Sanity check: ensure the slice is inside the phantom volume.
        if phantom_z_idx < 1 || phantom_z_idx > Nz_p
            warning('z_off=%+d puts slice OUTSIDE phantom volume (z=%d)! Skipping.', ...
                z_off, phantom_z_idx);
            continue;
        end

        %% --- 4a. Extract the 2D XY cross-section at phantom_z_idx -------
        slc_sos = squeeze(pSOS(:, :, phantom_z_idx));   % [Nx_p x Ny_p]
        slc_rho = squeeze(pRho(:, :, phantom_z_idx));
        slc_aa  = squeeze(pAA (:, :, phantom_z_idx));

        %% --- 4b. Embed the 2D slice (centered) into the 2D grid ---------
        cMap   = c0   * ones(Nx, Ny);
        rhoMap = rho0 * ones(Nx, Ny);
        aaMap  = aa0  * ones(Nx, Ny);

        ix_s = round((Nx - Nx_p)/2) + 1;  ix_e = ix_s + Nx_p - 1;
        iy_s = round((Ny - Ny_p)/2) + 1;  iy_e = iy_s + Ny_p - 1;

        % Phantom source indices (clamped to grid if phantom larger than grid)
        px_s = 1; px_e = Nx_p;
        py_s = 1; py_e = Ny_p;
        if ix_s < 1,  px_s = 2 - ix_s;          ix_s = 1;  end
        if ix_e > Nx, px_e = Nx_p - (ix_e - Nx); ix_e = Nx; end
        if iy_s < 1,  py_s = 2 - iy_s;          iy_s = 1;  end
        if iy_e > Ny, py_e = Ny_p - (iy_e - Ny); iy_e = Ny; end

        cMap  (ix_s:ix_e, iy_s:iy_e) = slc_sos(px_s:px_e, py_s:py_e);
        rhoMap(ix_s:ix_e, iy_s:iy_e) = slc_rho(px_s:px_e, py_s:py_e);
        aaMap (ix_s:ix_e, iy_s:iy_e) = slc_aa (px_s:px_e, py_s:py_e);

        medium.sound_speed = cMap;
        medium.density     = rhoMap;
        medium.alpha_coeff = aaMap;
        medium.alpha_power = 1.01;
        medium.alpha_mode  = 'no_dispersion';

        %% --- 4c. Save ground-truth slice --------------------------------
        gt_sos_slice   = single(cMap);
        gt_atten_slice = single(aaMap);
        gtFile = fullfile(destPath, sprintf('gt_slice2D_%s_zoff%+d.mat', phantomID, z_off));
        save(gtFile, 'gt_sos_slice', 'gt_atten_slice', 'phantom_z_idx', ...
            'z_off', 'dx', '-v7');
        fprintf('    Saved GT: %s\n', gtFile);

        % gt3D_file = fullfile(destBasePath_3D, phantomID, ...
        %     sprintf('gt_slice_%s_zoff%+d.mat', phantomID, z_off));
        % if exist(gt3D_file, 'file')
        %     gt3D = load(gt3D_file, 'phantom_z_idx');
        %     if gt3D.phantom_z_idx ~= phantom_z_idx
        %         error('MISMATCH: 2D phantom_z_idx=%d but 3D phantom_z_idx=%d for z_off=%+d', ...
        %             phantom_z_idx, gt3D.phantom_z_idx, z_off);
        %     else
        %         fprintf('    [OK] 2D/3D plane match: phantom_z_idx=%d\n', phantom_z_idx);
        %     end
        % else
        %     fprintf('    [WARN] No 3D GT file to cross-check against\n');
        % end

        %% --- 4d. Run all 256 transmit events ----------------------------
        % 2D runs are cheap, so we use the standard kspaceFirstOrder2D GPU
        % solver directly (no HDF5-template plumbing needed).  Each Tx fires
        % a single element; all 256 elements record.
        fprintf('    Starting %d sequential GPU transmit events...\n', numTx);
        simTimer = tic;

        full_dataset = zeros(num_time_steps, numAllElem, numTx, 'single');

        input_args = {'PMLInside', false, 'PMLSize', PML_size, ...
                      'PMLAlpha', PML_alpha, 'PlotSim', false, ...
                      'DataCast', 'single', 'DataPath', kwave_temp_dir};

        % Source mask is fixed for all Tx events (all 256 element pixels).
        source = struct();
        source.p_mask = array_mask;

        for k = 1:numTx
            txTimer = tic;

            % --- Build single-element source for this Tx ------------------
            % p must be ordered to match the column-major masked points.
            src_p = zeros(numMaskPts, len_tx);
            src_p(elem_to_maskpos(txElems(k)), :) = tx_signal;
            source.p = src_p;

            % --- Run 2D GPU solver ----------------------------------------
            sensor_data = kspaceFirstOrder2DG(kgrid, medium, source, sensor, ...
                input_args{:});

            % sensor_data.p : [numMaskPts x num_time_steps]
            % Reorder masked points -> element order, then transpose to
            % [num_time_steps x numAllElem].
            p_elem = sensor_data.p(elem_to_maskpos, :);   % [256 x time]
            full_dataset(:, :, k) = single(p_elem');

            if mod(k, 32) == 0 || k == 1 || k == numTx
                fprintf('    Tx %3d/%d (elem %3d) ... done (%.2f s)\n', ...
                    k, numTx, txElems(k), toc(txTimer));
            end
            clear sensor_data p_elem src_p;

            % --- Optional per-Tx disk reclaim (safety valve if disk tight) ---
            % On a real local disk this is usually unnecessary: the per-z-plane
            % cleanup after the loop is enough, and skipping the per-Tx /proc
            % scan keeps each Tx fast. Enable only if the temp disk is small by
            % setting CLEAN_EVERY > 0 above.
            if CLEAN_EVERY > 0 && mod(k, CLEAN_EVERY) == 0
                cleanKWaveTemp(kwave_temp_dir);
            end
        end
        % Cleanup once per z-plane (reclaims all leaked temp files for this plane).
        cleanKWaveTemp(kwave_temp_dir);

        simElapsed = toc(simTimer);
        fprintf('    All %d Tx done in %.1f min  (%.2f s per Tx)\n', ...
            numTx, simElapsed/60, simElapsed/numTx);

        %% --- 4e. Save waveform dataset -----------------------------------
        % Bake the emission t_offset into the saved time axis so downstream
        % DAS / TOF reconstruction has t=0 at the pulse emission center.
        time = single(kgrid.t_array(:) + t_offset);
        save(outFile, 'full_dataset', 'time', 'z_off', 'phantom_z_idx', 't_offset', '-v7');
        fprintf('    Saved waveform: %s\n', outFile);
        clear full_dataset;

        planeElapsed = toc(planeTimer);
        fprintf('    Plane %d done in %.1f min\n', zIdx, planeElapsed/60);

    end  % z-plane loop

    phantomElapsed = toc(phantomTimer);
    remaining = numel(phantomIDs) - pIdx;
    fprintf('\n  Phantom total: %.1f min', phantomElapsed/60);
    if remaining > 0
        fprintf(' | ETA %d remaining: ~%.1f hours', ...
            remaining, remaining*phantomElapsed/3600);
    end
    fprintf('\n=== Phantom %s complete ===\n', phantomID);

end  % phantom loop

fprintf('\n*** All phantoms finished. ***\n');

%% ======================================================================
%                          LOCAL HELPER FUNCTIONS
%  ======================================================================
function cleanKWaveTemp(tmpDir)
%CLEANKWAVETEMP  Delete kwave_*.h5 files AND free disk from leaked HDF5 FDs.
%
%   PROBLEM:  MATLAB's h5read/h5create/h5write open HDF5 files via the
%   low-level HDF5 library but NEVER close them.  k-Wave calls delete()
%   at the end of its solver, which unlinks the filenames -- but MATLAB
%   still holds open file descriptors.  On Linux, unlink() does NOT free
%   disk blocks while any FD is open, so each Tx leaks "phantom" disk
%   usage that only gets freed when MATLAB exits.
%
%   H5ML.close_open_handles() does NOT reliably fix this (tested R2023+).
%
%   SOLUTION:  After deleting the files normally, use a shell command to
%   truncate all deleted-but-open files via /proc/<pid>/fd.  This zeros
%   out the blocks Linux still holds for the leaked FDs, reclaiming the
%   disk space immediately without restarting MATLAB.

    % --- Step 1: Try to close HDF5 handles (best effort, often insufficient) ---
    try H5ML.close_open_handles(); catch; end

    % --- Step 2: Delete any still-linked temp files from the directory ---
    h5files = dir(fullfile(tmpDir, '*.h5'));
    for ii = 1:numel(h5files)
        fpath = fullfile(h5files(ii).folder, h5files(ii).name);
        try delete(fpath); catch; end
    end

    % --- Step 3: Truncate deleted-but-open leaked files (FAST + SAFE) ---
    % Reclaims disk that Linux still holds for k-Wave's unlinked-but-open
    % temp files. SAFE: only truncates FDs whose target is a deleted file
    % under tmpDir (never an unrelated MATLAB file). FAST: single shell pass,
    % no per-FD readlink+grep pipeline, so it is cheap enough to call often.
    %
    % Uses MATLAB's real PID (system() spawns a child shell whose /proc/self
    % would be the shell, which does not inherit the leaked FDs).
    myPid = feature('getpid');
    tmpAbs = char(java.io.File(tmpDir).getCanonicalPath());
    cmd = sprintf([ ...
        'for fd in /proc/%d/fd/*; do ' ...
        '  t=$(readlink "$fd" 2>/dev/null) || continue; ' ...
        '  case "$t" in ' ...
        '    "%s/"*" (deleted)") : > "$fd" 2>/dev/null ;; ' ...
        '  esac; ' ...
        'done'], myPid, tmpAbs);
    [~, ~] = system(cmd);
end

function freeGB = getFreeDiskGB(dirPath)
%GETFREEDISKGB  Return free disk space (in GB) for the partition hosting dirPath.
    [~, out] = system(sprintf('df --output=avail -B1 "%s" | tail -1', dirPath));
    freeBytes = str2double(strtrim(out));
    if isnan(freeBytes)
        freeGB = Inf;   % fail-open: don't block if df fails
    else
        freeGB = freeBytes / 1e9;
    end
end
