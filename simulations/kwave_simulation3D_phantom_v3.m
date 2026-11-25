% SPDX-License-Identifier: MIT
% Simulation adapter by Yujia Wu.
% Calls external k-Wave; cite Treeby and Cox (2010), see references.bib.
clc; clearvars; close all;

%% ———————————————————— Setup ————————————————————
kWavePath = getenv('KWAVE_ROOT');
addpath(kWavePath)

phantomBasePath = getenv('USCT_PHANTOM_ROOT');
destBasePath = getenv('USCT_SIM_OUTPUT');

%% ————————————— Universal Simulation Parameters —————————————
center_freq = 1.5e6;
f_sampling  = 12e6;
nCycles     = 5;
Amp_scaler  = 5e3;

endTime_us  = 180;
PML_size    = 20;
PML_alpha   = 50;

%% ————————————————— Grid & Domain —————————————————
dx = 290e-6;

Lx = 0.23; Ly = 0.23;
Nx = round(Lx / dx);
Ny = round(Ly / dx);

element_height = 19e-3;
Lz = 0.022;
Nz = round(Lz / dx);

while max(factor(Nx + 2*PML_size)) > 7, Nx = Nx + 1; end
while max(factor(Ny + 2*PML_size)) > 7, Ny = Ny + 1; end
while max(factor(Nz + 2*PML_size)) > 7, Nz = Nz + 1; end

fprintf('Grid: Nx=%d  Ny=%d  Nz=%d  (%.1f x %.1f x %.1f mm)\n', ...
    Nx, Ny, Nz, Nx*dx*1e3, Ny*dx*1e3, Nz*dx*1e3);
fprintf('  Computed grid (incl PML): %d x %d x %d  (factors: %s | %s | %s)\n', ...
    Nx+2*PML_size, Ny+2*PML_size, Nz+2*PML_size, ...
    mat2str(factor(Nx+2*PML_size)), mat2str(factor(Ny+2*PML_size)), mat2str(factor(Nz+2*PML_size)));

%% ————————————— Create k-Wave Grid —————————————
kgrid = kWaveGrid(Nx, dx, Ny, dx, Nz, dx);
dt    = 1 / f_sampling;
t_end = endTime_us * 1e-6;
kgrid.t_array = 0:dt:t_end;
num_time_steps = length(kgrid.t_array);
fprintf('Time array: %d steps, dt=%.2e s, total time=%.1f µs\n', ...
    num_time_steps, dt, t_end*1e6);

%% ————————————— Load & Center Ring Elements —————————————
load(getenv('RECON_CALIBRATION'), 'pos_ele');
x_m = pos_ele(:,1) - mean(pos_ele(:,1));
y_m = pos_ele(:,3) - mean(pos_ele(:,3));
z_mid = 0;
z_m = repmat(z_mid, size(x_m));
fprintf('Ring radius: %.1f mm  |  z_mid = %.4f mm\n', ...
    mean(sqrt(x_m.^2 + y_m.^2))*1e3, z_mid*1e3);

%% ——————————————— Element Selection ———————————————
allElems   = 1:256;
numAllElem = numel(allElems);
txElems    = 1:4:256;
numTx      = numel(txElems);

%% ——————————— Build Custom 3D Ring Array ———————————
element_diameter = 0.558e-3;
R_focus          = 75e-3;

N_v = 20; N_u = 1;
[u_vals, v_vals] = meshgrid( ...
    linspace(-element_diameter/2, element_diameter/2, N_u), ...
    linspace(-element_height/2,   element_height/2,   N_v));
phi = v_vals / R_focus;

ref_center = [0; 0; mean(kgrid.z_vec)];
pts_canonical = [ ...
    ref_center(1) - R_focus*(1 - cos(phi(:)))'; ...
    u_vals(:)'; ...
    ref_center(3) + R_focus*sin(phi(:))'];

element_area = element_diameter * element_height;

karray = kWaveArray();
for idx = allElems
    ctr   = [x_m(idx); y_m(idx); z_m(idx)];
    theta = atan2(ctr(2), ctr(1));
    Rz    = [cos(theta) -sin(theta) 0; sin(theta) cos(theta) 0; 0 0 1];
    pts   = ctr + Rz * (pts_canonical - ref_center);
    karray.addCustomElement(pts, element_area, 2, sprintf('Elem_%d', idx));
end

%% ——————————————————— Transmit Pulse ———————————————————
tx_signal = -Amp_scaler * toneBurst(f_sampling, center_freq, nCycles);

%% ——————————————— Discover All Phantoms ———————————————
phantomFiles = dir(fullfile(phantomBasePath, 'phantom_*.mat'));
phantomIDs   = cell(1, numel(phantomFiles));
for fi = 1:numel(phantomFiles)
    [~, fname] = fileparts(phantomFiles(fi).name);
    phantomIDs{fi} = fname(9:end);
end
fprintf('Found %d phantom(s) to simulate.\n', numel(phantomIDs));

%% ————————————— Precompute Source Mask & Distributed Signals —————————————
% These depend ONLY on the karray and kgrid geometry, NOT on the medium.
% They stay identical across all z-shifts and all phantoms.
fprintf('Precomputing source mask and distributed signals...\n');
precompTimer = tic;

source.p_mask = karray.getArrayBinaryMask(kgrid);

precomputed_source_p = cell(1, numTx);
for k = 1:numTx
    sourceSignal = zeros(numAllElem, length(tx_signal));
    sourceSignal(txElems(k), :) = tx_signal;
    precomputed_source_p{k} = karray.getDistributedSourceSignal(kgrid, sourceSignal);
end
fprintf('  Precomputation done (%.1f s)\n', toc(precompTimer));

%% ————————————— Sensor & Solver Arguments —————————————
sensor.mask   = source.p_mask;
sensor.record = {'p'};

% --- Temp file directory for k-Wave CUDA I/O ---
% kspaceFirstOrder3DG writes large HDF5 files (~15 GB each for this grid).
% Point this to a drive with enough free space (>50 GB recommended).
% IMPORTANT: Do NOT use tempdir (/tmp) — it shares the root partition and
% fills up after a few Tx events (~16 GB each), causing iostream/segfault.
kwave_temp_dir = getenv('USCT_KWAVE_TEMP');
if ~exist(kwave_temp_dir, 'dir'), mkdir(kwave_temp_dir); end
fprintf('k-Wave temp dir: %s\n', kwave_temp_dir);

% --- Pre-clean any leftover temp files from previous crashed runs ---
cleanKWaveTemp(kwave_temp_dir);

%% ——————————— Multi-Plane Z-Shift Configuration ———————————
% We define 4 z-offsets (in voxels) that shift the phantom relative to the
% transducer ring plane.  Offset = 0 means the phantom center aligns with
% the ring center (original behavior).  Positive offset shifts the phantom
% "up" (toward +z), so the ring sees a lower cross-section of the phantom.
%
% How to choose offsets:
%   The simulation slab is Nz voxels thick (~22 mm).  The phantom z-extent
%   is Nz_p voxels.  A shift of S voxels moves the visible cross-section
%   by S * dx meters.  We space them evenly across a range that keeps the
%   breast tissue well within the slab.  Adjust these as needed.

% --- Asymmetric z-plane placement ---
% Phantom convention:  z=1 → chest wall,  z=Nz_p → nipple.
% The ring sees phantom slice:  phantom_z = round(Nz_p/2) - z_off
%   → positive z_off  →  ring sees toward chest wall (lower z-index)
%   → negative z_off  →  ring sees toward nipple     (higher z-index)
%
% We want a LARGE margin from the nipple (don't sample too close to z=Nz_p)
% and a SMALL margin from the chest wall (can get close to z=1),
% with even spacing between the two bounds.

numPlanes = 4;
chest_margin_voxels  = 20;    % small margin from chest wall (z=1 end)
nipple_margin_voxels = 40;   % large margin from nipple     (z=Nz_p end)

% Will be computed per-phantom since Nz_p can vary; placeholder here.
z_offsets_voxels = [];  % filled inside the phantom loop
fprintf('Multi-plane config: %d planes, nipple margin=%d, chest margin=%d voxels\n', ...
    numPlanes, nipple_margin_voxels, chest_margin_voxels);

%% ========================================================================
%                        MAIN PHANTOM LOOP
%  ========================================================================
for pIdx = 1:numel(phantomIDs)
% for pIdx = 20:20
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

    %% --- 2. Compute z-offsets for this phantom --------------------------
    % Phantom slice seen by ring:  pz = round(Nz_p/2) - z_off
    % Chest bound:    pz >= chest_margin           →  z_off <= round(Nz_p/2) - chest_margin
    % Nipple bound:   pz <= Nz_p - nipple_margin   →  z_off >= round(Nz_p/2) - (Nz_p - nipple_margin)
    pz_center = round(Nz_p / 2);
    z_off_max = pz_center - chest_margin_voxels;              % most toward chest wall (low z)
    z_off_min = pz_center - (Nz_p - nipple_margin_voxels);   % most toward nipple (high z)

    if z_off_max <= z_off_min
        warning('Phantom %s z-extent (%d) too small for requested margins. Using single center plane.', ...
            phantomID, Nz_p);
        z_offsets_voxels = 0;
    else
        z_offsets_voxels = round(linspace(z_off_min, z_off_max, numPlanes));
    end

    % Print the plan: which phantom z-slices will be sampled
    pz_slices = pz_center - z_offsets_voxels;
    fprintf('  z-offsets: [%s] voxels\n', num2str(z_offsets_voxels));
    fprintf('  → phantom slices: [%s] / %d  (1=chest, %d=nipple)\n', ...
        num2str(pz_slices), Nz_p, Nz_p);
    fprintf('  → spacing: %.2f mm between planes\n', ...
        mean(diff(sort(pz_slices))) * dx * 1e3);

    %% --- 3. Output directory --------------------------------------------
    destPath = fullfile(destBasePath, phantomID);
    if ~exist(destPath, 'dir'), mkdir(destPath); end

    %% --- RESUME: skip this phantom if ALL z-plane outputs exist ----------
    allPlanesDone = true;
    for zChk = 1:numel(z_offsets_voxels)
        chkFile = fullfile(destPath, ...
            sprintf('kWave_phantom_%s_zoff%+d.mat', phantomID, z_offsets_voxels(zChk)));
        if ~exist(chkFile, 'file')
            allPlanesDone = false;
            break;
        end
    end
    if allPlanesDone
        fprintf('  [SKIP] All %d z-planes already complete for phantom %s\n', ...
            numel(z_offsets_voxels), phantomID);
        continue;
    end

    %% --- 4. Loop over z-planes ------------------------------------------
    for zIdx = 1:numel(z_offsets_voxels)
        z_off = z_offsets_voxels(zIdx);
        planeTimer = tic;

        fprintf('\n  --- Z-plane %d/%d  (offset = %+d voxels = %+.2f mm) ---\n', ...
            zIdx, numel(z_offsets_voxels), z_off, z_off*dx*1e3);

        % --- RESUME: skip this z-plane if the final output already exists ---
        outFile = fullfile(destPath, ...
            sprintf('kWave_phantom_%s_zoff%+d.mat', phantomID, z_off));
        if exist(outFile, 'file')
            fprintf('    [SKIP] Output already exists: %s\n', outFile);
            continue;
        end

        %% --- 3a. Embed phantom with z-offset into simulation domain -----
        % The transducer ring sits at the z-center of the simulation grid.
        % By shifting the phantom's z-insertion index by z_off, a different
        % cross-section of the phantom aligns with the ring plane.
        %
        % Convention:  z_off > 0  shifts phantom toward +z  →  ring sees a
        %              slice closer to the phantom's -z end (and vice versa).

        cMap   = c0   * ones(Nx, Ny, Nz);
        rhoMap = rho0 * ones(Nx, Ny, Nz);
        aaMap  = aa0  * ones(Nx, Ny, Nz);

        % Base centered insertion indices (same as original)
        ix_s = round((Nx - Nx_p)/2) + 1;  ix_e = ix_s + Nx_p - 1;
        iy_s = round((Ny - Ny_p)/2) + 1;  iy_e = iy_s + Ny_p - 1;
        iz_s = round((Nz - Nz_p)/2) + 1;  iz_e = iz_s + Nz_p - 1;

        % Apply z-offset: shift the phantom insertion window
        iz_s = iz_s + z_off;
        iz_e = iz_e + z_off;

        % Phantom source indices (what part of the phantom we actually use)
        px_s = 1; px_e = Nx_p;
        py_s = 1; py_e = Ny_p;
        pz_s = 1; pz_e = Nz_p;

        % Clamp to grid boundaries
        if ix_s < 1, px_s = 2 - ix_s; ix_s = 1; end
        if ix_e > Nx, px_e = Nx_p - (ix_e - Nx); ix_e = Nx; end
        if iy_s < 1, py_s = 2 - iy_s; iy_s = 1; end
        if iy_e > Ny, py_e = Ny_p - (iy_e - Ny); iy_e = Ny; end
        if iz_s < 1, pz_s = 2 - iz_s; iz_s = 1; end
        if iz_e > Nz, pz_e = Nz_p - (iz_e - Nz); iz_e = Nz; end

        cMap  (ix_s:ix_e, iy_s:iy_e, iz_s:iz_e) = pSOS(px_s:px_e, py_s:py_e, pz_s:pz_e);
        rhoMap(ix_s:ix_e, iy_s:iy_e, iz_s:iz_e) = pRho(px_s:px_e, py_s:py_e, pz_s:pz_e);
        aaMap (ix_s:ix_e, iy_s:iy_e, iz_s:iz_e) = pAA (px_s:px_e, py_s:py_e, pz_s:pz_e);

        medium.sound_speed = cMap;
        medium.density     = rhoMap;
        medium.alpha_coeff = aaMap;
        medium.alpha_power = 1.01;
        medium.alpha_mode  = 'no_dispersion';

        %% --- 3b. Extract ground-truth cross-section at the ring plane ---
        % The ring sits at the z-center of the simulation grid.
        % We extract the 2D XY slice at that z-index from the embedded maps.
        iz_ring = round(Nz / 2);   % z-index of ring plane in simulation grid

        gt_sos_slice   = single(squeeze(cMap(:, :, iz_ring)));    % [Nx x Ny]
        gt_atten_slice = single(squeeze(aaMap(:, :, iz_ring)));   % [Nx x Ny]

        % Also compute which phantom z-index this corresponds to, for reference
        % phantom_z_center_in_grid = round((Nz - Nz_p)/2) + 1 + z_off + round(Nz_p/2)
        % ring sees phantom slice at:  phantom_z_idx = round(Nz_p/2) - z_off
        phantom_z_idx = round(Nz_p / 2) - z_off;
        fprintf('    Ring plane (grid iz=%d) sees phantom z-slice %d / %d\n', ...
            iz_ring, phantom_z_idx, Nz_p);

        % Sanity check: ensure the ring plane sees actual tissue
        if phantom_z_idx < 1 || phantom_z_idx > Nz_p
            warning('z_off=%+d puts ring plane OUTSIDE phantom volume! Skipping.', z_off);
            continue;
        end

        %% --- 3c. Save ground-truth slices --------------------------------
        gtFile = fullfile(destPath, sprintf('gt_slice_%s_zoff%+d.mat', phantomID, z_off));
        save(gtFile, 'gt_sos_slice', 'gt_atten_slice', 'phantom_z_idx', ...
            'z_off', 'dx', 'iz_ring', '-v7');
        fprintf('    Saved GT: %s\n', gtFile);

        %% --- 3d. Run Tx events via template-based CUDA invocation ----------
        % OPTIMIZATION: kspaceFirstOrder3DG re-runs the full MATLAB
        % preprocessing (~45 s) and re-writes all 2.3 GB of input HDF5
        % for EVERY Tx, even though only p_source_input (306 MB) changes.
        % Instead we:
        %   1) Generate the input HDF5 once via kspaceFirstOrder3D's
        %      SaveToDisk mode (runs the preprocessing + writes once).
        %   2) For each Tx, overwrite just /p_source_input via h5write
        %      and call the CUDA binary directly.
        % This eliminates ~45 s of redundant work per Tx.

        tmpTxDir = fullfile(destPath, sprintf('tmp_tx_zoff%+d', z_off));
        if ~exist(tmpTxDir, 'dir'), mkdir(tmpTxDir); end

        fprintf('    Starting %d sequential GPU transmit events...\n', numTx);
        simTimer = tic;

        % --- Check whether any Tx still needs to run ----------------------
        anyTxNeeded = false;
        for k = 1:numTx
            if ~exist(fullfile(tmpTxDir, sprintf('tx_%03d.mat', k)), 'file')
                anyTxNeeded = true; break;
            end
        end

        % --- CUDA binary info (resolved once) -----------------------------
        cuda_bin_path = fullfile(kWavePath, 'binaries');
        cuda_bin_name = 'kspaceFirstOrder-CUDA';
        template_h5   = fullfile(kwave_temp_dir, 'template_input.h5');
        output_h5     = fullfile(kwave_temp_dir, 'cuda_output.h5');

        % --- Generate template input HDF5 for this z-plane ----------------
        if anyTxNeeded
            if exist(template_h5, 'file'), delete(template_h5); end
            cleanKWaveTemp(kwave_temp_dir);

            source.p = precomputed_source_p{1};
            fprintf('    Generating template input HDF5 ...\n');
            templateTimer = tic;
            try
                kspaceFirstOrder3D(kgrid, medium, source, sensor, ...
                    'PlotPML', false, 'PMLSize', PML_size, ...
                    'PMLAlpha', PML_alpha, 'PMLInside', false, ...
                    'SaveToDisk', template_h5);
            catch ME
                fprintf('    [ERROR] Template generation failed: %s\n', ME.message);
                if exist(template_h5, 'file'), delete(template_h5); end
                cleanKWaveTemp(kwave_temp_dir);
                rethrow(ME);
            end
            fprintf('    Template generated in %.1f s (%.1f GB)\n', ...
                toc(templateTimer), dir(template_h5).bytes / 1e9);
        end

        for k = 1:numTx
            % --- RESUME: skip this Tx if its temp file already exists ------
            tmpFile = fullfile(tmpTxDir, sprintf('tx_%03d.mat', k));
            if exist(tmpFile, 'file')
                fprintf('    Tx %3d/%d (elem %3d) ... [SKIP] temp file exists\n', k, numTx, txElems(k));
                continue;
            end

            txTimer = tic;
            fprintf('    Tx %3d/%d (elem %3d) ... ', k, numTx, txElems(k));

            % --- Update source signal in template (Tx 1 already correct) ---
            if k > 1
                new_p = single(precomputed_source_p{k});
                h5write(template_h5, '/p_source_input', ...
                    reshape(new_p, [size(new_p,1), size(new_p,2), 1]));
            end

            % --- Delete stale output & call CUDA binary directly -----------
            if exist(output_h5, 'file'), delete(output_h5); end
            cuda_cmd = sprintf( ...
                'export LD_LIBRARY_PATH=; cd "%s"; ./%s -i "%s" -o "%s" --p_raw', ...
                cuda_bin_path, cuda_bin_name, template_h5, output_h5);
            [cuda_status, ~] = system(cuda_cmd, '-echo');
            if cuda_status ~= 0
                fprintf('\n    [ERROR] CUDA binary exit code %d on Tx %d\n', cuda_status, k);
                if exist(output_h5, 'file'), delete(output_h5); end
                cleanKWaveTemp(kwave_temp_dir);
                error('kwave:cudaFailed', ...
                    'CUDA binary failed with exit code %d on Tx %d', cuda_status, k);
            end

            % --- Read pressure data from output ----------------------------
            p_raw = h5read(output_h5, '/p');
            delete(output_h5);

            % Combine sensor data (binary mask → array elements)
            sensor_data = karray.combineSensorData(kgrid, p_raw);

            % Save this Tx's sensor_data to a temp file
            sensor_data_single = single(sensor_data);
            save(tmpFile, 'sensor_data_single', '-v7');
            clear sensor_data sensor_data_single p_raw;

            % --- Clean up leaked FDs (template_input.h5 is safe) -----------
            cleanKWaveTemp(kwave_temp_dir);

            fprintf('done (%.1f s, %.0f GB free)\n', toc(txTimer), ...
                getFreeDiskGB(kwave_temp_dir));
        end

        % --- Delete template after all Tx for this z-plane ----------------
        if exist(template_h5, 'file'), delete(template_h5); end
        cleanKWaveTemp(kwave_temp_dir);

        simElapsed = toc(simTimer);
        fprintf('    All Tx done in %.1f min  (%.1f s per Tx)\n', ...
            simElapsed/60, simElapsed/numTx);

        %% --- 3e. Assemble & save waveform dataset -------------------------
        fprintf('    Assembling full_dataset from %d temp files...\n', numTx);
        full_dataset = zeros(num_time_steps, numAllElem, numTx, 'single');
        for k = 1:numTx
            tmpFile = fullfile(tmpTxDir, sprintf('tx_%03d.mat', k));
            tmp = load(tmpFile, 'sensor_data_single');
            full_dataset(:, :, k) = tmp.sensor_data_single';
            delete(tmpFile);   % free disk space immediately
        end
        clear tmp;

        % Remove the (now empty) temp directory
        rmdir(tmpTxDir);

        time = single(kgrid.t_array(:));
        outFile = fullfile(destPath, ...
            sprintf('kWave_phantom_%s_zoff%+d.mat', phantomID, z_off));
        save(outFile, 'full_dataset', 'time', 'z_off', 'phantom_z_idx', '-v7');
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

%% ========================================================================
%                       LOCAL HELPER FUNCTIONS
%  ========================================================================

function cleanKWaveTemp(tmpDir)
%CLEANKWAVETEMP  Delete kwave_*.h5 files AND free disk from leaked HDF5 FDs.
%
%   PROBLEM:  MATLAB's h5read/h5create/h5write open HDF5 files via the
%   low-level HDF5 library but NEVER close them.  k-Wave calls delete()
%   at the end of kspaceFirstOrder3DC, which unlinks the filenames — but
%   MATLAB still holds open file descriptors (7 per file).  On Linux,
%   unlink() does NOT free disk blocks while any FD is open.  Each Tx
%   therefore leaks ~17 GB (2.3 GB input + 15 GB output) of "phantom"
%   disk usage that only gets freed when MATLAB exits.
%
%   H5ML.close_open_handles() does NOT reliably fix this (tested R2023+).
%
%   SOLUTION:  After deleting the files normally, use a shell command to
%   truncate all deleted-but-open files via /proc/self/fd.  This zeros
%   out the blocks that Linux is still holding for the leaked FDs,
%   reclaiming the disk space immediately without restarting MATLAB.

    % --- Step 1: Try to close HDF5 handles (best effort, often insufficient) ---
    try H5ML.close_open_handles(); catch; end

    % --- Step 2: Delete any remaining files from the directory ---
    h5files = dir(fullfile(tmpDir, 'kwave_*.h5'));
    for ii = 1:numel(h5files)
        fpath = fullfile(h5files(ii).folder, h5files(ii).name);
        try delete(fpath); catch; end
    end

    % --- Step 3: Truncate ALL deleted-but-open files held by MATLAB ---
    % This is the only reliable way to reclaim disk space from leaked FDs.
    % It iterates over /proc/<PID>/fd, finds symlinks marked "(deleted)",
    % and truncates them to zero bytes.  Safe: the files are already
    % unlinked, so no live data is lost.
    %
    % IMPORTANT: We must use MATLAB's actual PID, NOT /proc/self/fd.
    % system() spawns a child shell; /proc/self in that child refers to
    % the shell process, which does NOT inherit the leaked HDF5 FDs
    % (they are closed on exec via O_CLOEXEC).
    myPid = feature('getpid');
    [~, ~] = system(sprintf([ ...
        'for fd in /proc/%d/fd/*; do ' ...
        '  if [ -L "$fd" ] && readlink "$fd" 2>/dev/null | grep -q "(deleted)"; then ' ...
        '    : > "$fd" 2>/dev/null; ' ...
        '  fi; ' ...
        'done'], myPid));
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