%% ========================================================================
%  Deliverable 3 (`6g-beyond-sight-physical-ai`):
%  12.0 GHz FR3 Blind-Corner NLOS Virtual-Mirror Kinematic Kalman Tracker
%  & Division-Free Time-to-Collision (`TTC`) Accelerator (`NLOS_EKF_TTC_DUT`)
%  Programmatic MATLAB R2025a Simulink Model + HDL Coder Verilog Generation
%  ========================================================================
%  Hardware Datapath Architecture (`NLOS_EKF_TTC_DUT`):
%    - Precision : Q4.11 signed 16-bit fixed-point (`fixdt(1,16,0)`, 1.0 = 2048)
%    - Throughput: 1 complete blind-corner NLOS virtual-mirror unfold + kinematic
%                  Kalman state update + TTC emergency braking decision per step!
%                  With feedback state (`x_est`, `y_est`, `vx_est`, `valid_hits`),
%                  1 step executes every clock cycle (`II = 1`, synchronous 1-step
%                  registered state loop + automatic track reset every 32 steps!).
%    - Multipliers: 6 signed 16x16 DSP multipliers (`0` hardware dividers, `0` LUTs):
%        * `img_dx = sat16((r_nlos * sin_az) >> 11)`
%        * `img_dy = sat16((r_nlos * cos_az) >> 11)`
%        * `ego_vc = (ego_vy * cos_az) >> 11`
%        * `dx_dt  = (vx_est * 102) >> 11`
%        * `tgt_hz = (max(vx_est, 0) * 4301) >> 11`
%        * `ego_hz = (max(ego_vy, 0) * 4301) >> 11`
%    - Verification: Simulates all 1,024 beats (`32` distinct 32-step blind-corner
%                    encounters = `8,192` int16 output words) from Stage 2 and
%                    asserts `0 / 8,192` bit mismatches!
%  ========================================================================

clear; clc; close all;

projRoot  = fileparts(fileparts(mfilename('fullpath')));
stage2Dir = fullfile(projRoot, '02_warp_sionna_nlos', 'export');
workDir   = fullfile(projRoot, '03_simulink_rtl');
exportDir = fullfile(workDir, 'export');
hdlDir    = fullfile(workDir, 'hdlsrc');
if ~exist(exportDir, 'dir'), mkdir(exportDir); end
if ~exist(hdlDir, 'dir'),    mkdir(hdlDir);    end
cd(workDir);

fprintf('[Simulink-NLOS] Loading Stage 2 Q4.11 128-bit AXI-DMA blind-corner stimulus & golden outputs...\n');
axisTx = int16(readmatrix(fullfile(stage2Dir, 'axis_dma_nlos_ekf_tx_1024x8_s16.csv')));
goldRx = int16(readmatrix(fullfile(stage2Dir, 'golden_nlos_ekf_rx_1024x8_s16.csv')));

N_STEPS = 1024;
assert(size(axisTx, 1) == N_STEPS && size(axisTx, 2) == 8, 'Unexpected axisTx shape');
assert(size(goldRx, 1) == N_STEPS && size(goldRx, 2) == 8, 'Unexpected goldRx shape');

nFlush = 8;
nTotal = N_STEPS + nFlush;
tVec   = (0:nTotal-1)';

valIn  = false(nTotal, 1);
rstTrk = false(nTotal, 1);
inMat  = int16(zeros(nTotal, 8));

valIn(1:N_STEPS)    = true;
rstTrk(1:32:N_STEPS)= true; % Reset EKF track state on step 0 of each 32-step encounter!
inMat(1:N_STEPS, :) = axisTx;

ts_valid   = timeseries(valIn, tVec);
ts_trk_rst = timeseries(rstTrk, tVec);
ts_ey      = timeseries(fi(inMat(:, 1), 1, 16, 0), tVec);
ts_evy     = timeseries(fi(inMat(:, 2), 1, 16, 0), tVec);
ts_mw      = timeseries(fi(inMat(:, 3), 1, 16, 0), tVec);
ts_rn      = timeseries(fi(inMat(:, 4), 1, 16, 0), tVec);
ts_saz     = timeseries(fi(inMat(:, 5), 1, 16, 0), tVec);
ts_caz     = timeseries(fi(inMat(:, 6), 1, 16, 0), tVec);
ts_vr      = timeseries(fi(inMat(:, 7), 1, 16, 0), tVec);
ts_snr     = timeseries(fi(inMat(:, 8), 1, 16, 0), tVec);

%% 2. Programmatically Build Simulink Model (`nlos_ekf_ttc_core.slx`)
mdl = 'nlos_ekf_ttc_core';
if bdIsLoaded(mdl), close_system(mdl, 0); end
slxPath = fullfile(workDir, [mdl '.slx']);
if exist(slxPath, 'file'), delete(slxPath); end

new_system(mdl);
load_system(mdl);

set_param(mdl, ...
    'SolverType', 'Fixed-step', ...
    'Solver', 'FixedStepDiscrete', ...
    'FixedStep', '1', ...
    'StartTime', '0', ...
    'StopTime', num2str(nTotal - 1), ...
    'SingleTaskRateTransMsg', 'none', ...
    'AlgebraicLoopMsg', 'error');

try
    hdlsetup(mdl);
catch
end
set_param(mdl, 'StopTime', num2str(nTotal - 1), 'FixedStep', '1');

inSpecs = {
    'stim_val', 'ts_valid',   'valid_in';
    'stim_rst', 'ts_trk_rst', 'track_rst_in';
    'stim_ey',  'ts_ey',      'ego_y_q11';
    'stim_evy', 'ts_evy',     'ego_vy_q11';
    'stim_mw',  'ts_mw',      'mirror_w_q11';
    'stim_rn',  'ts_rn',      'r_nlos_q11';
    'stim_saz', 'ts_saz',     'sin_az_q11';
    'stim_caz', 'ts_caz',     'cos_az_q11';
    'stim_vr',  'ts_vr',      'vr_nlos_q11';
    'stim_snr', 'ts_snr',     'snr_valid_q11';
};

dut = [mdl '/NLOS_EKF_TTC_DUT'];
add_block('simulink/Ports & Subsystems/Subsystem', dut, 'Position', [250, 30, 620, 620]);
Simulink.SubSystem.deleteContents(dut);

for k = 1:size(inSpecs, 1)
    yTop = 35 + 55*(k-1);
    add_block('simulink/Sources/From Workspace', [mdl '/' inSpecs{k,1}], ...
        'VariableName', inSpecs{k,2}, 'SampleTime', '1', 'Interpolate', 'off', ...
        'OutputAfterFinalValue', 'Holding final value', 'Position', [35, yTop, 170, yTop+24]);
    add_block('simulink/Sources/In1', [dut '/' inSpecs{k,3}], 'Position', [25, yTop, 60, yTop+18]);
end

% Add MATLAB Function block inside DUT implementing exact division-free Q4.11 hardware datapath
% (HDL Coder compiles persistent registers + fixed-point integer arithmetic directly to clean RTL!)
emBlk = [dut '/VirtualMirror_EKF_TTC_Engine'];
add_block('simulink/User-Defined Functions/MATLAB Function', emBlk, 'Position', [185, 80, 465, 540]);

rt = sfroot;
chart = rt.find('-isa', 'Stateflow.EMChart', 'Path', emBlk);
chart.Script = strjoin({
'function [valid_out, x_est_out, y_est_out, vx_est_out, x_meas_out, y_meas_out, risk_out, brake_out, hits_out] = VirtualMirror_EKF_TTC_Engine(valid_in, track_rst_in, ego_y_q11, ego_vy_q11, mirror_w_q11, r_nlos_q11, sin_az_q11, cos_az_q11, vr_nlos_q11, snr_valid_q11)'
'%#codegen'
'persistent s1_v s1_rst s1_ey s1_evy s1_xm s1_ym s1_vxm s1_snr x_reg y_reg vx_reg hits_reg s2_v s2_xn s2_yn s2_vxn s2_hn s2_xm s2_ym s2_ey s2_evy v_pipe xr_p yr_p vxr_p xmr_p ymr_p rsk_p brk_p hts_p'
'if isempty(s1_v),     s1_v     = false;         end'
'if isempty(s1_rst),   s1_rst   = false;         end'
'if isempty(s1_ey),    s1_ey    = fi(0,1,16,0);  end'
'if isempty(s1_evy),   s1_evy   = fi(0,1,16,0);  end'
'if isempty(s1_xm),    s1_xm    = fi(0,1,16,0);  end'
'if isempty(s1_ym),    s1_ym    = fi(0,1,16,0);  end'
'if isempty(s1_vxm),   s1_vxm   = fi(0,1,16,0);  end'
'if isempty(s1_snr),   s1_snr   = fi(0,1,16,0);  end'
'if isempty(x_reg),    x_reg    = fi(0,1,16,0);  end'
'if isempty(y_reg),    y_reg    = fi(0,1,16,0);  end'
'if isempty(vx_reg),   vx_reg   = fi(0,1,16,0);  end'
'if isempty(hits_reg), hits_reg = fi(0,1,16,0);  end'
'if isempty(s2_v),     s2_v     = false;         end'
'if isempty(s2_xn),    s2_xn    = fi(0,1,16,0);  end'
'if isempty(s2_yn),    s2_yn    = fi(0,1,16,0);  end'
'if isempty(s2_vxn),   s2_vxn   = fi(0,1,16,0);  end'
'if isempty(s2_hn),    s2_hn    = fi(0,1,16,0);  end'
'if isempty(s2_xm),    s2_xm    = fi(0,1,16,0);  end'
'if isempty(s2_ym),    s2_ym    = fi(0,1,16,0);  end'
'if isempty(s2_ey),    s2_ey    = fi(0,1,16,0);  end'
'if isempty(s2_evy),   s2_evy   = fi(0,1,16,0);  end'
'if isempty(v_pipe),   v_pipe   = false;         end'
'if isempty(xr_p),     xr_p     = fi(0,1,16,0);  end'
'if isempty(yr_p),     yr_p     = fi(0,1,16,0);  end'
'if isempty(vxr_p),    vxr_p    = fi(0,1,16,0);  end'
'if isempty(xmr_p),    xmr_p    = fi(0,1,16,0);  end'
'if isempty(ymr_p),    ymr_p    = fi(0,1,16,0);  end'
'if isempty(rsk_p),    rsk_p    = fi(0,1,16,0);  end'
'if isempty(brk_p),    brk_p    = fi(0,1,16,0);  end'
'if isempty(hts_p),    hts_p    = fi(0,1,16,0);  end'
''
'valid_out  = v_pipe;'
'x_est_out  = xr_p;'
'y_est_out  = yr_p;'
'vx_est_out = vxr_p;'
'x_meas_out = xmr_p;'
'y_meas_out = ymr_p;'
'risk_out   = rsk_p;'
'brake_out  = brk_p;'
'hits_out   = hts_p;'
''
'% ---- Stage 3 (reads s2_* registers, writes output registers) ----'
'if s2_v'
'    ey2  = int32(s2_ey);'
'    evy2 = int32(s2_evy);'
'    xn2  = int32(s2_xn);'
'    yn2  = int32(s2_yn);'
'    vxn2 = int32(s2_vxn);'
'    hn2  = int32(s2_hn);'
''
'    if -ey2 > int32(0), d_ego = -ey2; else, d_ego = int32(0); end'
'    if -xn2 > int32(0), d_tgt = -xn2; else, d_tgt = int32(0); end'
'    if vxn2 > int32(0), vx_pos = vxn2; else, vx_pos = int32(0); end'
'    if evy2 > int32(0), ev_pos = evy2; else, ev_pos = int32(0); end'
''
'    tgt_reach = bitsra(vx_pos * int32(4301), 11);'
'    ego_reach = bitsra(ev_pos * int32(4301), 11);'
'    if yn2 < int32(0), abs_y = -yn2; else, abs_y = yn2; end'
''
'    if (hn2 >= int32(2)) && (vxn2 > int32(614)) && (d_tgt <= tgt_reach) && (d_ego <= ego_reach) && (abs_y <= int32(4608))'
'        raw_r = int32(4096) - bitsra(d_tgt + d_ego, 2);'
'        if raw_r < int32(512), raw_r = int32(512); end'
'        rsk = sat16_i32(raw_r);'
'        brk = int32(2048);'
'    else'
'        rsk = int32(0);'
'        brk = int32(0);'
'    end'
''
'    v_pipe = true;'
'    xr_p   = s2_xn;'
'    yr_p   = s2_yn;'
'    vxr_p  = s2_vxn;'
'    xmr_p  = s2_xm;'
'    ymr_p  = s2_ym;'
'    rsk_p  = fi(rsk, 1, 16, 0);'
'    brk_p  = fi(brk, 1, 16, 0);'
'    hts_p  = s2_hn;'
'else'
'    v_pipe = false;'
'end'
''
'% ---- Stage 2 (reads s1_* + EKF state registers, updates EKF + writes s2_*) ----'
'if s1_v'
'    if s1_rst'
'        x_prev  = int32(0);'
'        y_prev  = int32(0);'
'        vx_prev = int32(0);'
'        h_prev  = int32(0);'
'    else'
'        x_prev  = int32(x_reg);'
'        y_prev  = int32(y_reg);'
'        vx_prev = int32(vx_reg);'
'        h_prev  = int32(hits_reg);'
'    end'
''
'    xm1  = int32(s1_xm);'
'    ym1  = int32(s1_ym);'
'    vxm1 = int32(s1_vxm);'
'    snr1 = int32(s1_snr);'
''
'    xp = sat16_i32(x_prev + bitsra(vx_prev * int32(102), 11));'
'    yp = y_prev;'
''
'    if snr1 > int32(2048)'
'        if h_prev == int32(0)'
'            xn  = xm1;'
'            yn  = ym1;'
'            vxn = vxm1;'
'        else'
'            inn_x = xm1 - xp;'
'            inn_y = ym1 - yp;'
'            inn_v = vxm1 - vx_prev;'
'            xn  = sat16_i32(xp + bitsra(inn_x * int32(3), 3));'
'            yn  = sat16_i32(yp + bitsra(inn_y * int32(3), 3));'
'            vxn = sat16_i32(vx_prev + bitsra(inn_v, 2));'
'        end'
'        if h_prev < int32(1024)'
'            hn = h_prev + int32(1);'
'        else'
'            hn = h_prev;'
'        end'
'    else'
'        xn  = xp;'
'        yn  = yp;'
'        vxn = vx_prev;'
'        hn  = h_prev;'
'    end'
''
'    x_reg    = fi(xn,  1, 16, 0);'
'    y_reg    = fi(yn,  1, 16, 0);'
'    vx_reg   = fi(vxn, 1, 16, 0);'
'    hits_reg = fi(hn,  1, 16, 0);'
''
'    s2_v   = true;'
'    s2_xn  = fi(xn,  1, 16, 0);'
'    s2_yn  = fi(yn,  1, 16, 0);'
'    s2_vxn = fi(vxn, 1, 16, 0);'
'    s2_hn  = fi(hn,  1, 16, 0);'
'    s2_xm  = s1_xm;'
'    s2_ym  = s1_ym;'
'    s2_ey  = s1_ey;'
'    s2_evy = s1_evy;'
'else'
'    s2_v   = false;'
'end'
''
'% ---- Stage 1 (reads input ports, runs Virtual-Mirror Unfold DSPs, writes s1_*) ----'
'if valid_in'
'    ey0  = int32(ego_y_q11);'
'    evy0 = int32(ego_vy_q11);'
'    mw0  = int32(mirror_w_q11);'
'    rn0  = int32(r_nlos_q11);'
'    saz0 = int32(sin_az_q11);'
'    caz0 = int32(cos_az_q11);'
'    vrn0 = int32(vr_nlos_q11);'
''
'    img_dx = sat16_i32(bitsra(rn0 * saz0, 11));'
'    img_dy = sat16_i32(bitsra(rn0 * caz0, 11));'
'    xm0    = sat16_i32(int32(2) * mw0 - img_dx);'
'    ym0    = sat16_i32(ey0 + img_dy);'
'    vxm0   = sat16_i32(vrn0 - bitsra(evy0 * caz0, 11));'
''
'    s1_v   = true;'
'    s1_rst = logical(track_rst_in);'
'    s1_ey  = fi(ey0,  1, 16, 0);'
'    s1_evy = fi(evy0, 1, 16, 0);'
'    s1_xm  = fi(xm0,  1, 16, 0);'
'    s1_ym  = fi(ym0,  1, 16, 0);'
'    s1_vxm = fi(vxm0, 1, 16, 0);'
'    s1_snr = fi(int32(snr_valid_q11), 1, 16, 0);'
'else'
'    s1_v   = false;'
'end'
'end'
''
'function y = sat16_i32(u)'
'if u > int32(32767)'
'    y = int32(32767);'
'elseif u < int32(-32768)'
'    y = int32(-32768);'
'else'
'    y = u;'
'end'
'end'
}, newline);

for k = 1:size(inSpecs, 1)
    add_line(dut, [inSpecs{k,3} '/1'], sprintf('VirtualMirror_EKF_TTC_Engine/%d', k), 'autorouting', 'on');
end

outNames = {
    'valid_out',   'out_valid';
    'x_est_q11',   'out_x_est';
    'y_est_q11',   'out_y_est';
    'vx_est_q11',  'out_vx_est';
    'x_meas_q11',  'out_x_meas';
    'y_meas_q11',  'out_y_meas';
    'risk_q11',    'out_risk';
    'brake_q11',   'out_brake';
    'hits_q11',    'out_hits';
};

for k = 1:size(outNames, 1)
    yTop = 45 + 60*(k-1);
    add_block('simulink/Sinks/Out1', [dut '/' outNames{k,1}], 'Position', [545, yTop, 580, yTop+18]);
    add_line(dut, sprintf('VirtualMirror_EKF_TTC_Engine/%d', k), [outNames{k,1} '/1'], 'autorouting', 'on');

    add_block('simulink/Sinks/To Workspace', [mdl '/' outNames{k,2}], ...
        'VariableName', outNames{k,2}, 'SaveFormat', 'Array', ...
        'Position', [715, yTop, 830, yTop+24]);
    add_line(mdl, sprintf('NLOS_EKF_TTC_DUT/%d', k), [outNames{k,2} '/1'], 'autorouting', 'on');
end

for k = 1:size(inSpecs, 1)
    add_line(mdl, [inSpecs{k,1} '/1'], sprintf('NLOS_EKF_TTC_DUT/%d', k), 'autorouting', 'on');
end

save_system(mdl, slxPath);
fprintf('[Simulink-NLOS] Saved model: %s\n', slxPath);

fprintf('[Simulink-NLOS] Simulating 1,024 blind-corner steps (32 encounters, 8,192 int16 output words)...\n');
try
    simOut = sim(mdl);
catch ME
    disp(getReport(ME, 'extended'));
    rethrow(ME);
end

vOut = logical(simOut.get('out_valid'));
validIdx = find(vOut);
assert(numel(validIdx) == N_STEPS, sprintf('Valid count mismatch: got %d', numel(validIdx)));

simMat = int16(zeros(N_STEPS, 8));
cols = {'out_x_est', 'out_y_est', 'out_vx_est', 'out_x_meas', 'out_y_meas', 'out_risk', 'out_brake', 'out_hits'};
for c = 1:8
    vec = int16(simOut.get(cols{c}));
    simMat(:, c) = vec(validIdx);
end

diffs = abs(int32(simMat) - int32(goldRx));
maxDiff = int32(max(diffs(:)));
nMismatches = int32(sum(diffs(:) > 0));

interleaved = reshape(simMat.', 1, []);
crcHex = compute_crc32_hex(typecast(int16(interleaved), 'uint8'));

fprintf('[Simulink-NLOS] Bit-Exact Check vs Python Q4.11: Mismatches = %d / %d (MaxDiff = %d, CRC-32 = %s)\n', ...
    nMismatches, N_STEPS * 8, maxDiff, crcHex);
assert(nMismatches == 0 && maxDiff == 0, 'Simulink NLOS EKF+TTC bit-exact verification FAILED!');

fprintf('[Simulink-NLOS] Generating synthesizable Verilog RTL via Simulink HDL Coder (`makehdl`)...\n');
makehdl(dut, ...
    'TargetLanguage', 'Verilog', ...
    'TargetDirectory', hdlDir, ...
    'ResetType', 'Synchronous', ...
    'ResetAssertedLevel', 'Active-high', ...
    'MinimizeClockEnables', 'off', ...
    'GenerateHDLTestBench', 'off');

rtlMain = fullfile(hdlDir, mdl, 'NLOS_EKF_TTC_DUT.v');
assert(exist(rtlMain, 'file') == 2, 'Generated Verilog top module missing!');
vFiles = dir(fullfile(hdlDir, mdl, '*.v'));

summaryStruct = struct( ...
    'simulink_model', [mdl '.slx'], ...
    'top_rtl_module', 'NLOS_EKF_TTC_DUT', ...
    'generated_verilog_files', numel(vFiles), ...
    'pipeline_latency_cycles', int32(validIdx(1) - 1), ...
    'initiation_interval_clocks', int32(1), ...
    'algorithmic_16x16_multipliers', int32(6), ...
    'hardware_dividers', int32(0), ...
    'encounters_per_dma_frame', int32(32), ...
    'steps_per_encounter', int32(32), ...
    'total_beats_verified', int32(N_STEPS), ...
    'total_int16_words_verified', int32(N_STEPS * 8), ...
    'bit_exact_mismatches_vs_python', int32(nMismatches), ...
    'max_abs_lsb_diff', int32(maxDiff), ...
    'simulink_output_crc32_hex', crcHex);

fid = fopen(fullfile(exportDir, 'simulink_nlos_ekf_verification.json'), 'w');
fwrite(fid, jsonencode(summaryStruct, 'PrettyPrint', true), 'char');
fclose(fid);
close_system(mdl, 0);
fprintf('[Simulink-NLOS] Stage 3 COMPLETE (0 mismatches, CRC %s, %d Verilog files generated)!\n', ...
    crcHex, numel(vFiles));

function hexStr = compute_crc32_hex(u8vec)
    crc = uint32(hex2dec('FFFFFFFF'));
    poly = uint32(hex2dec('EDB88320'));
    for idx = 1:numel(u8vec)
        crc = bitxor(crc, uint32(u8vec(idx)));
        for b = 1:8
            if bitand(crc, uint32(1)) ~= 0
                crc = bitxor(bitshift(crc, -1), poly);
            else
                crc = bitshift(crc, -1);
            end
        end
    end
    crc = bitxor(crc, uint32(hex2dec('FFFFFFFF')));
    hexStr = sprintf('0x%08X', crc);
end
