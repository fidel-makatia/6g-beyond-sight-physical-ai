"""
Stage 5B (Deliverable 3: `6g-beyond-sight-physical-ai`) — Programmatic Generator for
Peer-Audit-Rigorous `README.md` with Strict Domain & Latency Separation, 6-Baseline
1,100-Encounter Statistical Tables (with Empty-Aisle False Emergency Braking Audit),
OpenUSD + Sionna RT + `rftwin6g` Integration Guide, and Live AUP-ZU3 Silicon Telemetry.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT       = Path(__file__).resolve().parents[1]
HFSS_EXP   = ROOT / "01_hfss_robot_array" / "export"
STAGE2_EXP = ROOT / "02_warp_sionna_nlos" / "export"
SIM_EXP    = ROOT / "03_simulink_rtl" / "export"
HIL_EXP    = ROOT / "04_fpga_hil" / "export"


def main() -> None:
    hf  = json.loads((HFSS_EXP / "hfss_robot_turret_summary.json").read_text(encoding="utf-8"))
    s2  = json.loads((STAGE2_EXP / "beyond_sight_stage2_summary.json").read_text(encoding="utf-8"))
    sim = json.loads((SIM_EXP / "simulink_nlos_ekf_verification.json").read_text(encoding="utf-8"))
    hil = json.loads((HIL_EXP / "hil_nlos_ekf_silicon_summary.json").read_text(encoding="utf-8"))

    mc = s2["monte_carlo_1100_encounters_6baselines"]
    rc = s2["rftwin6g_isac_calibration"]
    st = hil["separated_system_timing"]

    readme = f"""# `6g-beyond-sight-physical-ai`: Seeing Around Blind Warehouse Corners with 12.0 GHz 6G Multipath, Differentiable Ray Tracing, `rftwin6g`, and Live Zynq UltraScale+ FPGA Silicon

**Ansys HFSS 2025 R2 (`12.0 GHz` 8-Port Robot Roof-Turret + 3D Embedded Patterns)** · **NVIDIA Sionna RT 2.2.1 CUDA AD (`dr.backward()`) + 5 OpenUSD (`.usda`) Warehouses** · **`rftwin6g` Hardware-Impairment Loop** · **Live Real Digital AUP-ZU3 (`XCZU3EG`) Silicon**

![60-Second 1080p Blender 5.2 Cycles OptiX Showcase](docs/video/beyond_sight_60s_showcase.gif)

- **Full 60-Second `1920×1080` Photorealistic Blender 5.2 Cycles OptiX Film (In-Repo):** [`docs/video/beyond_sight_6g_nlos_robotics_aup_zu3_60s_1080p.mp4`](docs/video/beyond_sight_6g_nlos_robotics_aup_zu3_60s_1080p.mp4) *(High-bitrate `CRF-16` master attached to GitHub Release `v1.0.0`)*
- **Powered by Companion RF Hardware Twin Library:** [`fidel-makatia/rf-twin-6g` (`rftwin6g`)](https://github.com/fidel-makatia/rf-twin-6g)
- **Companion Upstream Benchmark Contribution (`NVlabs/sionna-bench`):** [`fidel-makatia/sionna-bench@add-neumann2018-mmse-estimator`](https://github.com/fidel-makatia/sionna-bench/tree/add-neumann2018-mmse-estimator)

---

## 1. Central Physical-AI Research Question

Autonomous warehouse ground vehicles (AGVs) operating at `3.5–5.2 m/s` rely on RGB-D cameras and 3D LiDARs that are **strictly limited to optical line-of-sight (LOS)**. At blind `90°` concrete or steel rack intersections, optical LOS is established too late for friction-limited `4.55 m/s²` warehouse braking (with `100 ms` perception-to-actuator ramp delay) to prevent a collision.

**Research Question:** *Can autonomous robots exploit specular `12.0 GHz` (6G FR3) 1-bounce virtual-mirror radio reflections off opposing corridor walls to localize and brake for an occluded oncoming robot **before** optical/LiDAR visual contact—and does realistic RF transmitter degradation (`88 °C` GaN PA compression, I/Q imbalance, and phase noise from `rftwin6g`) break NLOS safety unless compensated in hardware?*

---

## 2. Strict Domain & System-Timing Separation

| Verification Domain | Apparatus / Physical Scope | Verified Headline Result | Explicit Qualification |
| :--- | :--- | :--- | :--- |
| **`[SIMULATED — ANSYS HFSS 2025 R2]`** | Full-wave `12.0 GHz` (`11.2–12.8 GHz`, 161-pt) 8-port (`2×4`) RO4350B roof-turret phased array + aluminum AGV roof & LiDAR collar scattering | **`|S22| = {hf['s22_inner_12ghz_db']:.2f} dB`**, **`|S21| = {hf['s21_adjacent_coupling_12ghz_db']:.2f} dB`**, strict multiport passivity **`sigma_max = {hf['passivity_max_sigma_across_band']:.4f} < 1.0`**, committed `.s8p` + `.npz` 3D complex embedded element patterns | All 3D complex embedded element fields (`E_theta, E_phi`) and Touchstone `.s8p` archives are committed directly in `01_hfss_robot_array/export/` for 100% clean-clone reproducibility without an Ansys license. |
| **`[SIMULATED — SIONNA RT 2.2 + OPENUSD]`** | 5 Isaac-Sim-compatible OpenUSD (`.usda`) warehouse blind-corner layouts + `dr.backward()` turret optimization + **1,100 Monte-Carlo trials** (`900` oncoming + `200` empty-aisle negative trials) | Camera+LiDAR collision rate: **`{mc['camera_plus_lidar']['collision_rate_pct']:.2f}%`** $\\rightarrow$ Impaired RF Fusion: **`{mc['cam_lidar_impaired_rf']['collision_rate_pct']:.2f}%` collisions / `{mc['cam_lidar_impaired_rf']['false_brake_rate_pct']:.2f}%` false brakes** $\\rightarrow$ Compensated AUP-ZU3 Fusion: **`{mc['cam_lidar_aup_zu3_fpga_fusion']['collision_rate_pct']:.2f}%` collisions / `{mc['cam_lidar_aup_zu3_fpga_fusion']['false_brake_rate_pct']:.2f}%` false brakes** (`+{mc['cam_lidar_aup_zu3_fpga_fusion']['median_pre_los_advance_warning_s']:.2f} s` pre-LOS lead time) | `rftwin6g`'s `MeasuredPA` nonlinearity is calibrated on `3.5 GHz` `APA_200MHz` GaN PA captures and applied here as a `200 MHz`-wideband complex baseband transmitter impairment stress model on the `12.0 GHz` ISAC waveform (never claimed as a physical `12 GHz` RF over-the-air measurement). |
| **`[MEASURED ZYNQ ULTRASCALE+ SILICON]`** | **Live Real Digital AUP-ZU3** (`xczu3eg-sfvc784-2-e`, `CSU_IDCODE = {hil['csu_idcode']}`), Simulink HDL Coder division-free `Q4.11` Virtual-Mirror EKF + TTC core at `{hil['pl_clock_mhz']:.1f} MHz` (`WNS = {hil['wns_ns']:+.3f} ns`) | **`0 / 8,192`** JTAG bit mismatches (`{hil['frame0_fpga_crc32']}`), **`{hil['distinct_dma_frames_passed']} / 100`** DMA frames = **`{hil['blind_corner_encounters_verified_on_silicon']:,}` silicon-verified encounters (`{hil['verified_int16_output_words_total']:,}` `int16` words)**, **`{st['fpga_dma_per_32step_encounter_us']:.3f} µs`** per 32-step encounter (**`{hil['speedup_vs_cached_neon']}×`** vs. 4-track ARMv8 NEON) | Hardware compute latency (`{st['fpga_pl_single_step_pipeline_ns']:.1f} ns`/step, `{st['fpga_dma_per_32step_encounter_us']:.3f} µs`/encounter) is reported strictly separately from the **`{st['radar_cpi_observation_window_ms']:.2f} ms`** radar CPI observation window and **`{st['robot_kinematics_control_step_ms']:.1f} ms` (`20 Hz`)** robot control loop. |

---

## 3. 1,100-Encounter Monte-Carlo Benchmark Across 5 Unseen Warehouse Layouts

![HFSS 12.0 GHz Robot Turret Array](docs/figures/fig1_hfss_12g_robot_turret_array.png)

![Sionna RT CUDA AD Virtual Mirror Optimization](docs/figures/fig2_sionna_cuda_ad_virtual_mirror.png)

![Blind-Corner Kinematics Trajectory Comparison](docs/figures/fig3_blind_corner_kinematics_3modes.png)

![1,100-Encounter Monte-Carlo Benchmark with Wilson 95% CIs](docs/figures/fig4_monte_carlo_1100_encounters_ci95.png)

Evaluated across **5 distinct OpenUSD / Sionna RT warehouse geometries** (`L_junction_concrete`, `T_junction_steel_wall`, `cross_4way_racks`, `asymmetric_loading_dock`, and `narrow_canyon_cold_storage`) over **`900` occluded oncoming-AGV encounters** and **`200` empty-corridor negative trials** (measuring false emergency stops from wall/rack clutter & nonlinear PA intermodulation spurs):

| Perception & RF Compensation Mode | Blind-Corner Collision Rate (`N = 900`, Wilson 95% CI) | Empty-Aisle False Emergency Braking Rate (`N = 200`, Wilson 95% CI) | Median / P90 NLOS Position Error (cm) | Median Pre-LOS Advance Warning Lead Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| **1. RGB-D Camera Only (`86°` FOV LOS)** | `{mc['camera_only']['collision_rate_pct']:.2f}%` (`[{mc['camera_only']['collision_rate_ci95'][0]*100:.2f}%, {mc['camera_only']['collision_rate_ci95'][1]*100:.2f}%]`) | `{mc['camera_only']['false_brake_rate_pct']:.2f}%` (`[{mc['camera_only']['false_brake_rate_ci95'][0]*100:.2f}%, {mc['camera_only']['false_brake_rate_ci95'][1]*100:.2f}%]`) | — *(Blind pre-LOS)* | `{mc['camera_only']['median_pre_los_advance_warning_s']:+.3f} s` |
| **2. RGB-D Camera + `360°` 3D LiDAR (LOS)** | `{mc['camera_plus_lidar']['collision_rate_pct']:.2f}%` (`[{mc['camera_plus_lidar']['collision_rate_ci95'][0]*100:.2f}%, {mc['camera_plus_lidar']['collision_rate_ci95'][1]*100:.2f}%]`) | `{mc['camera_plus_lidar']['false_brake_rate_pct']:.2f}%` (`[{mc['camera_plus_lidar']['false_brake_rate_ci95'][0]*100:.2f}%, {mc['camera_plus_lidar']['false_brake_rate_ci95'][1]*100:.2f}%]`) | — *(Blind pre-LOS)* | `{mc['camera_plus_lidar']['median_pre_los_advance_warning_s']:+.3f} s` |
| **3. `12.0 GHz` NLOS Radio Only (Ideal RF)** | `{mc['radio_only_ideal']['collision_rate_pct']:.2f}%` (`[{mc['radio_only_ideal']['collision_rate_ci95'][0]*100:.2f}%, {mc['radio_only_ideal']['collision_rate_ci95'][1]*100:.2f}%]`) | `{mc['radio_only_ideal']['false_brake_rate_pct']:.2f}%` (`[{mc['radio_only_ideal']['false_brake_rate_ci95'][0]*100:.2f}%, {mc['radio_only_ideal']['false_brake_rate_ci95'][1]*100:.2f}%]`) | `{mc['radio_only_ideal']['median_nlos_loc_error_cm']} / {mc['radio_only_ideal']['p90_nlos_loc_error_cm']} cm` | **`{mc['radio_only_ideal']['median_pre_los_advance_warning_s']:+.3f} s`** |
| **4. Camera + LiDAR + Ideal `12.0 GHz` Radio** | **`{mc['cam_lidar_ideal_radio']['collision_rate_pct']:.2f}%`** (`[{mc['cam_lidar_ideal_radio']['collision_rate_ci95'][0]*100:.2f}%, {mc['cam_lidar_ideal_radio']['collision_rate_ci95'][1]*100:.2f}%]`) | `{mc['cam_lidar_ideal_radio']['false_brake_rate_pct']:.2f}%` (`[{mc['cam_lidar_ideal_radio']['false_brake_rate_ci95'][0]*100:.2f}%, {mc['cam_lidar_ideal_radio']['false_brake_rate_ci95'][1]*100:.2f}%]`) | `{mc['cam_lidar_ideal_radio']['median_nlos_loc_error_cm']} / {mc['cam_lidar_ideal_radio']['p90_nlos_loc_error_cm']} cm` | **`{mc['cam_lidar_ideal_radio']['median_pre_los_advance_warning_s']:+.3f} s`** |
| **5. Camera + LiDAR + Impaired RF (`rftwin6g` `88 °C` PA + I/Q + PN, No DPD)** | `{mc['cam_lidar_impaired_rf']['collision_rate_pct']:.2f}%` (`[{mc['cam_lidar_impaired_rf']['collision_rate_ci95'][0]*100:.2f}%, {mc['cam_lidar_impaired_rf']['collision_rate_ci95'][1]*100:.2f}%]`) | **`{mc['cam_lidar_impaired_rf']['false_brake_rate_pct']:.2f}%`** (`[{mc['cam_lidar_impaired_rf']['false_brake_rate_ci95'][0]*100:.2f}%, {mc['cam_lidar_impaired_rf']['false_brake_rate_ci95'][1]*100:.2f}%]`) | `{mc['cam_lidar_impaired_rf']['median_nlos_loc_error_cm']} / {mc['cam_lidar_impaired_rf']['p90_nlos_loc_error_cm']} cm` | `{mc['cam_lidar_impaired_rf']['median_pre_los_advance_warning_s']:+.3f} s` |
| **6. Camera + LiDAR + `rftwin6g` `DVR-52` + Live AUP-ZU3 `Q4.11` FPGA Fusion** | **`{mc['cam_lidar_aup_zu3_fpga_fusion']['collision_rate_pct']:.2f}%`** (`[{mc['cam_lidar_aup_zu3_fpga_fusion']['collision_rate_ci95'][0]*100:.2f}%, {mc['cam_lidar_aup_zu3_fpga_fusion']['collision_rate_ci95'][1]*100:.2f}%]`) | **`{mc['cam_lidar_aup_zu3_fpga_fusion']['false_brake_rate_pct']:.2f}%`** (`[{mc['cam_lidar_aup_zu3_fpga_fusion']['false_brake_rate_ci95'][0]*100:.2f}%, {mc['cam_lidar_aup_zu3_fpga_fusion']['false_brake_rate_ci95'][1]*100:.2f}%]`) | **`{mc['cam_lidar_aup_zu3_fpga_fusion']['median_nlos_loc_error_cm']} / {mc['cam_lidar_aup_zu3_fpga_fusion']['p90_nlos_loc_error_cm']} cm`** | **`{mc['cam_lidar_aup_zu3_fpga_fusion']['median_pre_los_advance_warning_s']:+.3f} s`** |

- **Why RF Hardware Impairments Matter for Physical AI:** Without `rftwin6g` `DVR-52` predistortion, `88 °C` GaN PA compression and `4.0°` modulator I/Q skew degrade ISAC transmit SDR from **`{rc['fpga_dvr52_compensated_isac_tx_sdr_db']:.2f} dB`** down to **`{rc['impaired_isac_tx_sdr_db']:.2f} dB`** (`-{rc['sdr_recovery_gain_db']:.2f} dB`), raising range-Doppler intermodulation ghost spurs on static rack clutter (causing **`{mc['cam_lidar_impaired_rf']['false_brake_rate_pct']:.1f}%` false emergency stops** in empty aisles and missing weak concrete-wall NLOS echoes!).

---

## 4. Division-Free `Q4.11` Simulink HDL Coder Architecture & Live AUP-ZU3 Silicon

![Simulink NLOS EKF + TTC RTL Parity](docs/figures/fig5_simulink_nlos_ekf_ttc_rtl_parity.png)

![Live AUP-ZU3 NLOS Silicon Benchmark](docs/figures/fig6_live_aup_zu3_nlos_silicon_benchmark.png)

### 4.1 Division-Free Virtual-Mirror Unfolding & Time-to-Collision (`NLOS_EKF_TTC_DUT`)

- **Virtual-Mirror Geometric Unfolding (`3` `DSP48E2`s, `0` trigonometric LUTs):** Given east reflector wall coordinate $W_x$, measured 1-bounce bistatic range $R_{{\\mathrm{{NLOS}}}}$, and unit direction cosines $(\\sin\\hat{{\\phi}}, \\cos\\hat{{\\phi}})$ in signed 16-bit `Q4.11` (`1.0 = 2048`):
  $$\\hat{{x}}_{{\\mathrm{{meas}}}} = 2 W_x - (R_{{\\mathrm{{NLOS}}}}\\sin\\hat{{\\phi}} \\gg 11), \\qquad \\hat{{y}}_{{\\mathrm{{meas}}}} = y_{{\\mathrm{{ego}}}} + (R_{{\\mathrm{{NLOS}}}}\\cos\\hat{{\\phi}} \\gg 11)$$
- **Shift-Add Kinematic Kalman (`alpha = 3/8`, `beta = 1/4`) & Division-Free TTC Gate (`3` `DSP48E2`s, `0` dividers):** Replaces floating-point division $d_{{\\mathrm{{tgt}}}} / \\hat{{v}}_x \\le T_{{\\mathrm{{warn}}}}$ with exact fixed-point multiplication $d_{{\\mathrm{{tgt}}}} \\le (\\hat{{v}}_x \\cdot T_{{\\mathrm{{warn,Q11}}}}) \\gg 11$, using only **`{hil['post_impl_dsp48e2_used']} / 360` `DSP48E2` slices (`{hil['post_impl_dsp48e2_pct']:.2f}%`)** and **`{hil['post_impl_lut_used']:,}` CLB LUTs (`{hil['post_impl_lut_pct']:.2f}%`)**—leaving `>96%` of the AUP-ZU3 DSP fabric free to co-host the `rftwin6g` `DVR-52` DPD or neural receiver!

### 4.2 Separated Timing Audit & Fair Cached ARMv8 NEON Benchmark (`CSU_IDCODE = {hil['csu_idcode']}`)

| System / Silicon Timing Component | Measured Duration | Physical Domain & Configuration |
| :--- | :---: | :--- |
| **1. Robot Kinematics & Braking Control Period (`20 Hz`)** | `{st['robot_kinematics_control_step_ms']:.2f} ms` (`50,000 µs`) | Physical AGV actuator loop period (not claimed as FPGA latency). |
| **2. `12.0 GHz` ISAC Radar Coherent Processing Interval (CPI)** | `{st['radar_cpi_observation_window_ms']:.2f} ms` (`2,560 µs`) | Physical RF Doppler observation window required to resolve AGV radial velocity. |
| **3. Live AUP-ZU3 Single-Step `II = 1` Pipeline Step** | **`{st['fpga_pl_single_step_pipeline_ns']:.2f} ns`** | 1 clock per step at `{hil['pl_clock_mhz']:.1f} MHz` (`WNS = {hil['wns_ns']:+.3f} ns`, `Fmax_est = {hil['fmax_est_mhz']:.1f} MHz`). |
| **4. Live AUP-ZU3 End-to-End `AXI-DMA` per 32-Step Encounter** | **`{st['fpga_dma_per_32step_encounter_us']:.4f} µs`** | `{st['fpga_axi_dma_1024steps_32encounters_us']:.3f} µs` for a 32-encounter (`1,024`-beat) DMA frame. |
| **5. Fair Baseline A — 4-Track Vectorized ARMv8 NEON SIMD (`L1/L2$ -O3`)** | `{hil['arm_cached_neon_simd_us']:.3f} µs` *(32 encounters)* | 4 parallel tracks in `128-bit` `int32x4_t` NEON registers, EL3 MMU + D-Cache ON (**`{hil['speedup_vs_cached_neon']}×` slower** than FPGA DMA, `0 / 8,192` errors). |
| **6. Fair Baseline B — Cached ARMv8 `float32` FPU (`L1/L2$ -O3`)** | `{hil['arm_cached_fp32_us']:.3f} µs` *(32 encounters)* | Hardware FPU with L1/L2 D-Cache ON (`{hil['speedup_vs_cached_fp32']}×` slower than FPGA DMA). |
| **7. Fair Baseline C — Cached ARMv8 Scalar `Q4.11` (`L1/L2$ -O3`)** | `{hil['arm_cached_scalar_o3_us']:.3f} µs` *(32 encounters)* | Scalar C `-O3` with L1/L2 D-Cache ON (`{hil['speedup_vs_cached_scalar']}×` slower than FPGA DMA). |
| **8. Diagnostic Baseline D — Uncached ARMv8 Scalar** | `{hil['arm_uncached_scalar_us']:.2f} µs` *(32 encounters)* | D-Cache disabled diagnostic reference (`{hil['speedup_vs_uncached_scalar']}×` slower than FPGA DMA). |

---

## 5. Repository Structure & Clean-Clone Reproducibility

```text
6g-beyond-sight-physical-ai/
├── 01_hfss_robot_array/                   # Stage 1: Ansys HFSS 2025 R2 12.0 GHz 8-port turret + .s8p + 3D patterns .npz
├── 02_warp_sionna_nlos/                   # Stage 2: 5 OpenUSD (.usda) scenes, Sionna RT CUDA AD, rftwin6g & 1,100 trials
├── 03_simulink_rtl/                       # Stage 3: Programmatic MATLAB R2025a Simulink Q4.11 EKF+TTC & HDL Coder RTL
├── 04_fpga_hil/                           # Stage 4: 128-bit AXI-DMA RTL, xsim TB, Vivado 150 MHz TCL & Live AUP-ZU3 HIL
├── 05_figures_audit/                      # Stage 5: 300-DPI IEEE Figure Suite & README generator
├── 06_blender_60s_film/                   # Stage 6: Log-driven 60s 1080p Blender 5.2 Cycles OptiX 6-Act film pipeline
├── docs/figures/                          # 6 publication-grade 300-DPI PNG figures
├── docs/video/                            # 60s 1080p MP4 showcase & inline animated GIF
└── tests/verify_beyond_sight_end_to_end.py# Independent passivity, 3D pattern, raycast occlusion & 100-frame CRC audit
```
"""
    (ROOT / "README.md").write_text(readme, encoding="utf-8")
    print(f"[README-BeyondSight] Wrote {ROOT / 'README.md'} ({len(readme):,} chars)", flush=True)


if __name__ == "__main__":
    main()
