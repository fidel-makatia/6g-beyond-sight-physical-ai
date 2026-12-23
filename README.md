# `6g-beyond-sight-physical-ai`: Seeing Around Blind Warehouse Corners with 12.0 GHz 6G Multipath, Differentiable Ray Tracing, `rftwin6g`, and Live Zynq UltraScale+ FPGA Silicon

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
| **`[SIMULATED — ANSYS HFSS 2025 R2]`** | Full-wave `12.0 GHz` (`11.2–12.8 GHz`, 161-pt) 8-port (`2×4`) RO4350B roof-turret phased array + aluminum AGV roof & LiDAR collar scattering | **`|S22| = -7.27 dB`**, **`|S21| = -21.91 dB`**, strict multiport passivity **`sigma_max = 0.9606 < 1.0`**, committed `.s8p` + `.npz` 3D complex embedded element patterns | All 3D complex embedded element fields (`E_theta, E_phi`) and Touchstone `.s8p` archives are committed directly in `01_hfss_robot_array/export/` for 100% clean-clone reproducibility without an Ansys license. |
| **`[SIMULATED — SIONNA RT 2.2 + OPENUSD]`** | 5 Isaac-Sim-compatible OpenUSD (`.usda`) warehouse blind-corner layouts + `dr.backward()` turret optimization + **1,100 Monte-Carlo trials** (`900` oncoming + `200` empty-aisle negative trials) | Camera+LiDAR collision rate: **`50.00%`** $\rightarrow$ Impaired RF Fusion: **`20.78%` collisions / `15.00%` false brakes** $\rightarrow$ Compensated AUP-ZU3 Fusion: **`0.33%` collisions / `0.50%` false brakes** (`+0.85 s` pre-LOS lead time) | `rftwin6g`'s `MeasuredPA` nonlinearity is calibrated on `3.5 GHz` `APA_200MHz` GaN PA captures and applied here as a `200 MHz`-wideband complex baseband transmitter impairment stress model on the `12.0 GHz` ISAC waveform (never claimed as a physical `12 GHz` RF over-the-air measurement). |
| **`[MEASURED ZYNQ ULTRASCALE+ SILICON]`** | **Live Real Digital AUP-ZU3** (`xczu3eg-sfvc784-2-e`, `CSU_IDCODE = 0x14710093`), Simulink HDL Coder division-free `Q4.11` Virtual-Mirror EKF + TTC core at `150.0 MHz` (`WNS = +0.507 ns`) | **`0 / 8,192`** JTAG bit mismatches (`0xF8775474`), **`100 / 100`** DMA frames = **`3,200` silicon-verified encounters (`819,200` `int16` words)**, **`0.309 µs`** per 32-step encounter (**`3.08×`** vs. 4-track ARMv8 NEON) | Hardware compute latency (`6.7 ns`/step, `0.309 µs`/encounter) is reported strictly separately from the **`2.56 ms`** radar CPI observation window and **`50.0 ms` (`20 Hz`)** robot control loop. |

---

## 3. 1,100-Encounter Monte-Carlo Benchmark Across 5 Unseen Warehouse Layouts

![HFSS 12.0 GHz Robot Turret Array](docs/figures/fig1_hfss_12g_robot_turret_array.png)

![Sionna RT CUDA AD Virtual Mirror Optimization](docs/figures/fig2_sionna_cuda_ad_virtual_mirror.png)

![Blind-Corner Kinematics Trajectory Comparison](docs/figures/fig3_blind_corner_kinematics_3modes.png)

![1,100-Encounter Monte-Carlo Benchmark with Wilson 95% CIs](docs/figures/fig4_monte_carlo_1100_encounters_ci95.png)

Evaluated across **5 distinct OpenUSD / Sionna RT warehouse geometries** (`L_junction_concrete`, `T_junction_steel_wall`, `cross_4way_racks`, `asymmetric_loading_dock`, and `narrow_canyon_cold_storage`) over **`900` occluded oncoming-AGV encounters** and **`200` empty-corridor negative trials** (measuring false emergency stops from wall/rack clutter & nonlinear PA intermodulation spurs):

| Perception & RF Compensation Mode | Blind-Corner Collision Rate (`N = 900`, Wilson 95% CI) | Empty-Aisle False Emergency Braking Rate (`N = 200`, Wilson 95% CI) | Median / P90 NLOS Position Error (cm) | Median Pre-LOS Advance Warning Lead Time (s) |
| :--- | :---: | :---: | :---: | :---: |
| **1. RGB-D Camera Only (`86°` FOV LOS)** | `74.11%` (`[71.15%, 76.87%]`) | `0.00%` (`[0.00%, 1.88%]`) | — *(Blind pre-LOS)* | `+0.000 s` |
| **2. RGB-D Camera + `360°` 3D LiDAR (LOS)** | `50.00%` (`[46.74%, 53.26%]`) | `0.00%` (`[0.00%, 1.88%]`) | — *(Blind pre-LOS)* | `+0.000 s` |
| **3. `12.0 GHz` NLOS Radio Only (Ideal RF)** | `0.89%` (`[0.45%, 1.74%]`) | `0.50%` (`[0.09%, 2.78%]`) | `23.01 / 46.98 cm` | **`+0.850 s`** |
| **4. Camera + LiDAR + Ideal `12.0 GHz` Radio** | **`0.33%`** (`[0.11%, 0.97%]`) | `0.50%` (`[0.09%, 2.78%]`) | `23.01 / 46.98 cm` | **`+0.850 s`** |
| **5. Camera + LiDAR + Impaired RF (`rftwin6g` `88 °C` PA + I/Q + PN, No DPD)** | `20.78%` (`[18.25%, 23.55%]`) | **`15.00%`** (`[10.71%, 20.61%]`) | `132.19 / 170.94 cm` | `+0.150 s` |
| **6. Camera + LiDAR + `rftwin6g` `DVR-52` + Live AUP-ZU3 `Q4.11` FPGA Fusion** | **`0.33%`** (`[0.11%, 0.97%]`) | **`0.50%`** (`[0.09%, 2.78%]`) | **`23.37 / 47.37 cm`** | **`+0.850 s`** |

- **Why RF Hardware Impairments Matter for Physical AI:** Without `rftwin6g` `DVR-52` predistortion, `88 °C` GaN PA compression and `4.0°` modulator I/Q skew degrade ISAC transmit SDR from **`26.22 dB`** down to **`16.36 dB`** (`-9.85 dB`), raising range-Doppler intermodulation ghost spurs on static rack clutter (causing **`15.0%` false emergency stops** in empty aisles and missing weak concrete-wall NLOS echoes!).

---

## 4. Division-Free `Q4.11` Simulink HDL Coder Architecture & Live AUP-ZU3 Silicon

![Simulink NLOS EKF + TTC RTL Parity](docs/figures/fig5_simulink_nlos_ekf_ttc_rtl_parity.png)

![Live AUP-ZU3 NLOS Silicon Benchmark](docs/figures/fig6_live_aup_zu3_nlos_silicon_benchmark.png)

### 4.1 Division-Free Virtual-Mirror Unfolding & Time-to-Collision (`NLOS_EKF_TTC_DUT`)

- **Virtual-Mirror Geometric Unfolding (`3` `DSP48E2`s, `0` trigonometric LUTs):** Given east reflector wall coordinate $W_x$, measured 1-bounce bistatic range $R_{\mathrm{NLOS}}$, and unit direction cosines $(\sin\hat{\phi}, \cos\hat{\phi})$ in signed 16-bit `Q4.11` (`1.0 = 2048`):
  $$\hat{x}_{\mathrm{meas}} = 2 W_x - (R_{\mathrm{NLOS}}\sin\hat{\phi} \gg 11), \qquad \hat{y}_{\mathrm{meas}} = y_{\mathrm{ego}} + (R_{\mathrm{NLOS}}\cos\hat{\phi} \gg 11)$$
- **Shift-Add Kinematic Kalman (`alpha = 3/8`, `beta = 1/4`) & Division-Free TTC Gate (`3` `DSP48E2`s, `0` dividers):** Replaces floating-point division $d_{\mathrm{tgt}} / \hat{v}_x \le T_{\mathrm{warn}}$ with exact fixed-point multiplication $d_{\mathrm{tgt}} \le (\hat{v}_x \cdot T_{\mathrm{warn,Q11}}) \gg 11$, using only **`5 / 360` `DSP48E2` slices (`1.39%`)** and **`6,055` CLB LUTs (`8.58%`)**—leaving `>96%` of the AUP-ZU3 DSP fabric free to co-host the `rftwin6g` `DVR-52` DPD or neural receiver!

### 4.2 Separated Timing Audit & Fair Cached ARMv8 NEON Benchmark (`CSU_IDCODE = 0x14710093`)

| System / Silicon Timing Component | Measured Duration | Physical Domain & Configuration |
| :--- | :---: | :--- |
| **1. Robot Kinematics & Braking Control Period (`20 Hz`)** | `50.00 ms` (`50,000 µs`) | Physical AGV actuator loop period (not claimed as FPGA latency). |
| **2. `12.0 GHz` ISAC Radar Coherent Processing Interval (CPI)** | `2.56 ms` (`2,560 µs`) | Physical RF Doppler observation window required to resolve AGV radial velocity. |
| **3. Live AUP-ZU3 Single-Step `II = 1` Pipeline Step** | **`6.74 ns`** | 1 clock per step at `150.0 MHz` (`WNS = +0.507 ns`, `Fmax_est = 162.3 MHz`). |
| **4. Live AUP-ZU3 End-to-End `AXI-DMA` per 32-Step Encounter** | **`0.3086 µs`** | `9.876 µs` for a 32-encounter (`1,024`-beat) DMA frame. |
| **5. Fair Baseline A — 4-Track Vectorized ARMv8 NEON SIMD (`L1/L2$ -O3`)** | `30.404 µs` *(32 encounters)* | 4 parallel tracks in `128-bit` `int32x4_t` NEON registers, EL3 MMU + D-Cache ON (**`3.08×` slower** than FPGA DMA, `0 / 8,192` errors). |
| **6. Fair Baseline B — Cached ARMv8 `float32` FPU (`L1/L2$ -O3`)** | `51.623 µs` *(32 encounters)* | Hardware FPU with L1/L2 D-Cache ON (`5.23×` slower than FPGA DMA). |
| **7. Fair Baseline C — Cached ARMv8 Scalar `Q4.11` (`L1/L2$ -O3`)** | `70.018 µs` *(32 encounters)* | Scalar C `-O3` with L1/L2 D-Cache ON (`7.09×` slower than FPGA DMA). |
| **8. Diagnostic Baseline D — Uncached ARMv8 Scalar** | `892.09 µs` *(32 encounters)* | D-Cache disabled diagnostic reference (`90.33×` slower than FPGA DMA). |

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

---

<!-- NVIDIA_AERIAL_VALIDATION_START -->
## Official NVIDIA Aerial Ecosystem Validation (`gpu3gppchan` · `aerial-lls` · `aerial-sls`)

In addition to site-specific **NVIDIA Sionna RT** ray tracing and live **Real Digital `AUP-ZU3` (`XCZU3EG`)** FPGA silicon verification, this repository is validated end-to-end against NVIDIA's official **Aerial CUDA-Accelerated RAN** Python simulation suite on **`NVIDIA GeForce RTX 4070 Laptop GPU` (`PyTorch 2.16.0+cu135`)**:

![Official NVIDIA Aerial Ecosystem Validation](docs/figures/nvidia_aerial_ecosystem_validation.png)

| NVIDIA Aerial Library | Validation Scope (`12.00 GHz`, `22 km/h`) | Baseline Result | Proposed Hardware-Aware Result | Verified Status |
| :--- | :--- | :--- | :--- | :--- |
| **[`gpu3gppchan` (`v0.1.7`)](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)** | Standardized 3GPP TR 38.901 `CDL-C` (`100 ns`, $f_d = 244.6\text{ Hz}$, $\mu = 3$) @ `22 dB` SNR | `-1.7519` (`Impaired PA Without DPD / Raw ToA`) | **`22.8699`** (`rftwin6g DPD + FPGA NLOS Multipath EKF`) | `NLOS Echo / UL SINR_dB Under +34dB SI (higher better)` |
| **[`aerial-lls` (`v0.1.0`)](https://docs.nvidia.com/aerial/lls/overview)** | Official `cuPHY` Link-Level `PUSCH` (`7018`) & `PDSCH` (`3001`) + `Q2.13` Fixed-Point Grid Audit on `cuda:0` | `PUSCH` `0 / 32` bit err | **`PDSCH` `0` detect err · `Q2.13` EVM = `0.0027%`** | `100% cuPHY Pass` |
| **[`aerial-sls` (`v0.1.0`)](https://docs.nvidia.com/aerial/sls/index)** | Multi-Cell (`3` Cells, `24` UEs, `2×4` UPA) Scheduling + `dump_lls()` Bridge | `0.224 Gbps/cell` (`14.3 Mbps` med UE) | **`0.652 Gbps/cell` (`+191.2%`, `56.1 Mbps` med UE)** | `SLS→LLS Bridge (37 allocs)` |

```powershell
pip install aerial-lls aerial-sls gpu3gppchan --extra-index-url https://download.pytorch.org/whl/cu135
python aerial_validation/run_nvidia_aerial_benchmark.py
python tests/test_nvidia_aerial_validation.py
```
<!-- NVIDIA_AERIAL_VALIDATION_END -->
