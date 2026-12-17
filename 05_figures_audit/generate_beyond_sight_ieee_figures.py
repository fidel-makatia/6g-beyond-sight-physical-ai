"""
Stage 5A (Deliverable 3: `6g-beyond-sight-physical-ai`) — Publication-Grade 300-DPI
IEEE Figure Suite (`docs/figures/`):
  1. `fig1_hfss_12g_robot_turret_array.png` — Ansys HFSS 2025 R2 12.0 GHz 8-Port Robot
     Roof-Turret S-Parameters, Multiport Passivity (`sigma_max < 1`), & Embedded Azimuth Patterns
  2. `fig2_sionna_cuda_ad_virtual_mirror.png` — 24-Step NVIDIA Sionna RT 2.2.1 CUDA AD
     (`dr.backward()`) Blind-Corner Virtual-Mirror Optimization & 5-Layout Path-Gain Profile
  3. `fig3_blind_corner_kinematics_3modes.png` — Hero Blind-Corner Encounter Trajectories:
     Camera+LiDAR Collision vs. RF-Impaired Fusion vs. Compensated AUP-ZU3 FPGA NLOS Braking
  4. `fig4_monte_carlo_1100_encounters_ci95.png` — 1,100-Encounter Statistical Benchmark
     (Collision Rate, False Emergency Braking Rate, Pre-LOS Warning Time, & NLOS Error with 95% CIs)
  5. `fig5_simulink_nlos_ekf_ttc_rtl_parity.png` — Programmatic Simulink Division-Free Q4.11
     Virtual-Mirror EKF + TTC Pipeline & `0 / 8,192` Silicon Bit-Exact Parity
  6. `fig6_live_aup_zu3_nlos_silicon_benchmark.png` — Live Real Digital AUP-ZU3 (`XCZU3EG`)
     150 MHz Resource Utilization, Fair NEON Benchmark, & Separated Radar-CPI / Control / PL Timing
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE       = Path(__file__).resolve().parent
ROOT       = HERE.parent
FIG_DIR    = ROOT / "docs" / "figures"
HFSS_EXP   = ROOT / "01_hfss_robot_array" / "export"
STAGE2_EXP = ROOT / "02_warp_sionna_nlos" / "export"
SIM_EXP    = ROOT / "03_simulink_rtl" / "export"
HIL_EXP    = ROOT / "04_fpga_hil" / "export"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
})


def load_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fp:
        return list(csv.DictReader(fp))


def make_fig1_hfss() -> None:
    sp   = load_csv_rows(HFSS_EXP / "hfss_robot_turret_sparameters.csv")
    cuts = load_csv_rows(HFSS_EXP / "hfss_azimuth_embedded_cuts_12p0GHz.csv")
    hsum = json.loads((HFSS_EXP / "hfss_robot_turret_summary.json").read_text(encoding="utf-8"))

    f_ghz = np.array([float(r["freq_ghz"]) for r in sp])
    s11   = np.array([float(r["s11_edge_db"]) for r in sp])
    s22   = np.array([float(r["s22_inner_db"]) for r in sp])
    s21   = np.array([float(r["s21_adj_db"]) for r in sp])
    s62   = np.array([float(r["s62_interrow_db"]) for r in sp])
    sig   = np.array([float(r["sigma_max_passivity"]) for r in sp])

    phi   = np.array([float(r["phi_deg"]) for r in cuts])
    # Wrap 0..355 to -180..+175 sorted for clean azimuth plot
    phi_w = ((phi + 180.0) % 360.0) - 180.0
    order = np.argsort(phi_w)
    phi_s = phi_w[order]
    p1_g  = np.array([float(r["port1_gain_db"]) for r in cuts])[order]
    p2_g  = np.array([float(r["port2_gain_db"]) for r in cuts])[order]
    st_p  = np.array([float(r["steered_p35deg_array_db"]) for r in cuts])[order]
    st_m  = np.array([float(r["steered_m35deg_array_db"]) for r in cuts])[order]

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6))

    ax = axes[0]
    ax.axvspan(11.90, 12.10, color="#0072B2", alpha=0.10, label="200 MHz FR3 ISAC Band (12.0 GHz)")
    ax.plot(f_ghz, s22, lw=2.2, color="#0072B2", label=r"Inner Element $|S_{22}|$")
    ax.plot(f_ghz, s11, lw=1.9, ls="--", color="#009E73", label=r"Edge Element $|S_{11}|$")
    ax.plot(f_ghz, s21, lw=2.0, color="#D55E00", label=r"Adjacent Coupling $|S_{21}|$")
    ax.plot(f_ghz, s62, lw=1.8, ls="-.", color="#CC79A7", label=r"Inter-Row Coupling $|S_{62}|$")
    ax.axhline(-10.0, color="#333333", lw=1.0, ls=":")
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_ylim(-48, 3)
    ax.set_title("(a) 8-Port (2x4) Roof-Turret S-Parameters")
    ax.legend(loc="lower right", framealpha=0.93, fontsize=7.8)

    ax = axes[1]
    ax.plot(f_ghz, sig, lw=2.3, color="#009E73", label=r"$\sigma_{\max}(\mathbf{S}(f))$")
    ax.axhline(1.0, color="#D55E00", lw=1.5, ls="--", label="Passivity Upper Bound (1.0)")
    ax.fill_between(f_ghz, 0.0, sig, color="#009E73", alpha=0.10)
    ax.set_xlabel("Frequency (GHz)")
    ax.set_ylabel(r"Maximum Singular Value $\sigma_{\max}(\mathbf{S})$")
    ax.set_ylim(0.45, 1.09)
    ax.set_title(f"(b) Multiport Passivity (max = {hsum['passivity_max_sigma_across_band']:.4f} < 1)")
    ax.legend(loc="lower right", framealpha=0.93)

    ax = axes[2]
    ax.plot(phi_s, st_p, lw=2.3, color="#009E73", label="8-Port Beam -> +35° East Mirror")
    ax.plot(phi_s, st_m, lw=2.0, ls="--", color="#0072B2", label="8-Port Beam -> -35° West Mirror")
    ax.plot(phi_s, p2_g, lw=1.5, ls="-.", color="#D55E00", label="Embedded Element P2 (θ=75°)")
    ax.plot(phi_s, p1_g, lw=1.3, ls=":", color="#CC79A7", label="Embedded Element P1 (Chassis Edge)")
    ax.set_xlabel("Azimuth Angle φ at Elevation θ = 75° (deg)")
    ax.set_ylabel("Embedded / Array Gain (dBi, Normalized)")
    ax.set_xlim(-180, 175)
    ax.set_ylim(max(float(np.min(p1_g)) - 4.0, -32.0), float(np.max(st_p)) + 5.5)
    ax.set_title("(c) 3D Embedded Element & Virtual-Mirror Beams")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=7.5)

    fig.suptitle("[SIMULATED — FULL-WAVE ANSYS HFSS 2025 R2] 12.0 GHz 8-Port Robot Roof-Turret Phased Array + Aluminum AGV Chassis Scattering", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_hfss_12g_robot_turret_array.png", bbox_inches="tight")
    plt.close(fig)


def make_fig2_sionna_ad(s2: dict) -> None:
    tr = load_csv_rows(STAGE2_EXP / "differentiable_turret_nlos_trajectory.csv")
    step = np.array([int(r["step"]) for r in tr])
    nlos = np.array([float(r["nlos_virtual_mirror_gain_db"]) for r in tr])
    clut = np.array([float(r["clutter_bounce_db"]) for r in tr])
    obj  = np.array([float(r["nlos_objective_db"]) for r in tr])

    lstats = s2["layout_sionna_rt_nlos_stats"]
    lnames = list(lstats.keys())
    lgains = [float(lstats[k]["nlos_corner_5p2m_gain_db"]) for k in lnames]
    short_lbls = ["L-Junc\nConcrete", "T-Junc\nSteel", "4-Way\nRacks", "Asym\nDock", "Cold\nCanyon"]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.6))

    ax = axes[0]
    ax.plot(step, obj - obj[0],   lw=2.4, marker="o", ms=3.8, color="#009E73", label="Net NLOS Virtual-Mirror Objective Δ (dB)")
    ax.plot(step, nlos - nlos[0], lw=2.0, ls="--", color="#0072B2", label="1/2-Bounce Hidden-AGV Echo Δ (dB)")
    ax.plot(step, clut - clut[0], lw=1.8, ls="-.", color="#D55E00", label="Static Aisle Clutter Bounce Δ (dB)")
    ax.set_xlabel("CUDA Reverse-Mode AD Step (dr.backward)")
    ax.set_ylabel("Relative Gain Change (dB)")
    ymin = float(min(np.min(obj - obj[0]), np.min(nlos - nlos[0]), np.min(clut - clut[0]))) - 1.5
    ymax = float(max(np.max(obj - obj[0]), np.max(nlos - nlos[0]), np.max(clut - clut[0]))) + 3.5
    ax.set_ylim(ymin, ymax)
    ax.set_title(f"(a) Differentiable Turret Pose Optimization (+{s2['sionna_cuda_ad_turret_gain_db']:.2f} dB)")
    ax.legend(loc="center right", framealpha=0.93)

    ax = axes[1]
    cols = ["#0072B2", "#009E73", "#56B4E9", "#E69F00", "#CC79A7"]
    bars = ax.bar(np.arange(len(lnames)), lgains, color=cols, width=0.56)
    for b, g in zip(bars, lgains):
        ax.text(b.get_x() + b.get_width() / 2, g - 1.4, f"{g:.1f} dB", ha="center", va="top", color="#111111", fontweight="bold", fontsize=8.3)
    ax.set_xticks(np.arange(len(lnames)))
    ax.set_xticklabels(short_lbls)
    ax.set_ylim(min(lgains) - 8.5, 0.0)
    ax.set_ylabel("12.0 GHz 1/2-Bounce NLOS Path Gain at 5.2 m (dB)")
    ax.set_title("(b) Multi-Layout OpenUSD / Sionna RT Blind-Corner Gain")

    fig.suptitle("[SIMULATED — 12.0 GHz NVIDIA SIONNA RT 2.2.1 CUDA AD] Virtual-Mirror Multipath Optimization Across 5 OpenUSD Warehouses", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_sionna_cuda_ad_virtual_mirror.png", bbox_inches="tight")
    plt.close(fig)


def make_fig3_hero_kinematics() -> None:
    heros = json.loads((STAGE2_EXP / "hero_blind_corner_trajectories.json").read_text(encoding="utf-8"))
    by_mode = {h["mode"]: h for h in heros}

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.8))

    ax = axes[0]
    # Shade blind inner corner [-8.5, -2.0] x [-8.5, -2.0] and east mirror wall x >= 2.0
    ax.fill([-8.8, -2.0, -2.0, -8.8], [-8.8, -8.8, -2.0, -2.0], color="#444444", alpha=0.25, label="Concrete Blind Corner Wall")
    ax.axvline(2.0, color="#0072B2", lw=2.2, ls="--", label="East Virtual-Mirror Wall (x = +2.0 m)")

    h_fpga = by_mode["cam_lidar_aup_zu3_fpga_fusion"]["steps"]
    h_vis  = by_mode["camera_plus_lidar"]["steps"]

    tx_tr = [s["tgt_x_m"] for s in h_fpga[:28]]
    ty_tr = [s["tgt_y_m"] for s in h_fpga[:28]]
    ex_fp = [s["ego_x_m"] for s in h_fpga[:28]]
    ey_fp = [s["ego_y_m"] for s in h_fpga[:28]]
    est_x = [s["est_tgt_x_m"] for s in h_fpga if s["est_tgt_x_m"] is not None]
    est_y = [s["est_tgt_y_m"] for s in h_fpga if s["est_tgt_y_m"] is not None]

    ax.plot(tx_tr, ty_tr, lw=2.2, color="#D55E00", label="Hidden Oncoming AGV (West Aisle)")
    ax.scatter(est_x[::2], est_y[::2], s=26, marker="x", color="#009E73", zorder=5, label="AUP-ZU3 Q4.11 NLOS EKF Track")
    ax.plot(ex_fp, ey_fp, lw=2.6, color="#009E73", label="Ego AGV (AUP-ZU3 NLOS Safe Stop)")
    # Plot schematic 1-bounce virtual mirror ray at step 6
    s6 = h_fpga[6]
    # Bounce point on x = 2.0 between (ego_x, ego_y) and (2*2.0 - tgt_x, tgt_y)
    img_x6 = 4.0 - s6["tgt_x_m"]
    frac = (2.0 - s6["ego_x_m"]) / max(img_x6 - s6["ego_x_m"], 1e-6)
    by6 = s6["ego_y_m"] + frac * (s6["tgt_y_m"] - s6["ego_y_m"])
    ax.plot([s6["ego_x_m"], 2.0, s6["tgt_x_m"]], [s6["ego_y_m"], by6, s6["tgt_y_m"]], lw=1.7, ls=":", color="#E69F00", label="12 GHz 1-Bounce Virtual-Mirror Ray")

    ax.set_xlim(-8.5, 3.2)
    ax.set_ylim(-8.5, 2.8)
    ax.set_xlabel("Warehouse X Coordinate (m)")
    ax.set_ylabel("Warehouse Y Coordinate (m)")
    ax.set_title("(a) Top-Down Blind-Corner Virtual-Mirror Tracking")
    ax.legend(loc="lower left", framealpha=0.94, fontsize=7.5)

    ax = axes[1]
    for m_key, lbl, col, ls in [
        ("camera_plus_lidar", "Camera + 3D LiDAR Only (Late LOS -> Collision!)", "#D55E00", "-"),
        ("cam_lidar_impaired_rf", "Impaired RF Fusion (88°C GaN PA + I/Q Drift)", "#E69F00", "--"),
        ("cam_lidar_aup_zu3_fpga_fusion", "Compensated rftwin6g + AUP-ZU3 Q4.11 EKF", "#009E73", "-"),
    ]:
        st = by_mode[m_key]["steps"]
        ts = [s["time_s"] for s in st]
        vs = [s["ego_v_mps"] for s in st]
        ax.plot(ts, vs, lw=2.3, color=col, ls=ls, label=lbl)

    ax.axvline(1.15, color="#333333", lw=1.3, ls=":", label="Optical / 3D LiDAR First-LOS Line")
    ax.set_xlabel("Encounter Time (s)")
    ax.set_ylabel("Ego Robot Velocity (m/s)")
    ax.set_ylim(-0.2, 5.8)
    ax.set_title("(b) Pre-LOS Early Braking Velocity Profile")
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.7)

    fig.suptitle("[CLOSED-LOOP PHYSICAL-AI KINEMATICS] Seeing Around Blind Warehouse Corners Before Optical/LiDAR Line-of-Sight", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_blind_corner_kinematics_3modes.png", bbox_inches="tight")
    plt.close(fig)


def make_fig4_monte_carlo_ci(s2: dict) -> None:
    mc = s2["monte_carlo_1100_encounters_6baselines"]
    cfgs = [
        ("camera_only", "Cam\nOnly"),
        ("camera_plus_lidar", "Cam +\nLiDAR"),
        ("radio_only_ideal", "Radio\nOnly"),
        ("cam_lidar_ideal_radio", "Ideal\nFusion"),
        ("cam_lidar_impaired_rf", "Impaired\nRF"),
        ("cam_lidar_aup_zu3_fpga_fusion", "AUP-ZU3\nComp RF"),
    ]

    x_pos = np.arange(len(cfgs))
    c_pct = np.array([100.0 * float(mc[k]["collision_rate"]) for k, _ in cfgs])
    c_lo  = np.array([max(100.0 * (float(mc[k]["collision_rate"]) - float(mc[k]["collision_rate_ci95"][0])), 0.0) for k, _ in cfgs])
    c_hi  = np.array([max(100.0 * (float(mc[k]["collision_rate_ci95"][1]) - float(mc[k]["collision_rate"])), 0.0) for k, _ in cfgs])

    f_pct = np.array([100.0 * float(mc[k]["false_brake_rate"]) for k, _ in cfgs])
    f_lo  = np.array([max(100.0 * (float(mc[k]["false_brake_rate"]) - float(mc[k]["false_brake_rate_ci95"][0])), 0.0) for k, _ in cfgs])
    f_hi  = np.array([max(100.0 * (float(mc[k]["false_brake_rate_ci95"][1]) - float(mc[k]["false_brake_rate"])), 0.0) for k, _ in cfgs])

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))

    ax = axes[0]
    bs = ax.bar(x_pos, c_pct, yerr=[c_lo, c_hi], capsize=3.5, color=["#D55E00", "#E69F00", "#56B4E9", "#0072B2", "#CC79A7", "#009E73"], width=0.58)
    for b, v, hi in zip(bs, c_pct, c_hi):
        ax.text(b.get_x() + b.get_width() / 2, v + hi + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([l for _, l in cfgs], fontsize=8.2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Collision Rate (%, 900 Encounters, 95% CI)")
    ax.set_title("(a) Blind-Corner Collision Rate (Wilson 95% CI)")

    ax = axes[1]
    bs2 = ax.bar(x_pos, f_pct, yerr=[f_lo, f_hi], capsize=3.5, color=["#999999", "#999999", "#56B4E9", "#0072B2", "#D55E00", "#009E73"], width=0.58)
    for b, v, hi in zip(bs2, f_pct, f_hi):
        ax.text(b.get_x() + b.get_width() / 2, v + hi + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([l for _, l in cfgs], fontsize=8.2)
    ax.set_ylim(0, max(float(np.max(f_pct)) + 16.0, 45.0))
    ax.set_ylabel("False Emergency Braking Rate (%, 200 Empty Trials)")
    ax.set_title("(b) Empty-Aisle False-Alarm Braking Audit")

    ax = axes[2]
    rf_cfgs = [
        ("radio_only_ideal", "Radio\nOnly"),
        ("cam_lidar_ideal_radio", "Ideal\nFusion"),
        ("cam_lidar_impaired_rf", "Impaired\nRF"),
        ("cam_lidar_aup_zu3_fpga_fusion", "AUP-ZU3\nComp RF"),
    ]
    xr = np.arange(len(rf_cfgs))
    med_err = [float(mc[k]["median_nlos_loc_error_cm"] or 0.0) for k, _ in rf_cfgs]
    adv_s   = [float(mc[k]["median_pre_los_advance_warning_s"]) * 100.0 for k, _ in rf_cfgs]
    w = 0.36
    ax.bar(xr - w / 2, med_err, width=w, color="#0072B2", label="Median NLOS Pos Error (cm)")
    ax.bar(xr + w / 2, adv_s,   width=w, color="#009E73", label="Pre-LOS Advance Warning (cs = 0.01 s)")
    ax.set_xticks(xr)
    ax.set_xticklabels([l for _, l in rf_cfgs])
    ax.set_ylim(0, max(max(med_err), max(adv_s)) * 1.32)
    ax.set_ylabel("Error (cm) / Advance Warning (×10 ms)")
    ax.set_title("(c) NLOS Localization Accuracy & Pre-LOS Lead Time")
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.7)

    fig.suptitle("[1,100-ENCOUNTER STATISTICAL BENCHMARK ACROSS 5 WAREHOUSE LAYOUTS] Safety, False-Alarm Rate & RF-Impairment Impact", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_monte_carlo_1100_encounters_ci95.png", bbox_inches="tight")
    plt.close(fig)


def make_fig5_simulink_parity(sim: dict) -> None:
    rx0 = np.loadtxt(STAGE2_EXP / "golden_nlos_ekf_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    sil = np.loadtxt(HIL_EXP / "fpga_silicon_nlos_ekf_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    mism = int(np.sum(rx0 != sil))

    # Plot first 4 packed 32-step blind-corner encounters (128 steps)
    steps = np.arange(128)
    xe_gold = rx0[:128, 0].astype(np.float64) / 2048.0
    xe_sil  = sil[:128, 0].astype(np.float64) / 2048.0
    xm_gold = rx0[:128, 3].astype(np.float64) / 2048.0
    rk_sil  = sil[:128, 5].astype(np.float64) / 2048.0
    bk_sil  = sil[:128, 6].astype(np.float64) / 2048.0

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.6))

    ax = axes[0]
    ax.scatter(steps, xm_gold, s=11, alpha=0.50, color="#E69F00", label="Raw Unfolded Mirror X_meas (m)")
    ax.plot(steps, xe_gold, lw=2.2, color="#0072B2", label="Python / Simulink Q4.11 EKF X_est (m)")
    ax.plot(steps, xe_sil,  lw=1.4, ls="--", color="#009E73", label="Live AUP-ZU3 Silicon OCM X_est (m)")
    for boundary in (32, 64, 96):
        ax.axvline(boundary, color="#555555", lw=0.9, ls=":")
    ax.set_xlabel("Packed Stream Step Index (Encounters 0..3, 32 Steps Each)")
    ax.set_ylabel("Hidden Target X Position (m)")
    ax.set_ylim(-10.5, 3.5)
    ax.set_title(f"(a) Multi-Encounter Q4.11 EKF Parity ({mism} / 8,192 Mismatches)")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=7.8)

    ax = axes[1]
    ax.plot(steps, rk_sil, lw=2.1, color="#D55E00", label="Division-Free Collision Risk Score (Q4.11)")
    ax.fill_between(steps, 0.0, bk_sil, color="#009E73", alpha=0.28, step="mid", label="Hardware Emergency Brake Trigger (1.0)")
    for boundary in (32, 64, 96):
        ax.axvline(boundary, color="#555555", lw=0.9, ls=":")
    ax.set_xlabel("Packed Stream Step Index (Encounters 0..3)")
    ax.set_ylabel("Risk Score / Brake Command")
    ax.set_ylim(-0.1, 2.45)
    ax.set_title(f"(b) Division-Free TTC Emergency Brake Output (CRC {sim['simulink_output_crc32_hex']})")
    ax.legend(loc="upper right", framealpha=0.93, fontsize=7.8)

    fig.suptitle("[SIMULINK HDL CODER -> VIVADO XSIM -> AUP-ZU3 SILICON] Division-Free Q4.11 Virtual-Mirror EKF & TTC Accelerator", fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_simulink_nlos_ekf_ttc_rtl_parity.png", bbox_inches="tight")
    plt.close(fig)


def make_fig6_silicon(hil: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7))

    ax = axes[0]
    res_names = ["DSP48E2\n(360)", "CLB LUTs\n(70,560)", "CLB FFs\n(141,120)", "BRAM36\n(216)"]
    pcts = [
        float(hil["post_impl_dsp48e2_pct"]),
        float(hil["post_impl_lut_pct"]),
        float(hil["post_impl_ff_pct"]),
        round(100.0 * float(hil["post_impl_bram_tiles_used"]) / 216.0, 2),
    ]
    used_lbls = [
        f"{hil['post_impl_dsp48e2_used']}\n({pcts[0]:.1f}%)",
        f"{hil['post_impl_lut_used']}\n({pcts[1]:.1f}%)",
        f"{hil['post_impl_ff_used']}\n({pcts[2]:.1f}%)",
        f"{hil['post_impl_bram_tiles_used']}\n({pcts[3]:.1f}%)",
    ]
    bs = ax.bar(res_names, pcts, color=["#009E73", "#0072B2", "#56B4E9", "#E69F00"], width=0.56)
    for b, ul in zip(bs, used_lbls):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, ul, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0, max(max(pcts) * 1.45, 25.0))
    ax.set_ylabel("XCZU3EG Silicon Utilization (%)")
    ax.set_title(f"(a) Compact NLOS Core ({hil['pl_clock_mhz']:.1f} MHz, WNS {hil['wns_ns']:+.3f} ns)")

    ax = axes[1]
    modes = ["A53 Scalar\n(Uncached)", "A53 Scalar\n(Cached)", "A53 FP32\n(FPU)", "A53 NEON\n(4-Track)", "AUP-ZU3\nAXI-DMA"]
    vals = [
        float(hil["arm_uncached_scalar_us"]),
        float(hil["arm_cached_scalar_o3_us"]),
        float(hil["arm_cached_fp32_us"]),
        float(hil["arm_cached_neon_simd_us"]),
        float(hil["fpga_dma_latency_us"]),
    ]
    bs2 = ax.bar(modes, vals, color=["#999999", "#D55E00", "#E69F00", "#0072B2", "#009E73"], width=0.56)
    ax.set_yscale("log")
    ax.set_ylim(1.0, max(vals) * 5.0)
    ax.tick_params(axis="x", labelsize=8.0)
    for b, v in zip(bs2, vals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.2f} us", ha="center", va="bottom", fontsize=7.9, fontweight="bold")
    ax.set_ylabel("32-Encounter (1,024-Step) Latency (us, Log)")
    ax.set_title(f"(b) Fair CPU/NEON Benchmark ({hil['speedup_vs_cached_neon']}x vs NEON)")

    ax = axes[2]
    st = hil["separated_system_timing"]
    stages = [
        "Robot Control Step\n(20 Hz Kinematics)",
        "12 GHz Radar CPI\nObservation Window",
        "ZU3 AXI-DMA Batch\n(32 Encounters)",
        "ZU3 AXI-DMA Single\n32-Step Encounter",
        "ZU3 Single Step\nII=1 Pipeline",
    ]
    s_us = [
        float(st["robot_kinematics_control_step_ms"]) * 1000.0,
        float(st["radar_cpi_observation_window_ms"]) * 1000.0,
        float(st["fpga_axi_dma_1024steps_32encounters_us"]),
        float(st["fpga_dma_per_32step_encounter_us"]),
        float(st["fpga_pl_single_step_pipeline_ns"]) / 1000.0,
    ]
    y_p = np.arange(len(stages))
    hb = ax.barh(y_p, s_us, color=["#999999", "#56B4E9", "#0072B2", "#009E73", "#E69F00"], height=0.56)
    ax.set_xscale("log")
    ax.set_xlim(0.002, max(s_us) * 12.0)
    ax.set_yticks(y_p)
    ax.set_yticklabels(stages, fontsize=8.2)
    ax.invert_yaxis()
    for b, v in zip(hb, s_us):
        lbl = f"{v*1000.0:.1f} ns" if v < 0.05 else (f"{v:.2f} us" if v < 100.0 else f"{v/1000.0:.2f} ms")
        ax.text(v * 1.25, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=8.0, fontweight="bold")
    ax.set_xlabel("Duration (us, Log Scale — Strictly Separated!)")
    ax.set_title("(c) Radar CPI vs Control Loop vs FPGA Compute")

    fig.suptitle(
        f"[MEASURED ZYNQ ULTRASCALE+ SILICON — CSU_IDCODE {hil['csu_idcode']}] Live AUP-ZU3 NLOS EKF+TTC Verification (3,200 Encounters / 819,200 Words)",
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig6_live_aup_zu3_nlos_silicon_benchmark.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    s2  = json.loads((STAGE2_EXP / "beyond_sight_stage2_summary.json").read_text(encoding="utf-8"))
    sim = json.loads((SIM_EXP / "simulink_nlos_ekf_verification.json").read_text(encoding="utf-8"))
    hil = json.loads((HIL_EXP / "hil_nlos_ekf_silicon_summary.json").read_text(encoding="utf-8"))

    make_fig1_hfss()
    make_fig2_sionna_ad(s2)
    make_fig3_hero_kinematics()
    make_fig4_monte_carlo_ci(s2)
    make_fig5_simulink_parity(sim)
    make_fig6_silicon(hil)
    print(f"[Figures-BeyondSight] Generated all 6 300-DPI IEEE figures in {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
