# SPDX-FileCopyrightText: Copyright (c) 2026 Fidel Makatia
# SPDX-License-Identifier: Apache-2.0
"""Independent EM Passivity, Clean-Clone Archive, Raycast Occlusion, Q4.11 Arithmetic,
& Live AUP-ZU3 Silicon Audit for Deliverable 3 (`6g-beyond-sight-physical-ai`).
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT       = Path(__file__).resolve().parents[1]
HFSS_EXP   = ROOT / "01_hfss_robot_array" / "export"
STAGE2_DIR = ROOT / "02_warp_sionna_nlos"
STAGE2_EXP = STAGE2_DIR / "export"
SIM_EXP    = ROOT / "03_simulink_rtl" / "export"
HIL_EXP    = ROOT / "04_fpga_hil" / "export"
FIG_DIR    = ROOT / "docs" / "figures"
VID_DIR    = ROOT / "docs" / "video"

sys.path.insert(0, str(STAGE2_DIR))
from run_beyond_sight_sionna_nlos import check_los_occluded_by_corner, sim_nlos_ekf_ttc_q411_bit_exact  # noqa: E402


def test_hfss_clean_clone_archives_passivity_and_embedded_patterns() -> None:
    s8p_path = HFSS_EXP / "robot_turret_8port_12p0GHz.s8p"
    npz_path = HFSS_EXP / "hfss_robot_turret_12p0GHz_patterns.npz"
    assert s8p_path.exists() and s8p_path.stat().st_size > 20_000, "Missing Touchstone .s8p!"
    assert npz_path.exists() and npz_path.stat().st_size > 10_000, "Missing clean-clone 3D pattern .npz archive!"

    arc = np.load(npz_path)
    S_all = arc["S_matrix"]
    e_th  = arc["E_theta_embedded"]
    e_ph  = arc["E_phi_embedded"]
    assert S_all.shape == (161, 8, 8)
    assert e_th.shape == (8, 37, 72) and e_ph.shape == (8, 37, 72)

    # Independently verify multiport passivity sigma_max(S(f)) < 1.0 and reciprocity across all 161 frequencies!
    for k in range(S_all.shape[0]):
        sv_max = float(np.linalg.svd(S_all[k], compute_uv=False)[0])
        assert sv_max < 1.0, f"Passivity violation at index {k}: sigma_max = {sv_max:.5f}"
        rec_err = float(np.max(np.abs(S_all[k] - S_all[k].T)))
        assert rec_err < 1e-6, f"Reciprocity violation at index {k}: {rec_err}"

    # Verify non-trivial embedded radiation power on all 8 ports
    for p in range(8):
        p_rad = float(np.mean(np.abs(e_th[p]) ** 2 + np.abs(e_ph[p]) ** 2))
        assert p_rad > 1e-3, f"Degenerate embedded pattern on port {p}: {p_rad}"


def test_openusd_raycast_occlusion_and_100frame_q411_recalculation() -> None:
    usd_dir = STAGE2_DIR / "scenes" / "openusd"
    usda_files = sorted(usd_dir.glob("*.usda"))
    assert len(usda_files) >= 5, f"Expected >= 5 OpenUSD warehouse stages, found {len(usda_files)}"
    for uf in usda_files:
        txt = uf.read_text(encoding="utf-8")
        assert "#usda 1.0" in txt and 'upAxis = "Z"' in txt

    # Verify geometric raycast blind-corner occlusion vs clear intersection LOS
    assert check_los_occluded_by_corner((0.0, -6.0), (-6.0, 0.0), 2.0) is True
    assert check_los_occluded_by_corner((0.0, -0.5), (-0.8, 0.0), 2.0) is False

    s2 = json.loads((STAGE2_EXP / "beyond_sight_stage2_summary.json").read_text(encoding="utf-8"))
    mc = s2["monte_carlo_1100_encounters_6baselines"]
    assert mc["camera_plus_lidar"]["positive_encounters"] == 900
    assert mc["camera_plus_lidar"]["negative_empty_trials"] == 200
    assert mc["cam_lidar_aup_zu3_fpga_fusion"]["collision_rate"] < mc["camera_plus_lidar"]["collision_rate"] * 0.25
    assert mc["cam_lidar_aup_zu3_fpga_fusion"]["false_brake_rate"] < mc["cam_lidar_impaired_rf"]["false_brake_rate"]

    # Independently recalculate ALL 100 1,024-beat DMA frames (`3,200` encounters = `819,200` int16 words!)
    with gzip.open(STAGE2_EXP / "independent_100frames_nlos_ekf_dma_tx_s16.csv.gz", "rt", encoding="utf-8") as gz_fp:
        all100_tx = np.loadtxt(gz_fp, dtype=np.int16, delimiter=",").reshape(100, 1024, 8)

    manifest = s2["independent_100_frames_manifest"]
    assert len(manifest) == 100
    seen_crcs: set[int] = set()
    for fid in range(100):
        out_frame = np.zeros((1024, 8), dtype=np.int16)
        for trk in range(32):
            s0 = trk * 32
            out_frame[s0 : s0 + 32] = sim_nlos_ekf_ttc_q411_bit_exact(all100_tx[fid, s0 : s0 + 32])
        crc = int(zlib.crc32(np.ascontiguousarray(out_frame, dtype="<i2").tobytes()) & 0xFFFFFFFF)
        exp_u32 = int(manifest[fid]["expected_crc32_u32"])
        assert crc == exp_u32, f"Frame {fid} CRC mismatch: 0x{crc:08X} != 0x{exp_u32:08X}"
        seen_crcs.add(crc)
    assert len(seen_crcs) == 100


def test_simulink_vivado_timing_and_aup_zu3_silicon_parity() -> None:
    sim = json.loads((SIM_EXP / "simulink_nlos_ekf_verification.json").read_text(encoding="utf-8"))
    hil = json.loads((HIL_EXP / "hil_nlos_ekf_silicon_summary.json").read_text(encoding="utf-8"))

    gold_rx0 = np.loadtxt(STAGE2_EXP / "golden_nlos_ekf_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    sil_rx0  = np.loadtxt(HIL_EXP / "fpga_silicon_nlos_ekf_rx_1024x8_s16.csv", dtype=np.int16, delimiter=",")
    assert np.array_equal(gold_rx0, sil_rx0), "AUP-ZU3 JTAG OCM readback mismatch vs Python/Simulink!"

    assert sim["bit_exact_mismatches_vs_python"] == 0
    assert sim["hardware_dividers"] == 0
    assert hil["jtag_ocm_mismatches"] == 0
    assert hil["arm_neon_vs_scalar_mismatches"] == 0
    assert hil["distinct_dma_frames_passed"] == 100
    assert hil["blind_corner_encounters_verified_on_silicon"] == 3200
    assert hil["verified_int16_output_words_total"] == 819200
    assert hil["csu_idcode"].upper() == "0X14710093"

    tim_txt = (HIL_EXP / "timing_post_impl.rpt").read_text(encoding="utf-8", errors="ignore")
    wns, whs, tns = None, None, None
    lines = tim_txt.splitlines()
    for i, ln in enumerate(lines):
        if "WNS(ns)" in ln and "TNS(ns)" in ln:
            for nxt in lines[i + 1 : i + 5]:
                ps = nxt.split()
                if len(ps) >= 6 and re.match(r"^-?\d+\.\d+$", ps[0]):
                    wns, tns, whs = float(ps[0]), float(ps[1]), float(ps[4])
                    break
            break
    assert wns is not None and wns > 0.0 and tns == 0.0 and whs >= 0.0

    uart_txt = (HIL_EXP / "uart_com7_nlos_ekf_live.log").read_text(encoding="utf-8", errors="ignore")
    assert "DISTINCT_100_PASS=100" in uart_txt and "AUP_ZU3_NLOS_EKF_HIL_ALL_DONE" in uart_txt

    for fn in [
        "fig1_hfss_12g_robot_turret_array.png",
        "fig2_sionna_cuda_ad_virtual_mirror.png",
        "fig3_blind_corner_kinematics_3modes.png",
        "fig4_monte_carlo_1100_encounters_ci95.png",
        "fig5_simulink_nlos_ekf_ttc_rtl_parity.png",
        "fig6_live_aup_zu3_nlos_silicon_benchmark.png",
    ]:
        fp = FIG_DIR / fn
        assert fp.exists() and fp.stat().st_size > 50_000, f"Missing figure: {fp}"

    mp4 = VID_DIR / "beyond_sight_6g_nlos_robotics_aup_zu3_60s_1080p.mp4"
    gif = VID_DIR / "beyond_sight_60s_showcase.gif"
    assert mp4.exists() and 1_000_000 < mp4.stat().st_size < 42_000_000
    assert gif.exists() and 200_000 < gif.stat().st_size < 10_000_000


def main() -> None:
    print("[Audit-BeyondSight] 1/3 Verifying Clean-Clone HFSS .s8p/.npz Passivity, Reciprocity & 3D Embedded Patterns...", flush=True)
    test_hfss_clean_clone_archives_passivity_and_embedded_patterns()
    print("[Audit-BeyondSight] 2/3 Verifying 5 OpenUSD Stages, Raycast Occlusion & Recomputing All 100 Frames (3,200 Encounters / 819,200 Words)...", flush=True)
    test_openusd_raycast_occlusion_and_100frame_q411_recalculation()
    print("[Audit-BeyondSight] 3/3 Verifying Simulink, Vivado Post-Route Timing, Live AUP-ZU3 Silicon Readback, Figures & Media...", flush=True)
    test_simulink_vivado_timing_and_aup_zu3_silicon_parity()
    print("[Audit-BeyondSight] ALL INDEPENDENT EM, OPENUSD, FIXED-POINT & LIVE SILICON AUDITS PASSED!", flush=True)


if __name__ == "__main__":
    main()
