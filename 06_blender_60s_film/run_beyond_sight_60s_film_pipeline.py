"""
Stage 6B (Deliverable 3: `6g-beyond-sight-physical-ai`) — Low-RAM RTX 4070 OptiX
180-Frame Chunk Render Driver, 6-Act Scientific Telemetry HUD Compositor, &
Multi-Target Video Encoder:
  1. Master CRF-16 1080p MP4 -> `C:/Users/fidel/Downloads/beyond_sight_6g_nlos_robotics_aup_zu3_60s_1080p.mp4`
  2. GitHub Repo CRF-24 1080p MP4 (<40 MB) -> `docs/video/beyond_sight_6g_nlos_robotics_aup_zu3_60s_1080p.mp4`
  3. Inline README Animated Showcase GIF (<9.5 MB) -> `docs/video/beyond_sight_60s_showcase.gif`
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE       = Path(__file__).resolve().parent
ROOT       = HERE.parent
HFSS_EXP   = ROOT / "01_hfss_robot_array" / "export"
STAGE2_EXP = ROOT / "02_warp_sionna_nlos" / "export"
SIM_EXP    = ROOT / "03_simulink_rtl" / "export"
HIL_EXP    = ROOT / "04_fpga_hil" / "export"
VID_DIR    = ROOT / "docs" / "video"

BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.2\blender.exe")
if not BLENDER_EXE.exists():
    cands = sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"))
    if cands:
        BLENDER_EXE = cands[-1]

DOWNLOADS_MP4 = Path(r"C:\Users\fidel\Downloads\beyond_sight_6g_nlos_robotics_aup_zu3_60s_1080p.mp4")


def find_ffmpeg() -> str:
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    raise RuntimeError("ffmpeg executable not found")


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["consolab.ttf", "segoeuib.ttf", "arialbd.ttf"] if bold else ["consola.ttf", "segoeui.ttf", "arial.ttf"]
    for nm in names:
        p = Path(r"C:\Windows\Fonts") / nm
        if p.exists():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def draw_hud_on_frame(
    img: Image.Image,
    fr: int,
    hf: dict,
    s2: dict,
    sim: dict,
    hil: dict,
    heros: list[dict],
    ad_traj: list[dict],
) -> Image.Image:
    rgba = img.convert("RGBA")
    ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
    drw = ImageDraw.Draw(ov)

    f_title = load_font(20, bold=True)
    f_sub   = load_font(15, bold=True)
    f_mono  = load_font(14, bold=False)
    f_small = load_font(13, bold=False)

    sec = (fr - 1) / 24.0
    act_idx = min((fr - 1) // 240, 5)
    act_titles = [
        "ACT I (0-10s): ANSYS HFSS 12.0 GHz 8-PORT ROBOT TURRET + SIONNA RT `dr.backward()` MIRROR STEERING",
        "ACT II (10-20s): RGB-D CAMERA + 3D LiDAR ONLY — BLIND-CORNER OCCLUSION & LATE-LOS COLLISION!",
        "ACT III (20-30s): UNCOMPENSATED 88C GaN PA + I/Q DRIFT (`rftwin6g`) — INTERMOD GHOST SPURS!",
        "ACT IV (30-40s): `rftwin6g` DVR-52 + 12 GHz VIRTUAL-MIRROR NLOS EKF — PRE-LOS EMERGENCY SAFE STOP!",
        "ACT V (40-50s): LIVE PHYSICAL AUP-ZU3 (XCZU3EG) — DIVISION-FREE Q4.11 EKF+TTC & 3,200 ENCOUNTERS",
        "ACT VI (50-60s): 1,100-TRIAL BENCHMARK ACROSS 5 OPENUSD WAREHOUSES & STRICT TIMING SEPARATION",
    ]

    drw.rounded_rectangle([24, 18, 1896, 92], radius=10, fill=(8, 14, 24, 210), outline=(45, 220, 145, 215), width=2)
    drw.text((40, 26), "6G BEYOND SIGHT: 12.0 GHz NLOS BLIND-CORNER ROBOTICS WITH SIONNA RT, RFTWIN6G & LIVE AUP-ZU3", font=f_title, fill=(238, 248, 255, 255))
    drw.text((40, 56), act_titles[act_idx], font=f_sub, fill=(255, 188, 78, 255))
    drw.text((1685, 56), f"T = {sec:05.2f} / 60.00 s", font=f_sub, fill=(115, 250, 175, 255))

    mc = s2["monte_carlo_1100_encounters_6baselines"]
    rc = s2["rftwin6g_isac_calibration"]
    st = hil["separated_system_timing"]

    drw.rounded_rectangle([24, 830, 1110, 1058], radius=10, fill=(8, 14, 24, 206), outline=(70, 145, 195, 195), width=2)
    drw.text((40, 840), "[SIMULATED HFSS 12.0 GHz + 5 OPENUSD/SIONNA RT WAREHOUSES + RFTWIN6G IMPAIRMENT LOOP]", font=f_sub, fill=(95, 215, 255, 255))
    drw.text(
        (40, 864),
        f"HFSS 8-Port Turret (12G)  : |S22|={hf['s22_inner_12ghz_db']:.2f} dB, |S21|={hf['s21_adjacent_coupling_12ghz_db']:.2f} dB, smax={hf['passivity_max_sigma_across_band']:.4f}<1 | CUDA AD=+{s2['sionna_cuda_ad_turret_gain_db']:.2f} dB",
        font=f_mono, fill=(225, 235, 245, 255),
    )
    drw.text(
        (40, 886),
        f"1,100-Trial Collision Rate: Cam+LiDAR={mc['camera_plus_lidar']['collision_rate_pct']:.1f}% | Impaired RF={mc['cam_lidar_impaired_rf']['collision_rate_pct']:.1f}% -> AUP-ZU3 Fusion={mc['cam_lidar_aup_zu3_fpga_fusion']['collision_rate_pct']:.2f}%",
        font=f_mono, fill=(255, 214, 125, 255),
    )
    drw.text(
        (40, 908),
        f"False Brake & NLOS Lead   : Impaired False-Stop={mc['cam_lidar_impaired_rf']['false_brake_rate_pct']:.1f}% -> Comp={mc['cam_lidar_aup_zu3_fpga_fusion']['false_brake_rate_pct']:.1f}% | Err={mc['cam_lidar_aup_zu3_fpga_fusion']['median_nlos_loc_error_cm']} cm | +{mc['cam_lidar_aup_zu3_fpga_fusion']['median_pre_los_advance_warning_s']:.2f}s Pre-LOS",
        font=f_mono, fill=(135, 255, 180, 255),
    )

    drw.text((40, 940), "[MEASURED PHYSICAL ZYNQ ULTRASCALE+ SILICON DOMAIN — LIVE REAL DIGITAL AUP-ZU3]", font=f_sub, fill=(115, 255, 158, 255))
    drw.text(
        (40, 964),
        f"Silicon ID & Utilization  : CSU_IDCODE={hil['csu_idcode']} | DSP48E2={hil['post_impl_dsp48e2_used']}/360 ({hil['post_impl_dsp48e2_pct']:.1f}%) | LUT={hil['post_impl_lut_used']} | {hil['pl_clock_mhz']:.1f} MHz (WNS {hil['wns_ns']:+.3f} ns)",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (40, 986),
        f"100 Frames / 3,200 Tracks : {hil['distinct_dma_frames_passed']}/100 Unique CRCs ({hil['verified_int16_output_words_total']:,} Int16 Words, 0 Mismatches) | Frame0={hil['frame0_fpga_crc32']}",
        font=f_mono, fill=(225, 245, 230, 255),
    )
    drw.text(
        (40, 1008),
        f"Separated System Timing   : Control=50.0 ms | Radar CPI=2.56 ms | ZU3 Encounter={st['fpga_dma_per_32step_encounter_us']:.3f} us ({st['fpga_pl_single_step_pipeline_ns']:.1f} ns/step, {hil['speedup_vs_cached_neon']}x NEON)",
        font=f_mono, fill=(130, 255, 170, 255),
    )

    bx0, by0, bx1, by1 = 1485, 780, 1896, 1058
    drw.rounded_rectangle([bx0, by0, bx1, by1], radius=10, fill=(8, 14, 24, 212), outline=(255, 165, 60, 195), width=2)

    by_mode = {h["mode"]: h["steps"] for h in heros}
    if act_idx == 0:
        sk = min(max((fr - 10) // 9, 0), len(ad_traj) - 1)
        row = ad_traj[sk]
        drw.text((bx0 + 14, by0 + 10), f"CUDA AD STEP {sk:02d}/23 (`dr.backward()`)", font=f_sub, fill=(255, 195, 88, 255))
        drw.text((bx0 + 14, by0 + 34), f"Yaw={row['yaw_deg']} deg | Pitch={row['pitch_deg']} deg", font=f_small, fill=(225, 235, 248, 255))
        drw.text((bx0 + 14, by0 + 54), f"NLOS Mirror Obj = {float(row['nlos_objective_db']):.2f} dB", font=f_small, fill=(115, 255, 165, 255))
        vals = [float(r["nlos_objective_db"]) for r in ad_traj]
        vmin, vmax = min(vals) - 0.3, max(vals) + 0.3
        px0, py0, pw, ph = bx0 + 22, by0 + 84, 365, 162
        drw.rectangle([px0, py0, px0 + pw, py0 + ph], outline=(85, 115, 145, 185), width=1)
        pts = []
        for ii in range(sk + 1):
            xx = px0 + int((ii / max(len(vals) - 1, 1)) * pw)
            yy = py0 + ph - int(((vals[ii] - vmin) / max(vmax - vmin, 1e-6)) * ph)
            pts.append((xx, yy))
        if len(pts) >= 2:
            drw.line(pts, fill=(55, 235, 165, 255), width=3)
    elif act_idx in (1, 2, 3):
        m_sel = "camera_plus_lidar" if act_idx == 1 else ("cam_lidar_impaired_rf" if act_idx == 2 else "cam_lidar_aup_zu3_fpga_fusion")
        st_l  = by_mode[m_sel]
        k_s   = min(int(((fr - 1) % 240) * len(st_l) / 240.0), len(st_l) - 1)
        cur   = st_l[k_s]
        hdr_l = "CAM+LiDAR: BLIND PRE-LOS!" if act_idx == 1 else ("IMPAIRED RF: GHOST SPURS" if act_idx == 2 else "AUP-ZU3 NLOS EKF: SAFE STOP")
        h_col = (255, 95, 75, 240) if act_idx == 1 else ((255, 185, 75, 240) if act_idx == 2 else (75, 248, 160, 245))
        drw.text((bx0 + 14, by0 + 10), "TOP-DOWN NLOS RADAR MAP", font=f_sub, fill=(255, 195, 88, 255))
        drw.text((bx0 + 14, by0 + 32), f"{hdr_l} (v={cur['ego_v_mps']:.1f} m/s)", font=f_small, fill=h_col)
        mx0, my0, mw, mh = bx0 + 24, by0 + 62, 360, 196
        drw.rectangle([mx0, my0, mx0 + mw, my0 + mh], outline=(85, 115, 145, 185), width=1)
        # Map world [-8.5, 3.0] x [-8.5, 2.5] into radar mini-map
        to_m = lambda wx, wy: (
            mx0 + int(((wx + 8.5) / 11.5) * mw),
            my0 + mh - int(((wy + 8.5) / 11.0) * mh),
        )
        c0 = to_m(-8.5, -2.0); c1 = to_m(-2.0, -8.5)
        drw.rectangle([c0[0], c0[1], c1[0], c1[1]], fill=(65, 75, 90, 180), outline=(120, 135, 155, 200))
        mw0 = to_m(2.0, -8.5); mw1 = to_m(2.0, 2.5)
        drw.line([mw0, mw1], fill=(80, 180, 255, 220), width=3)
        ep = to_m(cur["ego_x_m"], cur["ego_y_m"])
        tp = to_m(cur["tgt_x_m"], cur["tgt_y_m"])
        drw.ellipse([ep[0] - 6, ep[1] - 6, ep[0] + 6, ep[1] + 6], fill=(65, 225, 255, 255))
        drw.ellipse([tp[0] - 6, tp[1] - 6, tp[0] + 6, tp[1] + 6], fill=(255, 125, 60, 255))
        if cur["est_tgt_x_m"] is not None:
            estp = to_m(cur["est_tgt_x_m"], cur["est_tgt_y_m"])
            drw.ellipse([estp[0] - 9, estp[1] - 9, estp[0] + 9, estp[1] + 9], outline=h_col, width=2)
    else:
        drw.text((bx0 + 14, by0 + 10), "1,100-TRIAL COLLISION RATE", font=f_sub, fill=(115, 255, 158, 255))
        bars = [
            (f"Camera + 3D LiDAR : {mc['camera_plus_lidar']['collision_rate_pct']:.1f}%", mc["camera_plus_lidar"]["collision_rate_pct"], (235, 90, 80, 240)),
            (f"Impaired RF (88C) : {mc['cam_lidar_impaired_rf']['collision_rate_pct']:.1f}%", mc["cam_lidar_impaired_rf"]["collision_rate_pct"], (245, 185, 75, 235)),
            (f"AUP-ZU3 Comp NLOS : {mc['cam_lidar_aup_zu3_fpga_fusion']['collision_rate_pct']:.2f}%", max(mc["cam_lidar_aup_zu3_fpga_fusion"]["collision_rate_pct"], 2.0), (55, 235, 165, 255)),
        ]
        for bi, (blbl, val, bcol) in enumerate(bars):
            yy = by0 + 50 + bi * 68
            drw.text((bx0 + 18, yy), blbl, font=f_small, fill=(235, 242, 250, 255))
            bw = max(int((min(val, 100.0) / 100.0) * 365), 8)
            drw.rectangle([bx0 + 18, yy + 22, bx0 + 18 + bw, yy + 44], fill=bcol)

    return Image.alpha_composite(rgba, ov).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diag-only", action="store_true")
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--chunk-size", type=int, default=180)
    ap.add_argument("--out-mp4", type=str, default=str(DOWNLOADS_MP4))
    args = ap.parse_args()
    out_mp4 = Path(args.out_mp4)

    render_script = HERE / "render_beyond_sight_60s_cycles.py"
    tmp_root = Path(tempfile.gettempdir()) / "beyond_sight_60s_film_work"
    optix_cache = tmp_root / "optix_cache"
    optix_cache.mkdir(parents=True, exist_ok=True)
    os.environ["OPTIX_CACHE_PATH"] = str(optix_cache)
    raw_dir  = tmp_root / "raw_frames"
    hud_dir  = tmp_root / "hud_frames"
    diag_dir = tmp_root / "diag_stills"
    raw_dir.mkdir(parents=True, exist_ok=True)
    hud_dir.mkdir(parents=True, exist_ok=True)
    diag_dir.mkdir(parents=True, exist_ok=True)

    if args.diag_only:
        for d_fr in (120, 360, 840, 1080):
            subprocess.run([
                str(BLENDER_EXE), "-b", "-P", str(render_script),
                "--", "--out-dir", str(diag_dir), "--samples", str(args.samples), "--single", str(d_fr),
            ], check=True)
        print(f"[BeyondSight-Film] Diagnostic stills saved in {diag_dir}", flush=True)
        return

    t0 = time.time()
    total_frames = 1440
    for s_fr in range(1, total_frames + 1, args.chunk_size):
        e_fr = min(s_fr + args.chunk_size - 1, total_frames)
        if all((raw_dir / f"frame_{k:04d}.png").exists() for k in range(s_fr, e_fr + 1)):
            print(f"[BeyondSight-Film] Chunk {s_fr}..{e_fr} already rendered, skipping...", flush=True)
            continue
        print(f"[BeyondSight-Film] Launching RTX 4070 OptiX chunk {s_fr}..{e_fr} ({args.samples} samples + OptiX Denoiser)...", flush=True)
        subprocess.run([
            str(BLENDER_EXE), "-b", "-P", str(render_script),
            "--", "--out-dir", str(raw_dir), "--start", str(s_fr), "--end", str(e_fr), "--samples", str(args.samples),
        ], check=True)

    hf    = json.loads((HFSS_EXP / "hfss_robot_turret_summary.json").read_text(encoding="utf-8"))
    s2    = json.loads((STAGE2_EXP / "beyond_sight_stage2_summary.json").read_text(encoding="utf-8"))
    sim   = json.loads((SIM_EXP / "simulink_nlos_ekf_verification.json").read_text(encoding="utf-8"))
    hil   = json.loads((HIL_EXP / "hil_nlos_ekf_silicon_summary.json").read_text(encoding="utf-8"))
    heros = json.loads((STAGE2_EXP / "hero_blind_corner_trajectories.json").read_text(encoding="utf-8"))
    with (STAGE2_EXP / "differentiable_turret_nlos_trajectory.csv").open("r", encoding="utf-8") as fp:
        ad_traj = list(csv.DictReader(fp))

    print("[BeyondSight-Film] Compositing 1,440 6-Act Telemetry HUD frames...", flush=True)
    for fr in range(1, total_frames + 1):
        with Image.open(raw_dir / f"frame_{fr:04d}.png") as im:
            out_im = draw_hud_on_frame(im, fr, hf, s2, sim, hil, heros, ad_traj)
            out_im.save(hud_dir / f"hud_{fr:04d}.png", compress_level=1)
            if fr in (120, 360, 840, 1080):
                out_im.save(tmp_root / f"verify_beyond_sight_hud_{fr:04d}.png")

    ffmpeg_exe = find_ffmpeg()
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-framerate", "24",
        "-i", str(hud_dir / "hud_%04d.png"),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "16",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ], check=True)

    VID_DIR.mkdir(parents=True, exist_ok=True)
    repo_mp4 = VID_DIR / "beyond_sight_6g_nlos_robotics_aup_zu3_60s_1080p.mp4"
    repo_gif = VID_DIR / "beyond_sight_60s_showcase.gif"
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-c:v", "libx264",
        "-preset", "slow",
        "-crf", "24",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(repo_mp4),
    ], check=True)
    subprocess.run([
        ffmpeg_exe, "-y",
        "-i", str(out_mp4),
        "-vf", "setpts=0.18*PTS,fps=8,scale=680:-2:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4",
        "-loop", "0",
        str(repo_gif),
    ], check=True)

    shutil.rmtree(raw_dir, ignore_errors=True)
    shutil.rmtree(hud_dir, ignore_errors=True)
    print(
        f"[BeyondSight-Film] COMPLETE in {time.time() - t0:.1f}s -> Master: {out_mp4} ({out_mp4.stat().st_size / 1e6:.1f} MB) | "
        f"Repo MP4: {repo_mp4.stat().st_size / 1e6:.2f} MB | Repo GIF: {repo_gif.stat().st_size / 1e6:.2f} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
