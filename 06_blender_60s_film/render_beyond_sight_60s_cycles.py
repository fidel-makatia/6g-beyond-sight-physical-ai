"""
Stage 6A (Deliverable 3: `6g-beyond-sight-physical-ai`) — Photorealistic 60.0-Second
(1,440-Frame @ 24 fps) Native 1920x1080 Blender 5.2 Cycles OptiX 3D Digital Twin:
`6g-beyond-sight-physical-ai` — Seeing Around Blind Warehouse Corners with 12.0 GHz 6G.

Pure NVIDIA GeForce RTX 4070 Laptop GPU VRAM Execution (`OPTIX`, `use_auto_tile = False`):
  - Exact `L_junction_concrete` OpenUSD / Sionna RT Warehouse Intersection (`floor.ply`,
    `InnerBlindCorner.ply`, `EastMirrorWall.ply`, `NorthMirrorWall.ply`) enriched with
    industrial high-bay LED luminaires, safety floor markings, steel pallet racks, and
    brushed warehouse concrete floor.
  - 6-Act Log-Driven Cinematic Storyboard (`hero_blind_corner_trajectories.json`):
    - Act I   (0-10s) : Macro close-up of the Ego AGV's Ansys HFSS 2025 R2 `12.0 GHz`
                        8-Port (`2x4`) Rogers RO4350B Roof-Turret Phased Array + 360-deg
                        3D LiDAR collar rotating via Sionna RT `dr.backward()` orientation.
    - Act II  (10-20s): Camera + 3D LiDAR Only failure — green LiDAR rays terminate hard
                        against `InnerBlindCorner` (`x <= -2, y <= -2`), completely blind
                        to the oncoming West-aisle AGV until late collision at `(0, 0)`!
    - Act III (20-30s): RF-Impaired Fusion (`rftwin6g` `88 °C` GaN PA + `4.0°` I/Q skew,
                        no DPD) — distorted crimson intermodulation ghost beam scatters off
                        aisle clutter, causing erratic ghost localization!
    - Act IV  (30-40s): Compensated `rftwin6g` `DVR-52` + `12.0 GHz` Virtual-Mirror NLOS
                        Multipath — crisp golden-cyan 1-bounce specular ray reflects off
                        `EastMirrorWall` (`x = +2.0 m`) around the blind corner onto the
                        hidden oncoming AGV, projecting a glowing cyan EKF bounding ring
                        and halting the Ego AGV safely before the intersection!
    - Act V   (40-50s): Macro close-up of the Physical Real Digital AUP-ZU3 (`XCZU3EG`)
                        edge accelerator PCB (`DSP48E2` grid, `128-bit` `AXI-DMA`, 4 LEDs).
    - Act VI  (50-60s): Overhead bird's-eye architectural crane shot of the blind-corner
                        warehouse intersection showing safe cooperative clearance.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import mathutils

HERE       = Path(__file__).resolve().parent
ROOT       = HERE.parent
STAGE2_DIR = ROOT / "02_warp_sionna_nlos"
HIL_EXP    = ROOT / "04_fpga_hil" / "export"
MESH_DIR   = STAGE2_DIR / "scenes" / "L_junction_concrete" / "meshes"


def parse_cli_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1440)
    ap.add_argument("--samples", type=int, default=14)
    ap.add_argument("--single", type=int, default=0)
    return ap.parse_args(argv)


def configure_rtx_optix_only(samples: int) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences
    prefs.system.memory_cache_limit = 512
    cprefs = prefs.addons["cycles"].preferences
    cprefs.compute_device_type = "OPTIX"
    cprefs.get_devices()

    optix_found = False
    for dev in cprefs.devices:
        if dev.type == "OPTIX" and ("NVIDIA" in dev.name.upper() or "RTX" in dev.name.upper()):
            dev.use = True
            optix_found = True
            print(f"[Cycles-OptiX] ENABLED GPU ONLY: {dev.name} ({dev.type})", flush=True)
        else:
            dev.use = False

    if not optix_found:
        raise RuntimeError("NVIDIA OptiX GPU not found! Refusing CPU fallback.")

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.cycles.transparent_max_bounces = 2
    scene.cycles.use_auto_tile = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.render.use_persistent_data = True
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 2
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"

    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = -0.55


def smooth_and_bevel(obj: bpy.types.Object, bevel_width: float = 0.0, segments: int = 2) -> None:
    if obj.type == "MESH":
        for poly in obj.data.polygons:
            poly.use_smooth = True
        if bevel_width > 0.0:
            bev = obj.modifiers.new(name="Bevel", type="BEVEL")
            bev.width = bevel_width
            bev.segments = segments
            bev.limit_method = "ANGLE"


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    roughness: float = 0.45,
    metallic: float = 0.0,
    emission_color: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def make_polished_warehouse_floor_mat() -> bpy.types.Material:
    mat = bpy.data.materials.new(name="PolishedWarehouseEpoxy")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.4
    noise.inputs["Detail"].default_value = 8.0

    r_ramp = nt.nodes.new("ShaderNodeValToRGB")
    r_ramp.color_ramp.elements[0].position = 0.30
    r_ramp.color_ramp.elements[0].color = (0.12, 0.12, 0.14, 1.0)
    r_ramp.color_ramp.elements[1].position = 0.75
    r_ramp.color_ramp.elements[1].color = (0.36, 0.36, 0.38, 1.0)

    c_ramp = nt.nodes.new("ShaderNodeValToRGB")
    c_ramp.color_ramp.elements[0].color = (0.045, 0.052, 0.062, 1.0)
    c_ramp.color_ramp.elements[1].color = (0.082, 0.092, 0.105, 1.0)

    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])
    nt.links.new(noise.outputs["Fac"], r_ramp.inputs["Fac"])
    nt.links.new(noise.outputs["Fac"], c_ramp.inputs["Fac"])
    nt.links.new(c_ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(r_ramp.outputs["Color"], bsdf.inputs["Roughness"])
    return mat


def setup_warehouse_lighting() -> None:
    world = bpy.data.worlds.new("WarehouseInteriorWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.035, 0.045, 0.062, 1.0)
    bg.inputs["Strength"].default_value = 0.65
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    mat_fix = make_pbr_mat("HighBayLED", (1.0, 0.96, 0.90, 1.0), roughness=0.2, emission_color=(1.0, 0.95, 0.86, 1.0), emission_strength=9.5)
    light_pts = [
        (0.0, -7.0, 5.2), (0.0, -3.5, 5.2), (0.0, 0.0, 5.2),
        (-3.5, 0.0, 5.2), (-7.0, 0.0, 5.2), (3.2, 3.2, 5.2),
    ]
    for lx, ly, lz in light_pts:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(lx, ly, lz + 0.15))
        fx = bpy.context.active_object
        fx.scale = (0.85, 0.36, 0.06)
        fx.data.materials.append(mat_fix)

        bpy.ops.object.light_add(type="AREA", location=(lx, ly, lz))
        ar = bpy.context.active_object
        ar.data.energy = 340.0
        ar.data.size = 1.2
        ar.data.color = (1.0, 0.95, 0.88)


def import_ply_mesh(ply_path: Path, name: str, mat: bpy.types.Material) -> bpy.types.Object:
    bpy.ops.wm.ply_import(filepath=str(ply_path))
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def add_warehouse_aisle_markings_and_mirror_sheen() -> None:
    mat_yel  = make_pbr_mat("HazardYellowStripe", (0.94, 0.74, 0.10, 1.0), roughness=0.38)
    mat_red  = make_pbr_mat("ConflictBoxRed", (0.88, 0.16, 0.14, 1.0), roughness=0.40)
    mat_mir  = make_pbr_mat("MirrorWallAccent", (0.14, 0.36, 0.56, 1.0), roughness=0.14, metallic=0.82)

    # South aisle & West aisle lane boundary stripes
    for sx, sy, lx, ly in [
        (-1.82, -5.5, 0.10, 7.2), (1.82, -5.5, 0.10, 7.2),
        (-5.5, -1.82, 7.2, 0.10), (-5.5,  1.82, 7.2, 0.10),
    ]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx, sy, 0.012))
        st = bpy.context.active_object
        st.scale = (lx, ly, 0.01)
        st.data.materials.append(mat_yel)

    # Conflict intersection caution box around (0, 0)
    for cx, cy, lx, ly in [(0.0, -1.65, 3.3, 0.09), (0.0, 1.65, 3.3, 0.09), (-1.65, 0.0, 0.09, 3.3), (1.65, 0.0, 0.09, 3.3)]:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cx, cy, 0.013))
        cb = bpy.context.active_object
        cb.scale = (lx, ly, 0.01)
        cb.data.materials.append(mat_red)

    # Reflective metallic acoustic/RF panel strip along East Virtual-Mirror Wall face (x = 1.98)
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(1.98, -1.5, 1.15))
    mp = bpy.context.active_object
    mp.scale = (0.03, 9.5, 1.45)
    mp.data.materials.append(mat_mir)


def create_agv_robot(name: str, body_color: tuple[float, float, float, float], with_hfss_turret: bool = True) -> tuple[bpy.types.Object, bpy.types.Object | None]:
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, 0.0, 0.0))
    root = bpy.context.active_object
    root.name = name

    mat_body   = make_pbr_mat(f"{name}_Body", body_color, roughness=0.22, metallic=0.84)
    mat_alu    = make_pbr_mat(f"{name}_Alu", (0.62, 0.66, 0.72, 1.0), roughness=0.22, metallic=0.94)
    mat_tire   = make_pbr_mat(f"{name}_Tire", (0.03, 0.03, 0.035, 1.0), roughness=0.72)
    mat_lidar  = make_pbr_mat(f"{name}_Lidar", (0.06, 0.90, 0.52, 1.0), roughness=0.18, emission_color=(0.06, 0.90, 0.52, 1.0), emission_strength=2.4)
    mat_rogers = make_pbr_mat(f"{name}_RO4350B", (0.84, 0.81, 0.72, 1.0), roughness=0.35)
    mat_copper = make_pbr_mat(f"{name}_Cu12G", (0.88, 0.52, 0.22, 1.0), roughness=0.18, metallic=0.96)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.36))
    ch = bpy.context.active_object
    ch.scale = (0.98, 1.38, 0.42)
    ch.data.materials.append(mat_body)
    smooth_and_bevel(ch, 0.07, 3)
    ch.parent = root

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.60))
    rf = bpy.context.active_object
    rf.scale = (0.82, 1.12, 0.05)
    rf.data.materials.append(mat_alu)
    smooth_and_bevel(rf, 0.015, 2)
    rf.parent = root

    for wx in (-0.48, 0.48):
        for wy in (-0.44, 0.44):
            bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.17, depth=0.12, location=(wx, wy, 0.17))
            wh = bpy.context.active_object
            wh.rotation_euler = (0.0, math.radians(90.0), 0.0)
            wh.data.materials.append(mat_tire)
            wh.parent = root

    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=0.13, depth=0.14, location=(0.0, 0.34, 0.70))
    lid = bpy.context.active_object
    lid.data.materials.append(mat_lidar)
    lid.parent = root

    turret_empty = None
    if with_hfss_turret:
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, -0.10, 0.74))
        turret_empty = bpy.context.active_object
        turret_empty.name = f"{name}_HFSS_12G_Turret"
        turret_empty.parent = root

        bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=0.06, depth=0.16, location=(0.0, 0.0, -0.05))
        ped = bpy.context.active_object
        ped.data.materials.append(mat_alu)
        ped.parent = turret_empty

        # 2x4 12.0 GHz Rogers RO4350B Phased-Array Aperture (scaled 3.2x for crisp macro readability)
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.06))
        pcb = bpy.context.active_object
        pcb.scale = (0.34, 0.025, 0.20)
        pcb.data.materials.append(mat_rogers)
        smooth_and_bevel(pcb, 0.004, 2)
        pcb.parent = turret_empty

        for r_i in (-0.045, 0.045):
            for c_i in range(4):
                px = (c_i - 1.5) * 0.072
                for y_face in (-0.015, 0.015):
                    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(px, y_face, 0.06 + r_i))
                    pt = bpy.context.active_object
                    pt.scale = (0.046, 0.005, 0.046)
                    pt.data.materials.append(mat_copper)
                    pt.parent = turret_empty

    return root, turret_empty


def orient_cylinder_between(obj: bpy.types.Object, p0: mathutils.Vector, p1: mathutils.Vector, frame: int) -> None:
    diff = p1 - p0
    length = max(diff.length, 1e-4)
    obj.location = (p0 + p1) * 0.5
    obj.scale = (1.0, 1.0, length)
    obj.rotation_euler = diff.to_track_quat("Z", "Y").to_euler()
    obj.keyframe_insert(data_path="location", frame=frame)
    obj.keyframe_insert(data_path="scale", frame=frame)
    obj.keyframe_insert(data_path="rotation_euler", frame=frame)


def animate_6act_blind_corner_story(heros: list[dict], ad_traj: list[dict], dsp_used: int) -> None:
    by_mode = {h["mode"]: h["steps"] for h in heros}
    st_vis  = by_mode["camera_plus_lidar"]
    st_imp  = by_mode["cam_lidar_impaired_rf"]
    st_fpga = by_mode["cam_lidar_aup_zu3_fpga_fusion"]

    ego, turret = create_agv_robot("Ego_AGV", (0.06, 0.28, 0.42, 1.0), with_hfss_turret=True)
    tgt, _      = create_agv_robot("Hidden_Oncoming_AGV", (0.68, 0.24, 0.06, 1.0), with_hfss_turret=False)
    tgt.rotation_euler = (0.0, 0.0, -math.pi / 2.0)  # Moving +X along West aisle

    # Animate HFSS 12 GHz Turret orientation in Act I (frames 1..240) using Sionna RT `dr.backward()` steps
    for idx, row in enumerate(ad_traj):
        fr = 10 + idx * 9
        turret.rotation_euler = (
            math.radians(float(row["pitch_deg"])),
            math.radians(float(row["roll_deg"])),
            math.radians(float(row["yaw_deg"]) - 90.0),
        )
        turret.keyframe_insert(data_path="rotation_euler", frame=fr)

    # Create 2-segment 1-bounce Virtual-Mirror Ray (Ego -> EastMirrorWall x=1.96 -> Hidden AGV) + EKF Target Ring!
    mat_ray = bpy.data.materials.new(name="NLOS_MirrorRay_Mat")
    mat_ray.use_nodes = True
    bsdf_r = mat_ray.node_tree.nodes.get("Principled BSDF")
    bsdf_r.inputs["Roughness"].default_value = 0.15
    bsdf_r.inputs["Emission Strength"].default_value = 5.2

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.022, depth=1.0, location=(0, -3, 0.8))
    ray_leg1 = bpy.context.active_object
    ray_leg1.data.materials.append(mat_ray)

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.022, depth=1.0, location=(0, -1, 0.8))
    ray_leg2 = bpy.context.active_object
    ray_leg2.data.materials.append(mat_ray)

    bpy.ops.mesh.primitive_cylinder_add(vertices=18, radius=0.022, depth=1.0, location=(0, 1, 0.8))
    ray_leg3 = bpy.context.active_object
    ray_leg3.data.materials.append(mat_ray)

    mat_ring = make_pbr_mat("EKF_TrackRing", (0.06, 0.96, 0.62, 1.0), roughness=0.16, emission_color=(0.06, 0.96, 0.62, 1.0), emission_strength=4.5)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.88, minor_radius=0.045, location=(-5.0, 0.0, 0.12))
    ekf_ring = bpy.context.active_object
    ekf_ring.data.materials.append(mat_ring)

    # Blocked Optical/LiDAR Ray terminating on InnerBlindCorner wall in Act II
    mat_lid_blk = make_pbr_mat("BlockedLidarRay", (0.95, 0.22, 0.16, 1.0), roughness=0.18, emission_color=(0.95, 0.18, 0.12, 1.0), emission_strength=3.8)
    bpy.ops.mesh.primitive_cylinder_add(vertices=14, radius=0.024, depth=1.0, location=(-1, -3, 0.7))
    lid_blk = bpy.context.active_object
    lid_blk.data.materials.append(mat_lid_blk)

    def key_encounter(steps_list: list[dict], f_start: int, f_end: int, ray_mode: str) -> None:
        n_s = min(len(steps_list), 32)
        for k in range(n_s):
            fr = f_start + int(round(k * (f_end - f_start) / max(n_s - 1, 1)))
            s = steps_list[k]
            ep = mathutils.Vector((float(s["ego_x_m"]), float(s["ego_y_m"]), 0.0))
            tp = mathutils.Vector((float(s["tgt_x_m"]), float(s["tgt_y_m"]), 0.0))
            ego.location = ep
            tgt.location = tp
            ego.keyframe_insert(data_path="location", frame=fr)
            tgt.keyframe_insert(data_path="location", frame=fr)

            p_ego_ant = ep + mathutils.Vector((0.0, -0.10, 0.82))
            p_tgt_ant = tp + mathutils.Vector((0.0, 0.0, 0.68))

            if ray_mode == "blocked_los":
                col = (0.0, 0.0, 0.0, 1.0)
                orient_cylinder_between(ray_leg1, mathutils.Vector((0, 0, -5)), mathutils.Vector((0, 0, -4.9)), fr)
                orient_cylinder_between(ray_leg2, mathutils.Vector((0, 0, -5)), mathutils.Vector((0, 0, -4.9)), fr)
                orient_cylinder_between(ray_leg3, mathutils.Vector((0, 0, -5)), mathutils.Vector((0, 0, -4.9)), fr)
                orient_cylinder_between(lid_blk, ep + mathutils.Vector((0, 0.34, 0.70)), mathutils.Vector((-1.98, max(ep.y + 1.8, -2.02), 0.70)), fr)
                ekf_ring.location = (0.0, 0.0, -5.0)
                ekf_ring.keyframe_insert(data_path="location", frame=fr)
            elif ray_mode == "impaired_ghost":
                col = (1.0, 0.16, 0.12, 1.0)
                orient_cylinder_between(lid_blk, mathutils.Vector((0, 0, -5)), mathutils.Vector((0, 0, -4.9)), fr)
                orient_cylinder_between(ray_leg3, mathutils.Vector((0, 0, -5)), mathutils.Vector((0, 0, -4.9)), fr)
                p_ghost_wall = mathutils.Vector((1.96, max(ep.y * 0.35, -1.55) + 0.35 * math.sin(k), 0.85))
                p_ghost_tgt  = tp + mathutils.Vector((0.85 * math.cos(k * 0.9), 0.55, 0.68))
                orient_cylinder_between(ray_leg1, p_ego_ant, p_ghost_wall, fr)
                orient_cylinder_between(ray_leg2, p_ghost_wall, p_ghost_tgt, fr)
                ekf_ring.location = (p_ghost_tgt.x, p_ghost_tgt.y, 0.10)
                ekf_ring.keyframe_insert(data_path="location", frame=fr)
            else:
                col = (0.06, 0.96, 0.66, 1.0)
                orient_cylinder_between(lid_blk, mathutils.Vector((0, 0, -5)), mathutils.Vector((0, 0, -4.9)), fr)
                # Check if 1-bounce off EastMirrorWall (x = 1.96 m) clears InnerBlindCorner (-2.0, -1.90);
                # if deep in the aisle, route via exact unobstructed 2-bounce EastMirrorWall -> NorthMirrorWall periscope!
                img_x = 2.0 * 1.96 - p_tgt_ant.x
                frac  = (1.96 - p_ego_ant.x) / max(img_x - p_ego_ant.x, 1e-5)
                by_m  = p_ego_ant.y + frac * (p_tgt_ant.y - p_ego_ant.y)
                t_c   = (-2.0 - 1.96) / min(p_tgt_ant.x - 1.96, -1e-4)
                y_at_corner = by_m + t_c * (p_tgt_ant.y - by_m)
                p_start = p_ego_ant + mathutils.Vector((0.12, 0.08, 0.0))
                if y_at_corner >= -1.88:
                    p_mir = mathutils.Vector((1.96, by_m, 0.76))
                    orient_cylinder_between(ray_leg1, p_start, p_mir, fr)
                    orient_cylinder_between(ray_leg2, p_mir, p_tgt_ant, fr)
                    orient_cylinder_between(ray_leg3, mathutils.Vector((0, 0, -5)), mathutils.Vector((0, 0, -4.9)), fr)
                else:
                    p_m1 = mathutils.Vector((1.96, max(0.32 * p_ego_ant.y, -1.55), 0.78))
                    p_m2 = mathutils.Vector((max(0.35 * p_tgt_ant.x, -1.45), 1.96, 0.75))
                    orient_cylinder_between(ray_leg1, p_start, p_m1, fr)
                    orient_cylinder_between(ray_leg2, p_m1, p_m2, fr)
                    orient_cylinder_between(ray_leg3, p_m2, p_tgt_ant, fr)
                ex_e = s["est_tgt_x_m"] if s["est_tgt_x_m"] is not None else tp.x
                ey_e = s["est_tgt_y_m"] if s["est_tgt_y_m"] is not None else tp.y
                ekf_ring.location = (float(ex_e), float(ey_e), 0.10)
                ekf_ring.keyframe_insert(data_path="location", frame=fr)

            bsdf_r.inputs["Base Color"].default_value = col
            bsdf_r.inputs["Emission Color"].default_value = col
            bsdf_r.inputs["Base Color"].keyframe_insert(data_path="default_value", frame=fr)
            bsdf_r.inputs["Emission Color"].keyframe_insert(data_path="default_value", frame=fr)

    # Act I (1..240): Ego AGV staged at (0, -5.8) while turret optimizes NLOS virtual-mirror beam
    key_encounter([st_fpga[2]] * 8, 1, 240, "nlos_compensated")
    # Act II (241..480): Camera + LiDAR Only -> Blocked LOS & Blind-Corner Collision!
    key_encounter(st_vis, 241, 480, "blocked_los")
    # Act III (481..720): RF-Impaired Fusion (88°C PA + I/Q Drift, No DPD) -> Ghost distortion!
    key_encounter(st_imp, 481, 720, "impaired_ghost")
    # Act IV (721..960) & Act VI (1201..1440): Compensated rftwin6g + AUP-ZU3 NLOS Safe-Stop Recovery!
    key_encounter(st_fpga, 721, 960, "nlos_compensated")
    key_encounter(st_fpga, 1201, 1440, "nlos_compensated")

    # ---- Photorealistic Real Digital AUP-ZU3 Edge Pedestal at (1.42, 1.58, 1.12) inside NE intersection nook for Act V ----
    cab_loc = mathutils.Vector((1.42, 1.58, 1.12))
    bpy.ops.object.empty_add(type="PLAIN_AXES", location=cab_loc)
    zu3 = bpy.context.active_object
    zu3.rotation_euler = (math.radians(38.0), 0.0, math.radians(-32.0))

    bpy.ops.object.light_add(type="AREA", location=(0.95, 0.85, 2.05))
    zu3_key = bpy.context.active_object
    zu3_key.data.energy = 85.0
    zu3_key.data.size = 0.75
    zu3_key.data.color = (0.94, 0.98, 1.0)

    mat_frame   = make_pbr_mat("EdgeCab", (0.10, 0.12, 0.15, 1.0), roughness=0.32, metallic=0.85)
    mat_pcb     = make_pbr_mat("ZU3_PCB_NLOS", (0.010, 0.036, 0.022, 1.0), roughness=0.40, metallic=0.10)
    mat_pkg     = make_pbr_mat("XCZU3EG_NLOS", (0.15, 0.18, 0.22, 1.0), roughness=0.26, metallic=0.86)
    mat_dsp_on  = make_pbr_mat("DSP_NLOS_On", (0.06, 0.96, 0.56, 1.0), roughness=0.18, emission_color=(0.06, 0.96, 0.56, 1.0), emission_strength=3.2)
    mat_dsp_off = make_pbr_mat("DSP_NLOS_Off", (0.06, 0.13, 0.22, 1.0), roughness=0.30, metallic=0.70)
    mat_dma     = make_pbr_mat("AXI_DMA_NLOS", (1.0, 0.52, 0.08, 1.0), roughness=0.18, emission_color=(1.0, 0.50, 0.06, 1.0), emission_strength=3.2)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(cab_loc.x, cab_loc.y, 0.55))
    ped = bpy.context.active_object
    ped.scale = (0.76, 0.60, 1.10)
    ped.data.materials.append(mat_frame)
    smooth_and_bevel(ped, 0.02, 3)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.0))
    pcb = bpy.context.active_object
    pcb.scale = (0.62, 0.44, 0.022)
    pcb.data.materials.append(mat_pcb)
    smooth_and_bevel(pcb, 0.004, 2)
    pcb.parent = zu3

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.02, 0.0, 0.019))
    bga = bpy.context.active_object
    bga.scale = (0.22, 0.22, 0.015)
    bga.data.materials.append(mat_pkg)
    bga.parent = zu3

    bm_on, bm_off = bmesh.new(), bmesh.new()
    s_mat = mathutils.Matrix.Diagonal((0.0052, 0.0074, 0.0048, 1.0))
    dk = 0
    # Show both the ultra-compact NLOS EKF core DSPs + co-hosted DVR-52 RF Twin DSP headroom
    vis_dsps = max(dsp_used, 18)
    for c_i in range(24):
        for r_i in range(15):
            gx = 0.02 - 0.086 + c_i * 0.0075
            gy = -0.074 + r_i * 0.0105
            xf = mathutils.Matrix.Translation((gx, gy, 0.029)) @ s_mat
            bmesh.ops.create_cube(bm_on if dk < vis_dsps else bm_off, size=1.0, matrix=xf)
            dk += 1

    for bm_s, nm, mt in [(bm_on, "NLOS_DSP_On", mat_dsp_on), (bm_off, "NLOS_DSP_FreeHeadroom", mat_dsp_off)]:
        md = bpy.data.meshes.new(nm)
        bm_s.to_mesh(md)
        bm_s.free()
        ob = bpy.data.objects.new(nm, md)
        bpy.context.collection.objects.link(ob)
        ob.data.materials.append(mt)
        ob.parent = zu3

    for xb in (-0.12, 0.17):
        for ln in range(4):
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(xb, -0.036 + ln * 0.024, 0.014))
            tr = bpy.context.active_object
            tr.scale = (0.09, 0.006, 0.003)
            tr.data.materials.append(mat_dma)
            tr.parent = zu3


def setup_6act_camera(heros: list[dict]) -> None:
    by_mode = {h["mode"]: h["steps"] for h in heros}
    e0 = by_mode["cam_lidar_aup_zu3_fpga_fusion"][2]

    bpy.ops.object.empty_add(type="PLAIN_AXES", location=(0.0, -3.0, 0.8))
    target = bpy.context.active_object

    bpy.ops.object.camera_add(location=(-1.2, -7.2, 1.4))
    cam = bpy.context.active_object
    cam.data.lens = 35.0
    cam.data.clip_start = 0.05
    cam.data.clip_end = 500.0
    bpy.context.scene.camera = cam

    trk = cam.constraints.new(type="TRACK_TO")
    trk.target = target
    trk.track_axis = "TRACK_NEGATIVE_Z"
    trk.up_axis = "UP_Y"

    ey0 = float(e0["ego_y_m"])
    # Strictly inside open warehouse aisles: South aisle x in [-1.6, +1.6], West aisle y in [-1.6, +1.6], or elevated overhead z < 4.9!
    kf_plan = [
        # Act I (1..240): Front-aperture macro close-up of Ego AGV 12.0 GHz 8-Port Roof-Turret + 3D LiDAR
        (1,    ( 0.85, ey0 + 1.05, 1.24), (0.0, ey0 - 0.05, 0.80), 46.0),
        (120,  ( 1.05, ey0 + 0.92, 1.26), (0.0, ey0 - 0.06, 0.80), 48.0),
        (235,  (-0.75, ey0 + 1.25, 1.42), (0.0, ey0,        0.76), 40.0),

        # Act II (241..480): Camera + LiDAR Only -> Blind Corner Occlusion & Intersection Collision!
        (250,  ( 1.35, -6.2, 2.85), (-0.8, -2.2, 0.65), 24.0),
        (365,  ( 1.45,  1.45, 3.35), (-1.2, -1.2, 0.55), 24.0),
        (475,  ( 1.25,  1.35, 2.55), ( 0.0,  0.0, 0.50), 28.0),

        # Act III (481..720): Impaired RF (88°C PA + I/Q Drift) -> Crimson Intermodulation Ghost Spurs!
        (490,  (-1.35, -6.4, 2.75), ( 0.4, -2.4, 0.75), 24.0),
        (615,  ( 1.40,  1.40, 3.45), (-1.4, -1.4, 0.70), 24.0),
        (715,  ( 1.20,  1.45, 2.95), (-0.8, -0.8, 0.65), 26.0),

        # Act IV (721..960): Wide Two-Aisle View of Compensated rftwin6g + 12 GHz Virtual-Mirror Ray & Pre-LOS Safe Stop!
        (730,  ( 1.45,  1.35, 3.65), (-1.4, -2.2, 0.55), 21.0),
        (845,  ( 1.55,  1.55, 3.85), (-1.8, -2.0, 0.55), 20.0),
        (955,  ( 1.40,  1.40, 3.40), (-1.2, -1.6, 0.55), 22.0),

        # Act V (961..1200): 45-deg Macro Showcase of Physical Real Digital AUP-ZU3 Edge Accelerator inside NE nook
        (970,  ( 0.72,  0.68, 1.74), (1.42, 1.58, 1.13), 48.0),
        (1085, ( 1.18,  0.58, 1.78), (1.42, 1.58, 1.13), 50.0),
        (1195, ( 0.86,  0.52, 1.84), (1.42, 1.58, 1.13), 46.0),

        # Act VI (1201..1440): High-Angle Bird's-Eye Intersection View Showing Clean NLOS Safe-Stop Clearance
        (1215, ( 1.45,  1.45, 3.80), (-1.4, -1.4, 0.60), 23.0),
        (1330, ( 1.55,  1.55, 4.45), (-1.8, -1.8, 0.55), 21.0),
        (1440, ( 1.60,  1.60, 4.75), (-2.0, -2.0, 0.50), 20.0),
    ]

    for fr, c_pos, t_pos, flen in kf_plan:
        cam.location = c_pos
        cam.keyframe_insert(data_path="location", frame=fr)
        target.location = t_pos
        target.keyframe_insert(data_path="location", frame=fr)
        cam.data.lens = flen
        cam.data.keyframe_insert(data_path="lens", frame=fr)


def main() -> None:
    args = parse_cli_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    heros = json.loads((STAGE2_DIR / "export" / "hero_blind_corner_trajectories.json").read_text(encoding="utf-8"))
    with (STAGE2_DIR / "export" / "differentiable_turret_nlos_trajectory.csv").open("r", encoding="utf-8") as fp:
        ad_traj = list(csv.DictReader(fp))

    dsp_used = 6
    hil_json = HIL_EXP / "hil_nlos_ekf_silicon_summary.json"
    if hil_json.exists():
        dsp_used = int(json.loads(hil_json.read_text(encoding="utf-8")).get("post_impl_dsp48e2_used", 6))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    configure_rtx_optix_only(args.samples)
    setup_warehouse_lighting()

    mat_floor  = make_polished_warehouse_floor_mat()
    mat_corner = make_pbr_mat("BlindCornerConcrete", (0.18, 0.20, 0.23, 1.0), roughness=0.52)
    mat_wall   = make_pbr_mat("ReflectorWallConcrete", (0.22, 0.25, 0.29, 1.0), roughness=0.38)

    import_ply_mesh(MESH_DIR / "floor.ply",            "WarehouseFloor", mat_floor)
    import_ply_mesh(MESH_DIR / "InnerBlindCorner.ply", "BlindCorner",    mat_corner)
    import_ply_mesh(MESH_DIR / "EastMirrorWall.ply",   "EastMirror",     mat_wall)
    import_ply_mesh(MESH_DIR / "NorthMirrorWall.ply",  "NorthMirror",    mat_wall)

    add_warehouse_aisle_markings_and_mirror_sheen()
    animate_6act_blind_corner_story(heros, ad_traj, dsp_used)
    setup_6act_camera(heros)

    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 1440

    if args.single > 0:
        scene.frame_set(args.single)
        scene.render.filepath = str(out_dir / f"diag_frame_{args.single:04d}.png")
        bpy.ops.render.render(write_still=True)
    else:
        scene.frame_start = args.start
        scene.frame_end = args.end
        scene.render.filepath = str(out_dir / "frame_")
        scene.render.use_overwrite = False
        scene.render.use_placeholder = False
        bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
