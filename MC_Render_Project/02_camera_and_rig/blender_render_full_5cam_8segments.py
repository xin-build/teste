import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import bmesh
import bpy
import mathutils
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_DIR = SCRIPT_DIR.parent
ROOT_DIR = PROJ_DIR.parent

BLEND_PATH = SCRIPT_DIR / "Greenfield_Downtown_Expanded.blend"
OBJ_PATH = PROJ_DIR / "01_inputs" / "saves_and_schems" / "Greenfield_Downtown_Expanded_Textured.obj"
META_OBJ_PATH = PROJ_DIR / "01_inputs" / "saves_and_schems" / "Greenfield_Downtown_Expanded_Textured.meta.json"
DEFAULT_FRAMES_DIR = ROOT_DIR / "_cache" / "blender_full_frames"


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Render Expanded Greenfield across 14 Shots / 8 Segments (2,360 frames @ 60fps)")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_FRAMES_DIR))
    parser.add_argument("--img-format", type=str, default="PNG", choices=["PNG", "TARGA_RAW"])
    parser.add_argument("--samples", type=int, default=2)
    parser.add_argument("--use-cycles-optix", action="store_true")
    parser.add_argument("--optix-samples", type=int, default=64)
    parser.add_argument("--use-native-mb", action="store_true", help="Enable Blender native motion blur (always ON for OptiX, optional locally)")
    parser.add_argument("--keyframes-only", action="store_true", help="Render only representative keyframes per shot for fast visual QA")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--obj-name", type=str, default="", help="Optional alternate OBJ filename (e.g. colab_max)")
    return parser.parse_args(argv)


# Total = 2,360 frames (0..2359 @ 60.00 FPS = 39.333s, synced 1:1 with AE reference & 48kHz audio!)
# Every camera supports Catmull-Rom waypoints: [(u, cam_mc, tgt_mc, roll_deg, lens_mm), ...]
SHOT_SPECS = [
    # Shot 01 (0..244): Rapid low-to-skyline whip-rise down Downtown Glass Avenue (NO blocking monolith!)
    # Dusk->Night wipe at f=86..108 with sharp focal punch (20mm -> 30mm -> 21mm), pullout dive at end!
    {"id": 1, "seg": 1, "f0": 0, "nf": 245, "env": "twilight",
     "waypoints": [
         (0.00, (176.0,  83.0, -566.0), (154.0, 122.0, -420.0), -30.0, 17.5),
         (0.16, (175.0,  90.0, -550.0), (144.0, 128.0, -420.0),  -8.0, 20.5),
         (0.40, (174.5,  97.0, -526.0), (144.0, 127.0, -420.0),  -3.0, 29.5),
         (0.54, (174.0, 102.0, -514.0), (144.0, 126.0, -420.0),   2.0, 21.0),
         (0.84, (174.0, 112.0, -496.0), (144.0, 124.0, -420.0),   4.0, 22.0),
         (1.00, (176.0, 152.0, -552.0), (144.0, 165.0, -410.0),  -6.0, 17.5),
     ],
     "beats": [16, 48, 88, 112, 165, 220]},

    # Shot 02 (245..345): Dark Starfield Bokeh Interlude (ONE / I PUT YOU / FIRST)
    {"id": 2, "seg": 1, "f0": 245, "nf": 101, "env": "starfield",
     "cam0": (176.0, 155.0, -555.0), "cam1": (176.0, 235.0, -610.0),
     "tgt0": (144.0, 175.0, -410.0), "tgt1": (144.0, 260.0, -410.0),
     "roll0": -6.0, "roll1": 4.0, "lens0": 22.0, "lens1": 19.0, "beats": [26, 62]},

    # Shot 03 (346..469): Tight Glass Tower Dive + Chromatic Glitch (TWO / OF EVERYTHING / YOU DESERVE -> White Flash)
    {"id": 3, "seg": 2, "f0": 346, "nf": 124, "env": "cyber_night",
     "waypoints": [
         (0.00, (174.0, 108.0, -502.0), (118.0, 132.0, -412.0), -10.0, 18.0),
         (0.55, (164.0, 118.0, -472.0), (114.0, 134.0, -405.0),  -1.0, 22.5),
         (1.00, (152.0, 128.0, -440.0), (108.0, 136.0, -396.0),   8.0, 28.0),
     ],
     "beats": [14, 52, 92, 116]},

    # Shot 04 (470..573): Golden Sunset Skyline -> Fast Whip-Pan across Illuminated Facade (THREE / WISHES / PLEASE)
    {"id": 4, "seg": 2, "f0": 470, "nf": 104, "env": "golden_dusk",
     "waypoints": [
         (0.00, (232.0, 134.0, -556.0), (142.0, 122.0, -420.0),   4.0, 20.5),
         (0.65, (214.0, 126.0, -522.0), (138.0, 120.0, -418.0),   0.0, 22.5),
         (1.00, (194.0, 118.0, -482.0), (164.0, 116.0, -418.0), -10.0, 27.5),
     ],
     "beats": [12, 46, 84]},

    # Shot 05 (574..729): High-Speed Neon Glass Boulevard Canyon (GET YOU / DIAMONDS / RUB YOUR FEET)
    {"id": 5, "seg": 3, "f0": 574, "nf": 156, "env": "cyber_night",
     "waypoints": [
         (0.00, (175.0,  90.0, -522.0), (175.0, 108.0, -370.0),  -5.0, 17.0),
         (0.35, (175.0,  95.0, -492.0), (175.0, 110.0, -350.0),   0.0, 21.5),
         (1.00, (175.0, 101.0, -458.0), (175.0, 112.0, -320.0),   6.0, 18.5),
     ],
     "beats": [14, 48, 98, 144]},

    # Shot 06 (730..981): 360° Barrel-Roll Glass Skyscraper Tunnel (DON'T NEED NO / SPECIAL / OCCASION / GIRL I / CELEBRATE IT)
    {"id": 6, "seg": 3, "f0": 730, "nf": 252, "env": "cyber_night",
     "waypoints": [
         (0.00, (175.0, 101.0, -458.0), (175.0, 112.0, -320.0),   6.0, 18.5),
         (0.28, (175.0, 106.0, -426.0), (175.0, 112.0, -295.0),  88.0, 22.0),
         (0.56, (175.0, 111.0, -392.0), (175.0, 114.0, -270.0), 178.0, 17.5),
         (0.80, (175.0, 116.0, -360.0), (175.0, 116.0, -245.0), 266.0, 23.0),
         (1.00, (175.0, 120.0, -335.0), (175.0, 120.0, -225.0), 344.0, 19.5),
     ],
     "beats": [24, 68, 124, 172, 218]},

    # Shot 07 (982..1175): Canyon Pullout Roll Completion & Golden Flash Climax (SO / GO / AHEAD AND / MAKE IT / YOUR)
    {"id": 7, "seg": 4, "f0": 982, "nf": 194, "env": "dusk_gold",
     "waypoints": [
         (0.00, (175.0, 120.0, -335.0), (175.0, 120.0, -225.0), 344.0, 19.5),
         (0.45, (175.0, 134.0, -292.0), (175.0, 120.0, -195.0), 360.0, 22.0),
         (1.00, (175.0, 154.0, -245.0), (175.0, 118.0, -165.0), 366.0, 27.5),
     ],
     "beats": [18, 46, 86, 136]},

    # Shot 08 (1176..1415): Chorus Drop Golden Godray Grand Avenue Skyline (CHECKLIST / 1 2 3 / YOU CAN / TELL ME / WHAT YOU NEED / BABY)
    {"id": 8, "seg": 5, "f0": 1176, "nf": 240, "env": "chorus_godrays",
     "waypoints": [
         (0.00, (176.0, 148.0, -630.0), (156.0, 134.0, -415.0),  -4.0, 19.5),
         (0.50, (174.0, 141.0, -545.0), (152.0, 132.0, -395.0),   0.0, 24.5),
         (1.00, (169.0, 134.0, -460.0), (146.0, 130.0, -370.0),   4.0, 28.0),
     ],
     "beats": [24, 62, 102, 150, 196]},

    # Shot 09 (1416..1547): Cozy Sunset HarborTown Tilt-Shift (CHECK THIS / A B C) -> Water Plunge (YOU)
    {"id": 9, "seg": 6, "f0": 1416, "nf": 132, "env": "winter_sunset",
     "waypoints": [
         (0.00, (494.0, 126.0, -474.0), (578.0,  78.0, -365.0),   5.0, 26.0),
         (0.32, (476.0, 142.0, -552.0), (492.0,  76.0, -445.0),   1.0, 23.0),
         (0.56, (424.0, 149.0, -605.0), (392.0,  70.0, -685.0),  -1.0, 22.0),
         (0.78, (392.0, 108.0, -662.0), (362.0,  62.0, -772.0),  -3.0, 20.0),
         (1.00, (366.0,  71.0, -736.0), (328.0,  58.0, -812.0),  -6.0, 17.5),
     ],
     "beats": [16, 62, 108]},

    # Shot 10A (1548..1585): OPEN UNDERWATER SEA-LANTERN CANAL + 525Hz Low-Pass Audio (YOU MAKE IT)
    {"id": 10, "seg": 6, "f0": 1548, "nf": 38, "env": "underwater",
     "cam0": (120.0, 54.0, -908.0), "cam1": (128.0, 55.2, -855.0),
     "tgt0": (132.0, 56.5, -790.0), "tgt1": (138.0, 57.5, -755.0),
     "roll0": -3.0, "roll1": 2.0, "lens0": 17.5, "lens1": 20.5, "beats": [8, 26]},

    # Shot 10B (1586..1708): Glossy Wet Night Waterfront Emerge (LOOK / LOOK SO EASY / ON THE / GUEST LIST)
    {"id": 11, "seg": 7, "f0": 1586, "nf": 123, "env": "wet_night",
     "waypoints": [
         (0.00, (236.0,  84.0, -868.0), (156.0, 114.0, -560.0),   5.0, 19.0),
         (0.50, (218.0,  89.0, -818.0), (156.0, 116.0, -550.0),   0.0, 23.5),
         (1.00, (198.0,  92.0, -768.0), (160.0, 116.0, -540.0),  -3.0, 21.0),
     ],
     "beats": [10, 32, 62, 92]},

    # Shot 11 (1709..1925): North Bay Grand Suspension Bridge Night-to-Day Wipe + Upper Overhead Truss!
    {"id": 12, "seg": 7, "f0": 1709, "nf": 217, "env": "night_to_day",
     "waypoints": [
         (0.00, (182.0,  89.5, -942.0), (179.0,  96.0, -680.0),  -2.0, 20.0),
         (0.32, (181.5,  89.0, -895.0), (179.0,  95.0, -650.0),   0.0, 23.5),
         (0.66, (181.0,  89.0, -842.0), (178.5,  94.5, -610.0),   2.0, 21.5),
         (1.00, (180.5,  91.0, -774.0), (176.5,  96.0, -560.0),   0.0, 24.5),
     ],
     "beats": [18, 66, 128, 178]},

    # Shot 12 (1926..2125): Evening Neon Skyline + Luminous Cyan/Magenta Sky Voxel Constellation + Fireworks
    {"id": 13, "seg": 8, "f0": 1926, "nf": 200, "env": "dusk_night",
     "waypoints": [
         (0.00, (242.0, 118.0, -826.0), (156.0, 132.0, -500.0),   2.0, 20.5),
         (0.60, (268.0, 128.0, -862.0), (152.0, 138.0, -490.0),   0.0, 22.5),
         (1.00, (295.0, 142.0, -895.0), (148.0, 146.0, -480.0),  -2.0, 25.5),
     ],
     "beats": [12, 68, 124, 180]},

    # Shot 13 (2126..2359): Serene Cinema Fade to Pure Black CHECKLIST Outro
    {"id": 14, "seg": 8, "f0": 2126, "nf": 234, "env": "black_outro",
     "cam0": (295.0, 142.0, -895.0), "cam1": (315.0, 152.0, -915.0),
     "tgt0": (148.0, 146.0, -480.0), "tgt1": (148.0, 146.0, -480.0),
     "roll0": -2.0, "roll1": 0.0, "lens0": 25.5, "lens1": 26.5, "beats": []},
]


def ease_smooth(u):
    return u * u * (3.0 - 2.0 * u)


def eval_catmull_rom(pts, u):
    n = len(pts)
    if n == 1:
        return pts[0][1]
    u = max(0.0, min(1.0, float(u)))
    idx = 0
    for i in range(n - 1):
        if u <= pts[i + 1][0]:
            idx = i
            break
    else:
        idx = n - 2
    u0, u1 = pts[idx][0], pts[idx + 1][0]
    t = (u - u0) / max(1e-9, u1 - u0)
    p1 = pts[idx][1]
    p2 = pts[idx + 1][1]
    p0 = pts[idx - 1][1] if idx > 0 else p1 - (p2 - p1)
    p3 = pts[idx + 2][1] if idx + 2 < n else p2 + (p2 - p1)
    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


def speed_curve_integrator(n_frames, beats, base_v=0.22, peak_v=1.85, sigma=2.8):
    f_arr = np.arange(n_frames, dtype=np.float64)
    v = np.full(n_frames, base_v, dtype=np.float64)
    for bf in beats:
        v += peak_v * np.exp(-0.5 * ((f_arr - bf) / sigma) ** 2)
    s = np.cumsum(v)
    return (s - s[0]) / max(1e-9, s[-1] - s[0])


def bl_look_euler(cam_pos, target_pos, roll_deg=0.0):
    forward = (target_pos - cam_pos).normalized()
    q_track = forward.to_track_quat("-Z", "Y")
    q_roll = mathutils.Quaternion((0.0, 0.0, 1.0), math.radians(roll_deg))
    return (q_track @ q_roll).to_euler()


def build_vfx_scene_props(WCX, Y_MIN, WCZ):
    """Remove any legacy monolith boxes & build luminous 2-tone Shot 12 Sky Voxel Constellation + Shot 11 Overhead Truss."""
    for old_name in (
        "Shot01_Hero_Jumbotron_Stage",
        "Shot01_Stage_CyanTrim",
        "Shot01_Stage_PurpleTrim",
        "Shot12_Sky_VoxelRibbon",
        "Shot12_Sky_VoxelCyan",
        "Shot12_Sky_VoxelMagenta",
        "Shot11_Bridge_OverheadGantry",
    ):
        if old_name in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[old_name], do_unlink=True)

    def make_emissive_mat(name, rgba, strength):
        mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        nodes.clear()
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Base Color"].default_value = rgba
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = strength
        out = nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    mat_cyan = make_emissive_mat("VfxCyanVoxelMat", (0.10, 0.78, 1.0, 1.0), 16.0)
    mat_mag = make_emissive_mat("VfxMagentaVoxelMat", (0.86, 0.24, 1.0, 1.0), 15.0)

    def mc2b(wx, wy, wz):
        return (wx - WCX, wz - WCZ, wy - Y_MIN)

    def add_box(bm, wx0, wy0, wz0, wx1, wy1, wz1):
        p0 = mc2b(wx0, wy0, wz0)
        p1 = mc2b(wx1, wy1, wz1)
        cx, cy, cz = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5, (p0[2] + p1[2]) * 0.5
        sx, sy, sz = max(0.05, abs(p1[0] - p0[0])), max(0.05, abs(p1[1] - p0[1])), max(0.05, abs(p1[2] - p0[2]))
        mat_t = mathutils.Matrix.Translation((cx, cy, cz)) @ mathutils.Matrix.Diagonal((sx, sy, sz, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=mat_t)

    # Grand Sweeping Cyan + Magenta Sky Voxel Wing/Ribbon Constellation above Downtown Skyline for Shot 12!
    bm_c = bmesh.new()
    bm_m = bmesh.new()
    np.random.seed(202412)
    for k in range(900):
        u = k / 899.0
        # Graceful multi-strand celestial particle wing framed cleanly inside upper skyline sky (WY=154..192)!
        spread = 8.5 + 5.5 * math.sin(u * math.pi)
        wx = 74.0 + 164.0 * u + np.random.uniform(-spread, spread)
        wy = 162.0 + 16.0 * math.sin(u * math.pi * 1.2) + 6.0 * math.cos(u * math.pi * 2.5) + np.random.uniform(-5.0, 5.0)
        wz = -528.0 + 34.0 * math.sin(u * math.pi * 1.6) + np.random.uniform(-9.0, 9.0)
        sz = 0.70 if k % 5 == 0 else 0.42
        if (k % 3 == 0) or (u > 0.55 and k % 2 == 0):
            add_box(bm_m, wx - sz, wy - sz, wz - sz, wx + sz, wy + sz, wz + sz)
        else:
            add_box(bm_c, wx - sz, wy - sz, wz - sz, wx + sz, wy + sz, wz + sz)

    m_c = bpy.data.meshes.new("Shot12_Sky_VoxelCyan")
    bm_c.to_mesh(m_c); bm_c.free()
    o_c = bpy.data.objects.new("Shot12_Sky_VoxelCyan", m_c)
    o_c.data.materials.append(mat_cyan)
    bpy.context.collection.objects.link(o_c)

    m_m = bpy.data.meshes.new("Shot12_Sky_VoxelMagenta")
    bm_m.to_mesh(m_m); bm_m.free()
    o_m = bpy.data.objects.new("Shot12_Sky_VoxelMagenta", m_m)
    o_m.data.materials.append(mat_mag)
    bpy.context.collection.objects.link(o_m)

    # Sleek Dark Steel Overhead Lattice Truss Arches crowning top of North Bay Bridge (Shot 11 overhead parallax!)
    mat_dark = bpy.data.materials.get("StageObsidianMat") or bpy.data.materials.new("StageObsidianMat")
    mat_dark.use_nodes = True
    bsdf_d = next((n for n in mat_dark.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf_d:
        bsdf_d.inputs["Base Color"].default_value = (0.025, 0.032, 0.048, 1.0)
        bsdf_d.inputs["Roughness"].default_value = 0.28

    bm_g = bmesh.new()
    for gz in (-810.0, -764.0):
        # Upper sleek overhang truss crowning top frame without blocking road deck/skyline
        add_box(bm_g, 158.0, 102.0, gz - 0.8, 202.0, 103.0, gz + 0.8)
        add_box(bm_g, 158.0, 105.0, gz - 0.8, 202.0, 106.0, gz + 0.8)
        add_box(bm_g, 158.5, 81.0, gz - 0.7, 160.2, 106.0, gz + 0.7)
        add_box(bm_g, 200.0, 81.0, gz - 0.7, 201.7, 106.0, gz + 0.7)
        for tx in (165.0, 173.0, 181.0, 189.0, 195.0):
            add_box(bm_g, tx - 0.4, 102.0, gz - 0.6, tx + 0.4, 105.6, gz + 0.6)
    m_g = bpy.data.meshes.new("Shot11_Bridge_OverheadGantry")
    bm_g.to_mesh(m_g); bm_g.free()
    o_g = bpy.data.objects.new("Shot11_Bridge_OverheadGantry", m_g)
    o_g.data.materials.append(mat_dark)
    bpy.context.collection.objects.link(o_g)

    return {"shot01_glass_canyon": True}


def upgrade_scene_materials_pbr(use_optix):
    tex_dir = PROJ_DIR / "01_inputs" / "mc_pixel_textures"

    def _ensure_emit_tex(nodes, links, bsdf, tex_filename, strength):
        if "Emission Color" in bsdf.inputs and not bsdf.inputs["Emission Color"].is_linked:
            tex_path = tex_dir / tex_filename
            if tex_path.exists():
                img = bpy.data.images.get(tex_filename) or bpy.data.images.load(str(tex_path), check_existing=True)
                tex = nodes.new("ShaderNodeTexImage")
                tex.image = img
                tex.interpolation = "Closest"
                tex.location = (-360, -240)
                links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = float(strength)

    for mat in bpy.data.materials:
        mat.use_backface_culling = False
        if not mat.use_nodes or not mat.node_tree:
            continue
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        bsdf = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        for n in nodes:
            if n.type == "TEX_IMAGE":
                n.interpolation = "Closest"
        if not bsdf:
            continue
        mn = mat.name.upper()
        if "MAT_WATER" in mn:
            bsdf.inputs["Roughness"].default_value = 0.04
            bsdf.inputs["IOR"].default_value = 1.333
            if "Transmission Weight" in bsdf.inputs:
                bsdf.inputs["Transmission Weight"].default_value = 0.78 if use_optix else 0.0
            if "Alpha" in bsdf.inputs:
                bsdf.inputs["Alpha"].default_value = 0.72 if use_optix else 0.52
        elif "MAT_CYBER_STEEL" in mn:
            bsdf.inputs["Metallic"].default_value = 0.45
            bsdf.inputs["Roughness"].default_value = 0.22
        elif "MAT_DARK_ASPHALT_STEEL" in mn:
            bsdf.inputs["Roughness"].default_value = 0.24
        elif "MAT_DARK_GLASS" in mn:
            bsdf.inputs["Metallic"].default_value = 0.35
            bsdf.inputs["Roughness"].default_value = 0.05
            _ensure_emit_tex(nodes, links, bsdf, "MAT_DARK_GLASS_EMIT.png", 3.2)
        elif "MAT_GLASS_FACADE" in mn:
            bsdf.inputs["Metallic"].default_value = 0.25
            bsdf.inputs["Roughness"].default_value = 0.06
            _ensure_emit_tex(nodes, links, bsdf, "MAT_GLASS_FACADE_EMIT.png", 3.2)
        elif "MAT_NEON_STAINED_GLASS" in mn:
            bsdf.inputs["Roughness"].default_value = 0.08
            _ensure_emit_tex(nodes, links, bsdf, "MAT_NEON_STAINED_GLASS.png", 1.6)
        elif "MAT_EMISSIVE_CYAN" in mn:
            _ensure_emit_tex(nodes, links, bsdf, "MAT_EMISSIVE_CYAN.png", 14.0)
        elif "MAT_EMISSIVE_WARM" in mn:
            _ensure_emit_tex(nodes, links, bsdf, "MAT_EMISSIVE_WARM.png", 12.0)
        elif "MAT_EMISSIVE_LIGHT" in mn:
            _ensure_emit_tex(nodes, links, bsdf, "MAT_EMISSIVE_LIGHT.png", 12.0)


def setup_world_and_lighting(scene, use_optix):
    world = scene.world or bpy.data.worlds.new("ChecklistShaderWorld")
    scene.world = world
    world.use_nodes = True
    wnodes = world.node_tree.nodes
    wlinks = world.node_tree.links
    wnodes.clear()

    bg = wnodes.new("ShaderNodeBackground")
    bg.name = "EnvBG"
    bg.inputs["Color"].default_value = (0.04, 0.07, 0.14, 1.0)
    bg.inputs["Strength"].default_value = 1.05
    wo = wnodes.new("ShaderNodeOutputWorld")
    wlinks.new(bg.outputs["Background"], wo.inputs["Surface"])

    if use_optix:
        pv = wnodes.new("ShaderNodeVolumePrincipled")
        pv.name = "EnvVol"
        pv.inputs["Color"].default_value = (0.72, 0.84, 1.0, 1.0)
        pv.inputs["Density"].default_value = 0.0028
        pv.inputs["Anisotropy"].default_value = 0.65
        wlinks.new(pv.outputs["Volume"], wo.inputs["Volume"])
    else:
        pv = None

    world.mist_settings.start = 4.0
    world.mist_settings.depth = 450.0
    world.mist_settings.falloff = "LINEAR"

    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)
    bpy.ops.object.light_add(type="SUN", location=(0.0, 0.0, 260.0))
    sun = bpy.context.active_object
    sun.name = "Checklist_Sun"
    sun.data.energy = 2.6
    return bg, pv, sun


def main():
    args = parse_args()
    frames_dir = Path(args.out_dir)
    depth_dir = frames_dir / "depth"
    frames_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    meta_path_to_read = (PROJ_DIR / "01_inputs" / "saves_and_schems" / f"{args.obj_name}.meta.json") if args.obj_name else META_OBJ_PATH
    meta_obj = json.load(open(meta_path_to_read, "r", encoding="utf-8"))
    WCX, Y_MIN, WCZ = meta_obj["world_center_mc"]

    if args.obj_name:
        obj_p = PROJ_DIR / "01_inputs" / "saves_and_schems" / f"{args.obj_name}.obj"
        print(f"Importing alternate cityscape {obj_p.name}...")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.obj_import(filepath=str(obj_p), forward_axis="Y", up_axis="Z")
        bpy.ops.object.camera_add(location=(0.0, 0.0, 80.0))
        cam_obj = bpy.context.active_object
        cam_obj.name = "Checklist_Main_Cam"
        bpy.context.scene.camera = cam_obj
    elif BLEND_PATH.exists():
        print(f"Opening upgraded PBR scene {BLEND_PATH.name}...")
        bpy.ops.wm.open_mainfile(filepath=str(BLEND_PATH))
    else:
        print(f"Importing {OBJ_PATH.name}...")
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.wm.obj_import(filepath=str(OBJ_PATH), forward_axis="Y", up_axis="Z")
        bpy.ops.object.camera_add(location=(0.0, 0.0, 80.0))
        cam_obj = bpy.context.active_object
        cam_obj.name = "Checklist_Main_Cam"
        bpy.context.scene.camera = cam_obj

    stage_meta = build_vfx_scene_props(WCX, Y_MIN, WCZ)
    upgrade_scene_materials_pbr(args.use_cycles_optix)

    scene = bpy.context.scene
    cam = scene.camera
    cam.data.sensor_fit = "HORIZONTAL"
    cam.data.sensor_width = 36.0
    cam.data.clip_start = 0.3
    cam.data.clip_end = 1500.0

    bg_node, vol_node, sun_obj = setup_world_and_lighting(scene, args.use_cycles_optix)

    if args.use_cycles_optix:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        scene.cycles.samples = args.optix_samples
        scene.cycles.use_denoising = True
        scene.cycles.volume_step_rate = 1.5
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 6
        scene.render.use_motion_blur = True
        scene.render.motion_blur_shutter = 0.45
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = args.samples
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = False
        scene.render.use_motion_blur = bool(args.use_native_mb)
        scene.render.motion_blur_shutter = 0.40

    scene.render.film_transparent = True
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.image_settings.file_format = args.img_format
    scene.render.image_settings.color_mode = "RGBA"
    if args.img_format == "PNG":
        scene.render.image_settings.compression = 1

    scene.view_layers[0].use_pass_z = True
    scene.use_nodes = True
    tree = scene.node_tree
    tree.nodes.clear()
    rl = tree.nodes.new("CompositorNodeRLayers")
    glare = tree.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    glare.threshold = 0.85
    glare.size = 7
    glare.mix = 0.0
    comp_out = tree.nodes.new("CompositorNodeComposite")
    tree.links.new(rl.outputs["Image"], glare.inputs["Image"])
    tree.links.new(glare.outputs["Image"], comp_out.inputs["Image"])

    mr = tree.nodes.new("CompositorNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 450.0
    mr.inputs["To Min"].default_value = 0.0
    mr.inputs["To Max"].default_value = 1.0
    mr.use_clamp = True

    fo_depth = tree.nodes.new("CompositorNodeOutputFile")
    fo_depth.base_path = str(depth_dir)
    fo_depth.format.file_format = "PNG"
    fo_depth.format.color_mode = "BW"
    fo_depth.format.color_depth = "16"
    fo_depth.file_slots[0].path = "z_"
    tree.links.new(rl.outputs["Depth"], mr.inputs["Value"])
    tree.links.new(mr.outputs["Value"], fo_depth.inputs[0])

    depsgraph = bpy.context.evaluated_depsgraph_get()
    ext = ".tga" if args.img_format == "TARGA_RAW" else ".png"
    meta_frames = {}
    keyframe_list = [18, 45, 72, 98, 132, 185, 228, 1448, 1952]

    def mc2bl(wx, wy, wz):
        return mathutils.Vector((wx - WCX, wz - WCZ, wy - Y_MIN))

    objs_constellation = [bpy.data.objects.get(n) for n in ("Shot12_Sky_VoxelCyan", "Shot12_Sky_VoxelMagenta")]
    obj_gantry = bpy.data.objects.get("Shot11_Bridge_OverheadGantry")

    # Collect glass BSDF emission inputs so daytime windows dim naturally and night windows glow!
    glass_emit_inputs = []
    for mat in bpy.data.materials:
        mn = mat.name.upper()
        if ("MAT_DARK_GLASS" in mn or "MAT_GLASS_FACADE" in mn) and mat.use_nodes:
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf and "Emission Strength" in bsdf.inputs:
                glass_emit_inputs.append(bsdf.inputs["Emission Strength"])

    for sh in SHOT_SPECS:
        nf = sh["nf"]
        s_curve = speed_curve_integrator(nf, sh["beats"])
        env = sh["env"]

        if "waypoints" in sh:
            wp_pos = [(w[0], mc2bl(*w[1])) for w in sh["waypoints"]]
            wp_tgt = [(w[0], mc2bl(*w[2])) for w in sh["waypoints"]]
            wp_roll = [(w[0], float(w[3])) for w in sh["waypoints"]]
            wp_lens = [(w[0], float(w[4])) for w in sh["waypoints"]]
        else:
            c0, c1 = mc2bl(*sh["cam0"]), mc2bl(*sh["cam1"])
            t0, t1 = mc2bl(*sh["tgt0"]), mc2bl(*sh["tgt1"])
            wp_pos = [(0.0, c0), (1.0, c1)]
            wp_tgt = [(0.0, t0), (1.0, t1)]
            wp_roll = [(0.0, float(sh["roll0"])), (1.0, float(sh["roll1"]))]
            wp_lens = [(0.0, float(sh["lens0"])), (1.0, float(sh["lens1"]))]

        min_clr = 999.0
        if sh["id"] != 1:
            keyframe_list.append(sh["f0"] + min(nf - 1, 10))
            if nf > 36:
                keyframe_list.append(sh["f0"] + nf // 2)
            if nf > 80:
                keyframe_list.append(sh["f0"] + int(nf * 0.82))

        for k in range(nf):
            gf = sh["f0"] + k
            bf = gf + 1
            p = float(s_curve[k])
            u = k / max(1, nf - 1)
            pos_final = eval_catmull_rom(wp_pos, p)
            tgt = eval_catmull_rom(wp_tgt, p)
            roll = float(eval_catmull_rom(wp_roll, p))
            lens_mm = float(eval_catmull_rom(wp_lens, u))
            eul = bl_look_euler(pos_final, tgt, roll)

            cam.location = pos_final
            cam.rotation_euler = eul
            cam.data.lens = lens_mm

            if env == "winter_sunset":
                cam.data.dof.use_dof = True
                cam.data.dof.focus_distance = (tgt - pos_final).length * 0.85
                cam.data.dof.aperture_fstop = 1.4
            elif env == "underwater":
                cam.data.dof.use_dof = True
                cam.data.dof.focus_distance = 18.0
                cam.data.dof.aperture_fstop = 2.8
            elif sh["id"] == 1:
                cam.data.dof.use_dof = True
                cam.data.dof.focus_distance = 75.0
                cam.data.dof.aperture_fstop = 4.5
            else:
                cam.data.dof.use_dof = False

            cam.keyframe_insert("location", frame=bf)
            cam.keyframe_insert("rotation_euler", frame=bf)
            cam.data.keyframe_insert("lens", frame=bf)
            cam.data.dof.keyframe_insert("use_dof", frame=bf)
            cam.data.dof.keyframe_insert("focus_distance", frame=bf)
            cam.data.dof.keyframe_insert("aperture_fstop", frame=bf)

            for ov in objs_constellation:
                if ov is not None:
                    show_v = (sh["id"] == 13)
                    ov.hide_render = not show_v
                    ov.hide_viewport = not show_v
                    ov.keyframe_insert("hide_render", frame=bf)
            if obj_gantry is not None:
                show_g = (sh["id"] == 12)
                obj_gantry.hide_render = not show_g
                obj_gantry.hide_viewport = not show_g
                obj_gantry.keyframe_insert("hide_render", frame=bf)

            # Per-shot lighting & glass emissive strength (dusk-to-night wipe in Shot 01, night-to-day wipe in Shot 11!)
            if env == "twilight":
                # Shot 01 starts twilight/warm dusk (0..92) -> flashes at f=94..102 -> crisp glowing night!
                if gf < 96:
                    bg_col = (0.20, 0.14, 0.10, 1.0)
                    bg_str = 1.15
                    s_eng = 3.4
                    s_col = (1.0, 0.78, 0.52)
                    s_rot = (math.radians(68), math.radians(10), math.radians(-35))
                    g_emit = 1.2
                else:
                    bg_col = (0.04, 0.06, 0.13, 1.0)
                    bg_str = 1.05
                    s_eng = 1.8
                    s_col = (0.58, 0.74, 1.0)
                    s_rot = (math.radians(55), math.radians(15), math.radians(-30))
                    g_emit = 3.4
                v_den = 0.0024
            elif env in ("cyber_night", "wet_night", "starfield", "black_outro"):
                bg_col = (0.04, 0.06, 0.13, 1.0)
                bg_str = 1.05
                s_eng = 1.8
                s_col = (0.58, 0.74, 1.0)
                s_rot = (math.radians(55), math.radians(15), math.radians(-30))
                v_den = 0.0022
                g_emit = 3.4
            elif env == "underwater":
                bg_col = (0.01, 0.18, 0.30, 1.0)
                bg_str = 1.35
                s_eng = 3.2
                s_col = (0.25, 0.90, 1.0)
                s_rot = (math.radians(18), math.radians(8), math.radians(0))
                v_den = 0.0140
                g_emit = 0.8
            elif env in ("golden_dusk", "dusk_gold", "chorus_godrays", "winter_sunset"):
                bg_col = (0.22, 0.13, 0.08, 1.0)
                bg_str = 1.15
                s_eng = 4.4
                s_col = (1.0, 0.70, 0.38)
                s_rot = (math.radians(74), math.radians(10), math.radians(-42))
                v_den = 0.0036
                g_emit = 1.0 if env != "winter_sunset" else 0.5
            elif env == "night_to_day":
                day_t = ease_smooth(min(1.0, max(0.0, (u - 0.06) / 0.28)))
                bg_col = (0.04 + 0.18 * day_t, 0.06 + 0.28 * day_t, 0.13 + 0.44 * day_t, 1.0)
                bg_str = 1.05 + 0.45 * day_t
                s_eng = 1.8 + 3.0 * day_t
                s_col = (0.58 + 0.42 * day_t, 0.74 + 0.22 * day_t, 1.0 - 0.12 * day_t)
                s_rot = (math.radians(55 - 12 * day_t), math.radians(16), math.radians(-30 + 65 * day_t))
                v_den = 0.0024 + 0.0010 * day_t
                g_emit = 3.2 * (1.0 - day_t) + 0.25 * day_t
            else:  # dusk_night
                bg_col = (0.05, 0.07, 0.14, 1.0)
                bg_str = 0.95
                s_eng = 2.0
                s_col = (0.78, 0.72, 0.78)
                s_rot = (math.radians(66), math.radians(12), math.radians(-35))
                v_den = 0.0026
                g_emit = 3.2

            for ge in glass_emit_inputs:
                ge.default_value = g_emit
                ge.keyframe_insert("default_value", frame=bf)

            bg_node.inputs["Color"].default_value = bg_col
            bg_node.inputs["Strength"].default_value = bg_str
            bg_node.inputs["Color"].keyframe_insert("default_value", frame=bf)
            bg_node.inputs["Strength"].keyframe_insert("default_value", frame=bf)

            sun_obj.data.energy = s_eng
            sun_obj.data.color = s_col
            sun_obj.rotation_euler = s_rot
            sun_obj.data.keyframe_insert("energy", frame=bf)
            sun_obj.data.keyframe_insert("color", frame=bf)
            sun_obj.keyframe_insert("rotation_euler", frame=bf)

            if vol_node is not None:
                vol_node.inputs["Density"].default_value = v_den
                vol_node.inputs["Density"].keyframe_insert("default_value", frame=bf)

            skip_3d = (env == "starfield" and k >= 18) or (env == "black_outro" and k >= 30)

            for dv in [(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)]:
                hit, loc, _, _, obj, _ = scene.ray_cast(depsgraph, pos_final, mathutils.Vector(dv), distance=30.0)
                if hit and (env != "underwater" or (obj and "WATER" not in obj.name.upper())):
                    if obj and not obj.name.startswith("Shot11_"):
                        min_clr = min(min_clr, (loc - pos_final).length)

            R_bl = eul.to_matrix()
            meta_frames[str(bf)] = {
                "shot_id": sh["id"],
                "seg_id": sh["seg"],
                "local_f": k,
                "seg_len": nf,
                "env": env,
                "skip_3d": skip_3d,
                "pos_bl": [round(float(x), 4) for x in pos_final],
                "R_bl": [[round(float(R_bl[r][c]), 6) for c in range(3)] for r in range(3)],
                "lens_mm": round(float(lens_mm), 4),
                "roll_deg": round(float(roll), 3),
                "file": f"f_{bf:04d}{ext}",
                "depth_file": f"depth/z_{bf:04d}.png",
            }
        print(f"[Path Audit] Shot {sh['id']:2d} (Seg {sh['seg']}, {env:14s}) f={sh['f0']:4d}..{sh['f0']+nf-1:4d}: min_clear={min_clr:.1f}m", flush=True)

    meta_out = {
        "width": args.width,
        "height": args.height,
        "fps": 60,
        "total_frames": 2360,
        "depth_max_m": 450.0,
        "img_ext": ext,
        "stage_shot01": stage_meta,
        "shots": [
            {"id": s["id"], "seg_id": s["seg"], "f0": s["f0"], "nf": s["nf"], "env": s["env"]}
            for s in SHOT_SPECS
        ],
        "frames": meta_frames,
    }
    with open(frames_dir / "aep_full39s_meta.json", "w", encoding="utf-8") as mf:
        json.dump(meta_out, mf, indent=2)

    optix_blend = PROJ_DIR / "03_blender_and_colab" / "Greenfield_Checklist_Animated_Master.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(optix_blend))
    print(f"Saved animated master .blend -> {optix_blend.name}", flush=True)

    if args.keyframes_only:
        render_targets = sorted(set(keyframe_list))
    else:
        render_targets = [bf for bf in range(1, 2361) if not meta_frames[str(bf)]["skip_3d"]]

    t0 = time.time()
    rendered = 0
    total_to_render = len(render_targets)
    for idx, bf in enumerate(render_targets):
        out_file = frames_dir / f"f_{bf:04d}{ext}"
        depth_file = depth_dir / f"z_{bf:04d}.png"
        if args.skip_existing and out_file.exists() and out_file.stat().st_size > 1000 and depth_file.exists():
            continue
        scene.frame_set(bf)
        scene.render.filepath = str(out_file)
        bpy.ops.render.render(write_still=True)
        rendered += 1
        if rendered % 60 == 0 or args.keyframes_only:
            el = time.time() - t0
            rate = rendered / max(el, 1e-6)
            eta = (total_to_render - idx - 1) / max(rate, 1e-6)
            print(f"[Blender] Frame {bf:04d} ({idx+1}/{total_to_render}) rate={rate:.2f} fps, elapsed={el:.1f}s, ETA={eta:.1f}s", flush=True)

    dt = time.time() - t0
    print(f"Completed {rendered} renders ({args.width}x{args.height}) in {dt:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
