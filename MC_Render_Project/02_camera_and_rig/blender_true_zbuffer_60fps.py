import bpy
import bmesh
import math
import time
import os
import numpy as np

bpy.ops.wm.read_factory_settings(use_empty=True)

obj_path = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/saves_and_schems/Greenfield_Downtown_Greedy.obj"
frames_dir = "/tmp/blender_zbuffer_frames"
os.makedirs(frames_dir, exist_ok=True)

print("Importing Greenfield_Downtown_Greedy.obj...")
bpy.ops.wm.obj_import(filepath=obj_path, forward_axis='Y', up_axis='Z')

# Duplicate and mirror the tall West-side skyscrapers across X=16 (X' = 32 - X) inside Blender
# so both Left and Right sides of the highway form a towering symmetrical cyberpunk canyon!
imported_objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
for obj in imported_objs:
    copy_obj = obj.copy()
    copy_obj.data = obj.data.copy()
    bpy.context.collection.objects.link(copy_obj)
    # Mirror across X = 16: shift location.x to 32.0 and scale.x = -1.0
    copy_obj.location.x = 32.0
    copy_obj.scale.x = -1.0

# Configure rich, high-contrast Cyberpunk & Architectural materials for Blender Workbench
mat_colors = {
    "MAT_SKYSCRAPER_WHITE":   (0.22, 0.26, 0.34, 1.0),
    "MAT_DARK_ASPHALT_STEEL": (0.07, 0.08, 0.11, 1.0),
    "MAT_GLASS_FACADE":       (0.18, 0.58, 0.92, 1.0),  # Bright cyber cyan-blue glass windows!
    "MAT_EMISSIVE_LIGHT":     (1.00, 0.88, 0.42, 1.0),  # Blazing warm gold window & street lights!
    "MAT_WARM_BRICK":         (0.32, 0.16, 0.14, 1.0),
    "MAT_WOOD_TIMBER":        (0.28, 0.20, 0.14, 1.0),
    "MAT_FOLIAGE":            (0.10, 0.28, 0.14, 1.0),
    "MAT_WATER":              (0.08, 0.30, 0.58, 1.0),
    "MAT_STONE_NEUTRAL":      (0.16, 0.18, 0.22, 1.0),
}

for mat in bpy.data.materials:
    for key, rgba in mat_colors.items():
        if key in mat.name:
            mat.diffuse_color = rgba
            mat.roughness = 0.25 if "GLASS" in key or "EMISSIVE" in key else 0.7

# Add 3D Emissive Window Light Strips along both sides of the Greenfield skyscraper canyon inside Blender
# so every window light is 100% locked into Blender's 32-bit Z-buffer with zero pixel jitter!
def create_3d_emissive_window_lattice():
    mat_amber = bpy.data.materials.new("MAT_NEON_AMBER")
    mat_amber.diffuse_color = (1.0, 0.76, 0.28, 1.0)
    mat_cyan = bpy.data.materials.new("MAT_NEON_CYAN")
    mat_cyan.diffuse_color = (0.28, 0.88, 1.0, 1.0)

    for idx_m, mat in enumerate([mat_amber, mat_cyan]):
        mesh = bpy.data.meshes.new(f"WindowLattice_{idx_m}")
        obj = bpy.data.objects.new(f"WindowLattice_{idx_m}", mesh)
        bpy.context.collection.objects.link(obj)
        obj.data.materials.append(mat)
        bm = bmesh.new()

        np.random.seed(100 + idx_m)
        # Place vertical glowing window panels along Left (X = 3.8, -4.2, -12.2) and Right (X = 28.2, 36.2, 44.2) skyscraper walls
        for x_wall in [3.6, -3.8, -11.5, 28.4, 35.8, 43.5]:
            facing = 1.0 if x_wall < 16.0 else -1.0
            for y_pos in range(-48, 52, 4):
                for z_pos in range(8, 64, 3):
                    if np.random.rand() > 0.28:
                        continue
                    w_half = 0.55
                    h_half = 0.42
                    v1 = bm.verts.new((x_wall, y_pos - w_half, z_pos - h_half))
                    v2 = bm.verts.new((x_wall, y_pos + w_half, z_pos - h_half))
                    v3 = bm.verts.new((x_wall, y_pos + w_half, z_pos + h_half))
                    v4 = bm.verts.new((x_wall, y_pos - w_half, z_pos + h_half))
                    if facing > 0:
                        bm.faces.new((v1, v2, v3, v4))
                    else:
                        bm.faces.new((v4, v3, v2, v1))
        bm.to_mesh(mesh)
        bm.free()

create_3d_emissive_window_lattice()

# Configure Blender Workbench with RGBA transparent sky (film_transparent = True) + FXAA + Screen Cavity!
scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.film_transparent = True
scene.display.shading.light = 'STUDIO'
scene.display.shading.color_type = 'MATERIAL'
scene.display.shading.show_shadows = False
scene.display.shading.show_cavity = True
scene.display.shading.cavity_type = 'SCREEN'
scene.display.shading.cavity_ridge_factor = 0.85
scene.display.shading.cavity_valley_factor = 0.85
scene.display.render_aa = 'FXAA'
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGBA'
scene.render.image_settings.compression = 15

bpy.ops.object.camera_add(location=(16.0, -48.0, 29.0))
cam = bpy.context.active_object
cam.name = "Smooth_Cinematic_Cam"
cam.data.lens = 24.0
cam.data.clip_start = 0.5
cam.data.clip_end = 500.0
scene.camera = cam

# ==============================================================================
# Strictly Monotonic C-Infinity Speed-Ramp Integrator (ZERO backward jumps, ZERO twitching!)
# ==============================================================================
def compute_smooth_speed_ramp(n_frames, beat_frames, base_v=0.22, peak_v=1.45, sigma=3.8):
    """
    通过对严格正定的瞬时速度函数 v(f) > 0 求累积积分得到 s(f) in [0, 1]：
    - 每帧增量 ds/df = v(f) > 0 恒大于零，绝对不可能出现倒退或锯齿跳变！
    - 在每个鼓点帧 beat_frames 处，速度沿高斯钟形曲线平滑加速 6.5 倍，鼓点过后丝滑阻尼滑行。
    """
    f_arr = np.arange(n_frames, dtype=np.float64)
    v = np.full(n_frames, base_v, dtype=np.float64)
    for bf in beat_frames:
        v += peak_v * np.exp(-0.5 * ((f_arr - bf) / sigma) ** 2)
    s = np.cumsum(v)
    s = (s - s[0]) / max(1e-9, (s[-1] - s[0]))
    # Normalize instantaneous velocity to [0, 1] for smooth post-FX bloom/motion-blur modulation
    v_norm = (v - base_v) / max(1e-9, np.max(v - base_v))
    return s, v_norm

# 4 Segments x 60 frames = 240 continuous frames rendered natively in Blender 3.4
# Segment 1 (Frames 1..60): Shot 01 Highway Dolly-In + gentle Dutch sway
# Segment 2 (Frames 61..120): Shot 03 Cyber Tower Diagonal Swoop
# Segment 3 (Frames 121..180): Shot 06 360-Deg Z-Axis Barrel Roll Canyon Dive
# Segment 4 (Frames 181..240): Shot 08 Golden Volumetric Godrays Chorus Drop
seg_configs = [
    # (start_f, n_f, beat_offsets, start_loc, end_loc, start_rot_deg, end_rot_deg)
    (1,   60, [8, 23, 38, 52], (16.0, -50.0, 28.0), (16.0, -24.0, 33.5), (92.0,   0.0,   0.0), (88.5,  -4.0,   0.0)),
    (61,  60, [10, 26, 42],    ( 5.0, -38.0, 41.0), (17.5, -10.0, 34.5), (85.0,  -8.0,  -9.0), (89.5,   6.0,   3.0)),
    (121, 60, [9, 25, 41, 54], (16.0, -34.0, 45.0), (16.0,  -2.0, 39.0), (80.0, -10.0,   0.0), (83.0, 195.0,   0.0)),
    (181, 60, [8, 24, 40, 53], (16.0, -44.0, 31.0), (16.0, -16.0, 36.5), (92.5,   0.0,   0.0), (94.5,   2.0,   0.0)),
]

meta_records = {}
for f_start, n_f, beats, loc0, loc1, rot0, rot1 in seg_configs:
    s_curve, v_curve = compute_smooth_speed_ramp(n_f, beats)
    for i in range(n_f):
        f_no = f_start + i
        s = float(s_curve[i])
        u = i / float(n_f - 1)
        # Blend 35% constant baseline velocity + 65% Gaussian-integrated beat speed ramp
        prog = 0.35 * u + 0.65 * s

        lx = loc0[0] + (loc1[0] - loc0[0]) * prog
        ly = loc0[1] + (loc1[1] - loc0[1]) * prog
        lz = loc0[2] + (loc1[2] - loc0[2]) * prog

        rx = rot0[0] + (rot1[0] - rot0[0]) * prog
        # Add smooth sinusoidal camera breathing on Roll (zero discontinuity!)
        ry = rot0[1] + (rot1[1] - rot0[1]) * prog + 2.5 * math.sin(u * math.pi * 2.0)
        rz = rot0[2] + (rot1[2] - rot0[2]) * prog

        cam.location = (lx, ly, lz)
        cam.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
        cam.keyframe_insert("location", frame=f_no)
        cam.keyframe_insert("rotation_euler", frame=f_no)

        meta_records[str(f_no)] = {
            "seg_id": (f_start - 1) // 60 + 1,
            "local_i": i,
            "prog": round(prog, 5),
            "v_norm": round(float(v_curve[i]), 4),
            "loc": [round(lx, 2), round(ly, 2), round(lz, 2)],
            "rot": [round(rx, 2), round(ry, 2), round(rz, 2)],
        }

import json
with open(os.path.join(frames_dir, "frame_meta.json"), "w") as jf:
    json.dump(meta_records, jf)

scene.frame_start = 1
scene.frame_end = 240
scene.render.filepath = os.path.join(frames_dir, "f_")

t0 = time.time()
bpy.ops.render.render(animation=True)
dt = time.time() - t0
print(f"Rendered 240 true Z-buffered RGBA frames in Blender 3.4 in {dt:.2f}s ({dt/240:.3f}s/frame)!")
