import os
import math
import time
import subprocess
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

obj_path = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/saves_and_schems/Greenfield_Downtown_Greedy.obj")
preview_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/03_local_vanilla_preview")
post_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/06_post_production")
output_dir = Path("/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/output")
bgm_video = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/reference_videos/AE男孩的第一个MC视频.mp4")

# ==============================================================================
# 1. Parse real Greenfield Downtown 3D Quads from Greenfield_Downtown_Greedy.obj
#    and extract focused high-impact skyscraper canyon geometry + 3D window emitters
# ==============================================================================
t0 = time.time()
verts = []
quads = []  # (v0, v1, v2, v3, mat_id)
mat_map = {
    "MAT_SKYSCRAPER_WHITE": 1,
    "MAT_DARK_ASPHALT_STEEL": 2,
    "MAT_GLASS_FACADE": 3,
    "MAT_EMISSIVE_LIGHT": 4,
    "MAT_WARM_BRICK": 5,
    "MAT_WOOD_TIMBER": 6,
    "MAT_FOLIAGE": 7,
    "MAT_WATER": 8,
    "MAT_STONE_NEUTRAL": 9,
}
cur_mat = 1

with open(obj_path, "r") as f:
    for line in f:
        if line.startswith("usemtl "):
            mname = line.strip().split()[1]
            cur_mat = mat_map.get(mname, 1)
        elif line.startswith("v "):
            parts = line.split()
            verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
        elif line.startswith("f "):
            parts = line.split()
            quads.append((int(parts[1])-1, int(parts[2])-1, int(parts[3])-1, int(parts[4])-1, cur_mat))

verts_np = np.array(verts, dtype=np.float32)  # (N_v, 3) -> X, Y (depth), Z (height)
quad_idx = np.array([[q[0], q[1], q[2], q[3]] for q in quads], dtype=np.int32)
quad_mat = np.array([q[4] for q in quads], dtype=np.uint8)

# Compute quad centers, normals, and area to filter the main Greenfield Downtown Skyscraper Canyon
q_verts = verts_np[quad_idx]  # (N_q, 4, 3)
q_centers = np.mean(q_verts, axis=1)  # (N_q, 3)
v_edge1 = q_verts[:, 1] - q_verts[:, 0]
v_edge2 = q_verts[:, 3] - q_verts[:, 0]
normals = np.cross(v_edge1, v_edge2)
areas = np.linalg.norm(normals, axis=1)
normals = normals / np.maximum(areas[:, None], 1e-5)

# Keep quads inside the downtown highway & skyscraper corridor (X in [-36, 56], Y in [-62, 62])
# and keep larger greedy quads (area >= 2.0) or emissive/glass quads so per-frame 3D projection runs in <25ms!
canyon_mask = (
    (q_centers[:, 0] >= -34.0) & (q_centers[:, 0] <= 54.0) &
    (q_centers[:, 1] >= -58.0) & (q_centers[:, 1] <= 58.0) &
    ((areas >= 2.0) | (quad_mat == 4) | ((quad_mat == 3) & (areas >= 1.0)))
)

c_verts = q_verts[canyon_mask]
c_centers = q_centers[canyon_mask]
c_normals = normals[canyon_mask]
c_mats = quad_mat[canyon_mask]
c_areas = areas[canyon_mask]
print(f"Loaded {len(c_verts):,} core Greenfield 3D skyscraper quads in {time.time() - t0:.2f}s")

# Generate 3D Glowing Window Emitters directly anchored on vertical skyscraper facades in 3D world space!
np.random.seed(2026)
vertical_facade_mask = (np.abs(c_normals[:, 2]) < 0.25) & (c_centers[:, 2] > 6.0)
facade_indices = np.nonzero(vertical_facade_mask)[0]

win_3d_pts = []
win_3d_cols = []  # BGR float
for idx in facade_indices:
    qv = c_verts[idx]
    mat = c_mats[idx]
    if mat not in (1, 2, 3, 4, 5):
        continue
    # Sample a grid of 3D window points on this vertical quad
    p0, p1, p3 = qv[0], qv[1], qv[3]
    L1 = np.linalg.norm(p1 - p0)
    L2 = np.linalg.norm(p3 - p0)
    n1 = max(1, int(L1 // 2.5))
    n2 = max(1, int(L2 // 3.0))
    for i in range(n1):
        for j in range(n2):
            if np.random.rand() > 0.34:
                continue
            u = (i + 0.5) / n1
            v = (j + 0.5) / n2
            pt = p0 + u * (p1 - p0) + v * (p3 - p0) + c_normals[idx] * 0.08
            win_3d_pts.append(pt)
            # Color palette: warm gold-amber, cyber cyan, neon magenta-purple, crisp white
            r_pick = np.random.rand()
            if mat == 4 or r_pick < 0.45:
                win_3d_cols.append((0.32, 0.78, 1.00))  # Warm Amber-Gold (BGR)
            elif r_pick < 0.80:
                win_3d_cols.append((1.00, 0.88, 0.28))  # Cyber Cyan
            elif r_pick < 0.92:
                win_3d_cols.append((0.95, 0.38, 0.95))  # Neon Purple
            else:
                win_3d_cols.append((0.95, 0.98, 1.00))  # Crisp White

# Also add 3D Floating Atmospheric Dust / Bokeh Particles throughout the 3D street canyon
for _ in range(450):
    px = np.random.uniform(-25.0, 48.0)
    py = np.random.uniform(-52.0, 52.0)
    pz = np.random.uniform(8.0, 68.0)
    win_3d_pts.append(np.array([px, py, pz], dtype=np.float32))
    win_3d_cols.append((1.00, 0.85, 0.45) if np.random.rand() < 0.5 else (0.55, 0.85, 1.00))

win_3d_pts = np.array(win_3d_pts, dtype=np.float32)
win_3d_cols = np.array(win_3d_cols, dtype=np.float32)
print(f"Generated {len(win_3d_pts):,} true 3D world-space glowing windows & volumetric particles!")
