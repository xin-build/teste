import os
import math
import time
import wave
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

W, H = 1280, 720
FPS = 60.0

# ==============================================================================
# 1. Load Audio Waveform & Compute Exact 60.00 FPS 24-Band FFT Spectrum
# ==============================================================================
wav_path = "/tmp/checklist_48k.wav"
if not os.path.exists(wav_path):
    subprocess.run(["ffmpeg", "-y", "-i", str(bgm_video), "-ac", "1", "-ar", "48000", wav_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

with wave.open(wav_path, "rb") as wf:
    sr = wf.getframerate()
    audio_samples = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

def get_audio_telemetry_60fps(frame_idx):
    s_per_f = int(sr / FPS)
    i0 = max(0, frame_idx * s_per_f - s_per_f // 2)
    i1 = min(len(audio_samples), i0 + s_per_f * 2)
    chunk = audio_samples[i0:i1]
    if len(chunk) < 64:
        return 0.0, np.zeros(24, dtype=np.float32)
    rms = float(np.sqrt(np.mean(chunk ** 2)))
    fft_mag = np.abs(np.fft.rfft(chunk * np.hanning(len(chunk))))
    bands = np.array([np.mean(fft_mag[k*4:(k+1)*4 + 1]) for k in range(24)], dtype=np.float32)
    bands = np.clip(bands / 8.0, 0.0, 1.0)
    return min(1.0, rms * 3.5), bands

# ==============================================================================
# 2. Load Greenfield 3D Skyscraper Quads & Build Dual-Sided Skyscraper Canyon
# ==============================================================================
verts = []
quads = []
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
            cur_mat = mat_map.get(line.strip().split()[1], 1)
        elif line.startswith("v "):
            p = line.split()
            verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("f "):
            p = line.split()
            quads.append((int(p[1])-1, int(p[2])-1, int(p[3])-1, int(p[4])-1, cur_mat))

verts_np = np.array(verts, dtype=np.float32)
quad_idx = np.array([[q[0], q[1], q[2], q[3]] for q in quads], dtype=np.int32)
quad_mat = np.array([q[4] for q in quads], dtype=np.uint8)

q_verts = verts_np[quad_idx]
q_centers = np.mean(q_verts, axis=1)
v_e1 = q_verts[:, 1] - q_verts[:, 0]
v_e2 = q_verts[:, 3] - q_verts[:, 0]
normals = np.cross(v_e1, v_e2)
areas = np.linalg.norm(normals, axis=1)
normals = normals / np.maximum(areas[:, None], 1e-5)

canyon_mask = (
    (q_centers[:, 0] >= -34.0) & (q_centers[:, 0] <= 54.0) &
    (q_centers[:, 1] >= -58.0) & (q_centers[:, 1] <= 58.0) &
    ((areas >= 6.0) | (quad_mat == 4) | ((quad_mat == 3) & (areas >= 3.0)))
)
c_verts = q_verts[canyon_mask]
c_centers = q_centers[canyon_mask]
c_normals = normals[canyon_mask]
c_mats = quad_mat[canyon_mask]

# Mirror the tall west-side Greenfield skyscrapers (X in [-28, 4]) across the highway center (X=16 -> X'=32-X in [28, 60])
# so BOTH left and right sides of the highway form a deep, towering cyberpunk skyscraper canyon!
west_tall = (c_centers[:, 0] < 4.0) & (c_centers[:, 2] > 10.0)
m_verts = c_verts[west_tall].copy()
m_verts[:, :, 0] = 32.0 - m_verts[:, :, 0]
# Reverse winding order after X reflection
m_verts = m_verts[:, ::-1, :]
m_centers = np.mean(m_verts, axis=1)
m_normals = c_normals[west_tall].copy()
m_normals[:, 0] = -m_normals[:, 0]
m_mats = c_mats[west_tall].copy()

c_verts = np.concatenate([c_verts, m_verts], axis=0)
c_centers = np.concatenate([c_centers, m_centers], axis=0)
c_normals = np.concatenate([c_normals, m_normals], axis=0)
c_mats = np.concatenate([c_mats, m_mats], axis=0)

# Generate 3D Glowing Window Emitters on BOTH left and right skyscraper facades!
np.random.seed(2026)
win_3d_pts = []
win_3d_cols = []
for idx in range(len(c_verts)):
    if abs(c_normals[idx, 2]) > 0.25 or c_centers[idx, 2] < 6.0:
        continue
    qv = c_verts[idx]
    mat = c_mats[idx]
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
            pt = p0 + u * (p1 - p0) + v * (p3 - p0) + c_normals[idx] * 0.1
            win_3d_pts.append(pt)
            r_pick = np.random.rand()
            if mat == 4 or r_pick < 0.45:
                win_3d_cols.append((0.28, 0.78, 1.00))  # Warm Amber-Gold
            elif r_pick < 0.80:
                win_3d_cols.append((1.00, 0.88, 0.25))  # Cyber Cyan
            elif r_pick < 0.92:
                win_3d_cols.append((0.95, 0.35, 0.95))  # Neon Purple
            else:
                win_3d_cols.append((0.95, 0.98, 1.00))  # Crisp White

for _ in range(600):
    win_3d_pts.append(np.array([
        np.random.uniform(-24.0, 56.0),
        np.random.uniform(-54.0, 54.0),
        np.random.uniform(10.0, 68.0)
    ], dtype=np.float32))
    win_3d_cols.append((1.00, 0.88, 0.40) if np.random.rand() < 0.5 else (0.50, 0.85, 1.00))

win_3d_pts = np.array(win_3d_pts, dtype=np.float32)
win_3d_cols = np.array(win_3d_cols, dtype=np.float32)

# ==============================================================================
# 3. True 3D Perspective Camera Matrix & Planar 3D Homography Projector
# ==============================================================================
def build_camera_matrix(cam_pos, pitch_deg, roll_deg, yaw_deg, focal_mm=24.0):
    rx = math.radians(pitch_deg - 90.0)
    ry = math.radians(roll_deg)
    rz = math.radians(yaw_deg)

    cz, sz = math.cos(-rz), math.sin(-rz)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    cx, sx = math.cos(-rx), math.sin(-rx)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    cy, sy = math.cos(ry), math.sin(ry)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)

    R_world_to_cam = Ry @ Rx @ Rz
    fx = (focal_mm / 36.0) * W
    fy = fx
    return np.array(cam_pos, dtype=np.float32), R_world_to_cam, fx, fy


def project_3d_points(pts_3d, cam_pos, R_w2c, fx, fy):
    rel = (pts_3d - cam_pos[None, :]) @ R_w2c.T
    depth = rel[:, 1]
    safe_d = np.maximum(depth, 0.2)
    u = (W * 0.5) + (rel[:, 0] / safe_d) * fx
    v = (H * 0.5) - (rel[:, 2] / safe_d) * fy
    return u, v, depth


def warp_3d_plane_layer(canvas_f, layer_img, center_3d, right_vec, up_vec, width_3d, height_3d, cam_pos, R_w2c, fx, fy, intensity=1.0, dark_backing=0.0):
    r_u = np.array(right_vec, dtype=np.float32)
    r_u /= max(np.linalg.norm(r_u), 1e-5)
    u_u = np.array(up_vec, dtype=np.float32)
    u_u /= max(np.linalg.norm(u_u), 1e-5)
    c3 = np.array(center_3d, dtype=np.float32)

    hw, hh = width_3d * 0.5, height_3d * 0.5
    corners_3d = np.array([
        c3 - r_u * hw + u_u * hh,
        c3 + r_u * hw + u_u * hh,
        c3 + r_u * hw - u_u * hh,
        c3 - r_u * hw - u_u * hh,
    ], dtype=np.float32)

    u, v, depth = project_3d_points(corners_3d, cam_pos, R_w2c, fx, fy)
    if np.any(depth <= 0.8):
        return canvas_f

    lh, lw = layer_img.shape[:2]
    src_pts = np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]])
    dst_pts = np.float32([[u[0], v[0]], [u[1], v[1]], [u[2], v[2]], [u[3], v[3]]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    if dark_backing > 0.0:
        back_plate = np.zeros((lh, lw), dtype=np.float32)
        back_plate[64:-64, 64:-64] = dark_backing
        warped_back = cv2.warpPerspective(back_plate, M, (W, H), flags=cv2.INTER_LINEAR)
        canvas_f = canvas_f * (1.0 - warped_back[..., None])

    warped = cv2.warpPerspective(layer_img, M, (W, H), flags=cv2.INTER_LINEAR)
    return np.clip(canvas_f + warped * intensity, 0.0, 1.0)


# ==============================================================================
# 4. Build High-Craft LED Dot-Matrix & Constructivist Typography Assets
# ==============================================================================
def build_led_panel(text, sub_label, gw, gh, fsize, fg_bgr, glow_bgr, pitch=6, gap=1, scanline=False, prism=False, add_frame=False):
    pad = 12
    fgw, fgh = gw + pad * 2, gh + pad * 2
    pil_img = Image.new("L", (fgw, fgh), 0)
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", fsize)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((fgw - tw) // 2 - bbox[0], (fgh - th) // 2 - bbox[1]), text, fill=255, font=font)
    mask_s = (np.array(pil_img) > 105).astype(np.uint8)

    oh, ow = fgh * pitch, fgw * pitch
    canvas = np.zeros((oh, ow, 3), dtype=np.float32)
    up_mask = np.repeat(np.repeat(mask_s, pitch, axis=0), pitch, axis=1).astype(np.float32)

    grille = np.ones((oh, ow), dtype=np.float32)
    if scanline:
        for r in range(oh):
            if (r % pitch) in (0, 1):
                grille[r, :] = 0.04
    else:
        for g in range(gap):
            grille[g::pitch, :] = 0.06
            grille[:, g::pitch] = 0.06

    led_core = up_mask * grille

    if prism:
        shifts = [
            (-18, (0.08, 0.12, 0.98)),
            (-11, (0.08, 0.75, 0.98)),
            (-4,  (0.18, 0.95, 0.28)),
            (+4,  (0.98, 0.90, 0.15)),
            (+11, (0.98, 0.32, 0.20)),
            (+18, (0.92, 0.18, 0.92)),
        ]
        for dx, col_bgr in shifts:
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            sh = cv2.warpAffine(led_core, M, (ow, oh))
            for c in range(3):
                canvas[:, :, c] = np.maximum(canvas[:, :, c], sh * col_bgr[c] * 0.98)
        canvas *= grille[..., None]
        g1 = cv2.GaussianBlur(canvas, (0, 0), sigmaX=3.5)
        g2 = cv2.GaussianBlur(canvas, (0, 0), sigmaX=13.0)
        res = np.clip(canvas * 1.18 + g1 * 0.50 + g2 * 0.35, 0.0, 1.0)
    else:
        for c in range(3):
            canvas[:, :, c] = led_core * fg_bgr[c] + (up_mask * (1.0 - grille)) * (glow_bgr[c] * 0.28)
        glow_l = np.zeros_like(canvas)
        for c in range(3):
            glow_l[:, :, c] = up_mask * glow_bgr[c]
        g1 = cv2.GaussianBlur(glow_l, (0, 0), sigmaX=4.0)
        g2 = cv2.GaussianBlur(glow_l, (0, 0), sigmaX=15.0)
        g3 = cv2.GaussianBlur(glow_l, (0, 0), sigmaX=34.0)
        res = np.clip(canvas * 1.25 + g1 * 0.65 + g2 * 0.50 + g3 * 0.38, 0.0, 1.0)

    if add_frame:
        x1, y1 = pad * pitch - 14, pad * pitch - 14
        x2, y2 = ow - pad * pitch + 14, oh - pad * pitch + 14
        cv2.rectangle(res, (x1, y1), (x2, y2), glow_bgr, 2, cv2.LINE_AA)
        for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
            cv2.rectangle(res, (cx - 5, cy - 5), (cx + 5, cy + 5), (1.0, 1.0, 1.0), -1)
        if sub_label:
            cv2.putText(res, sub_label, (x1 + 6, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0.85, 0.92, 1.0), 1, cv2.LINE_AA)
    return res


def build_3d_pixel_ring_plane(size_px=360, dot_pitch=6, color_bgr=(0.85, 0.96, 1.0), num_dots=64, crosshairs=True):
    ring = np.zeros((size_px, size_px, 3), dtype=np.float32)
    cx, cy = size_px // 2, size_px // 2
    rad = int(size_px * 0.38)
    for i in range(num_dots):
        ang = 2 * math.pi * i / num_dots
        px = int(round((cx + rad * math.cos(ang)) / dot_pitch)) * dot_pitch
        py = int(round((cy + rad * math.sin(ang)) / dot_pitch)) * dot_pitch
        if 0 <= px < size_px - dot_pitch and 0 <= py < size_px - dot_pitch:
            ring[py : py + dot_pitch - 1, px : px + dot_pitch - 1] = color_bgr
    if crosshairs:
        cv2.line(ring, (cx - int(rad*0.75), cy - int(rad*0.75)), (cx + int(rad*0.75), cy + int(rad*0.75)), color_bgr, 1, cv2.LINE_AA)
        cv2.line(ring, (cx + int(rad*0.75), cy - int(rad*0.75)), (cx - int(rad*0.75), cy + int(rad*0.75)), color_bgr, 1, cv2.LINE_AA)
    g1 = cv2.GaussianBlur(ring, (0, 0), sigmaX=3.5)
    g2 = cv2.GaussianBlur(ring, (0, 0), sigmaX=12.0)
    return np.clip(ring * 1.25 + g1 * 0.8 + g2 * 0.5, 0.0, 1.0)


# ==============================================================================
# 5. "路北路陈《设计史》" Swiss International Grid & Constructivist HUD Layer
# ==============================================================================
def apply_lubei_design_history_hud(canvas_f, frame_idx, seg_title, era_tag, cam_pos, roll_deg, rms, fft_bands, beat_pulse, mode="cyber_night"):
    hud = np.zeros_like(canvas_f)
    accent_bgr = (0.35, 0.85, 1.00) if mode != "golden_godrays" else (0.45, 0.85, 1.00)
    white_col = (0.92, 0.95, 1.00)

    grid_alpha = 0.16 + 0.18 * beat_pulse
    for gx in [84, 426, 854, 1196]:
        cv2.line(hud, (gx, 42), (gx, H - 42), accent_bgr, 1, cv2.LINE_AA)
    for gy in [54, 248, 472, 666]:
        cv2.line(hud, (48, gy), (W - 48, gy), accent_bgr, 1, cv2.LINE_AA)

    for gx in [84, 426, 854, 1196]:
        for gy in [54, 248, 472, 666]:
            cv2.line(hud, (gx - 6, gy), (gx + 6, gy), white_col, 1)
            cv2.line(hud, (gx, gy - 6), (gx, gy + 6), white_col, 1)

    canvas_f = np.clip(canvas_f + hud * grid_alpha, 0.0, 1.0)

    ui = (canvas_f * 255).astype(np.uint8)
    # Top-Left Constructivist Badge
    cv2.rectangle(ui, (84, 54), (92, 102), (55, 65, 245), -1)
    cv2.rectangle(ui, (92, 54), (420, 102), (18, 22, 30), -1)
    cv2.rectangle(ui, (84, 54), (420, 102), (180, 210, 240), 1)
    cv2.putText(ui, era_tag, (104, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (90, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(ui, seg_title, (104, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 248, 255), 1, cv2.LINE_AA)

    # Top-Right Telemetry Box with dark backing so it is 100% legible even against bright golden sunset!
    cv2.rectangle(ui, (775, 54), (1196, 102), (18, 22, 30), -1)
    cv2.rectangle(ui, (775, 54), (1196, 102), (140, 180, 220), 1)
    tc_sec = frame_idx / FPS
    tc_str = f"TC // 00:{int(tc_sec):02d}:{int((tc_sec % 1)*60):02d} [60.00 FPS]"
    pos_str = f"CAM // X:{cam_pos[0]:+5.1f} Y:{cam_pos[1]:+5.1f} Z:{cam_pos[2]:+5.1f} | ROLL:{roll_deg:+6.1f}d"
    cv2.putText(ui, tc_str, (885, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (120, 235, 255), 1, cv2.LINE_AA)
    cv2.putText(ui, pos_str, (788, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (215, 225, 240), 1, cv2.LINE_AA)

    # Dynamic 3D Gyroscope / Roll Protractor Ring
    rcx, rcy, rrad = 1135, 585, 44
    cv2.circle(ui, (rcx, rcy), rrad + 6, (18, 22, 30), -1, cv2.LINE_AA)
    cv2.circle(ui, (rcx, rcy), rrad, (110, 190, 235), 1, cv2.LINE_AA)
    ang_rad = math.radians(roll_deg)
    x_a = int(rcx + (rrad + 8) * math.cos(ang_rad))
    y_a = int(rcy + (rrad + 8) * math.sin(ang_rad))
    x_b = int(rcx - (rrad + 8) * math.cos(ang_rad))
    y_b = int(rcy - (rrad + 8) * math.sin(ang_rad))
    cv2.line(ui, (x_a, y_a), (x_b, y_b), (70, 80, 245), 2, cv2.LINE_AA)
    cv2.putText(ui, f"{roll_deg:+.0f}d", (rcx - 18, rcy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (240, 245, 255), 1, cv2.LINE_AA)

    # Bottom-Left Live 60FPS Audio Spectrum Equalizer Bars
    base_x, base_y = 96, 654
    for b_i, b_val in enumerate(fft_bands):
        bh = int(4 + b_val * 38 * (1.0 + 0.4 * beat_pulse))
        bx = base_x + b_i * 9
        col = (65, 75, 245) if b_i < 6 else ((90, 220, 255) if b_i < 16 else (235, 245, 255))
        cv2.rectangle(ui, (bx, base_y - bh), (bx + 6, base_y), col, -1)
    cv2.putText(ui, "AUDIO SPECTRUM // MAX - CHECKLIST (116 BPM)", (96, 664), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 210, 235), 1, cv2.LINE_AA)

    return ui.astype(np.float32) / 255.0


# ==============================================================================
# 6. Core True-3D Frame Renderer
# ==============================================================================
def render_true_3d_city_pass(cam_pos, pitch_deg, roll_deg, yaw_deg, focal_mm, frame_idx, beat_pulse, mode="cyber_night"):
    cam_p, R_w2c, fx, fy = build_camera_matrix(cam_pos, pitch_deg, roll_deg, yaw_deg, focal_mm)

    canvas = np.zeros((H, W, 3), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    v_norm = yy / float(H)

    if mode == "cyber_night":
        canvas[:, :, 0] = 0.05 + 0.11 * (1.0 - v_norm)
        canvas[:, :, 1] = 0.03 + 0.07 * (1.0 - v_norm)
        canvas[:, :, 2] = 0.02 + 0.05 * (1.0 - v_norm)
    else:
        # Rich Golden-Amber Volumetric Sunset Sky (warm amber R=0.88, G=0.52, B=0.16 so cyan-white letters never wash out!)
        cloud_f = (
            0.5 * np.sin(xx * 0.013 + yy * 0.020 + frame_idx * 0.02)
            + 0.3 * np.cos(xx * 0.029 - yy * 0.016)
            + 0.2 * np.sin(xx * 0.058 + yy * 0.042)
        )
        c_tex = np.clip((cloud_f + 0.5) * 0.55, 0.0, 1.0)
        canvas[:, :, 0] = 0.12 + 0.15 * (1.0 - v_norm) + 0.08 * c_tex
        canvas[:, :, 1] = 0.42 + 0.26 * (1.0 - v_norm) + 0.14 * c_tex
        canvas[:, :, 2] = 0.82 + 0.14 * (1.0 - v_norm) + 0.06 * c_tex

    rel_c = (c_centers - cam_p[None, :]) @ R_w2c.T
    depths = rel_c[:, 1]
    vis_mask = (depths > 2.5) & (depths < 145.0)
    vis_indices = np.nonzero(vis_mask)[0]
    order = vis_indices[np.argsort(-depths[vis_indices])]

    vis_q_verts = c_verts[order].reshape(-1, 3)
    u_all, v_all, d_all = project_3d_points(vis_q_verts, cam_p, R_w2c, fx, fy)
    u_q = u_all.reshape(-1, 4)
    v_q = v_all.reshape(-1, 4)
    d_q = d_all.reshape(-1, 4)

    in_scr = (
        (np.min(d_q, axis=1) > 1.2) &
        (np.max(u_q, axis=1) >= -80) & (np.min(u_q, axis=1) <= W + 80) &
        (np.max(v_q, axis=1) >= -80) & (np.min(v_q, axis=1) <= H + 80)
    )

    u_q = u_q[in_scr].astype(np.int32)
    v_q = v_q[in_scr].astype(np.int32)
    ord_in = order[in_scr]

    poly_canvas = (canvas * 255).astype(np.uint8)
    scan_z = ((frame_idx * 0.85) % 65.0)

    sun_dir = np.array([0.45, -0.55, 0.70], dtype=np.float32)
    base_pal = {
        1: (62, 52, 46),
        2: (28, 22, 18),
        3: (78, 52, 28),
        4: (140, 210, 255),
        5: (36, 28, 52),
        6: (32, 38, 48),
        7: (24, 42, 24),
        8: (68, 42, 18),
        9: (44, 42, 40),
    } if mode == "cyber_night" else {
        1: (48, 82, 130),
        2: (26, 40, 62),
        3: (65, 110, 165),
        4: (160, 225, 255),
        5: (42, 68, 115),
        6: (38, 62, 98),
        7: (32, 72, 48),
        8: (62, 98, 140),
        9: (45, 72, 105),
    }

    pts_stack = np.stack([u_q, v_q], axis=2)
    for k in range(len(ord_in)):
        q_i = ord_in[k]
        mat_id = int(c_mats[q_i])
        norm = c_normals[q_i]
        d_val = float(depths[q_i])
        shade = 0.55 + 0.45 * max(0.0, float(np.dot(norm, sun_dir)))
        fog = math.exp(-d_val / 115.0)
        b0, g0, r0 = base_pal.get(mat_id, (45, 45, 50))
        if mode == "cyber_night":
            col = (int(b0 * shade * fog + 14 * (1 - fog)), int(g0 * shade * fog + 9 * (1 - fog)), int(r0 * shade * fog + 6 * (1 - fog)))
        else:
            col = (int(b0 * shade * fog + 45 * (1 - fog)), int(g0 * shade * fog + 135 * (1 - fog)), int(r0 * shade * fog + 225 * (1 - fog)))

        poly = pts_stack[k]
        cv2.fillConvexPoly(poly_canvas, poly, col, cv2.LINE_AA)

        qz = float(c_centers[q_i, 2])
        if abs(qz - scan_z) < 4.5:
            edge_col = (255, 230, 90) if mode == "cyber_night" else (140, 235, 255)
            cv2.polylines(poly_canvas, [poly], True, edge_col, 1, cv2.LINE_AA)
        elif d_val < 75.0:
            edge_col = (min(255, col[0] + 22), min(255, col[1] + 18), min(255, col[2] + 16))
            cv2.polylines(poly_canvas, [poly], True, edge_col, 1, cv2.LINE_AA)

    canvas = poly_canvas.astype(np.float32) / 255.0

    # Project True 3D World-Space Glowing Skyscraper Windows & Bokeh Particles!
    wu, wv, wd = project_3d_points(win_3d_pts, cam_p, R_w2c, fx, fy)
    w_vis = (wd > 2.0) & (wd < 125.0) & (wu >= 0) & (wu < W) & (wv >= 0) & (wv < H)
    vis_w_idx = np.nonzero(w_vis)[0]

    win_u8 = np.zeros((H, W, 3), dtype=np.uint8)
    for wi in vis_w_idx:
        px, py, pz = int(wu[wi]), int(wv[wi]), float(wd[wi])
        col_f = win_3d_cols[wi]
        atten = min(1.0, 28.0 / max(pz, 8.0))
        rad = max(1, int(round(3.2 * (22.0 / max(pz, 10.0)))))
        c_u8 = (int(col_f[0] * 255 * atten), int(col_f[1] * 255 * atten), int(col_f[2] * 255 * atten))
        cv2.circle(win_u8, (px, py), rad, c_u8, -1, cv2.LINE_AA)

    win_layer = win_u8.astype(np.float32) / 255.0
    win_bloom = cv2.GaussianBlur(win_layer, (0, 0), sigmaX=4.5) * 1.15 + cv2.GaussianBlur(win_layer, (0, 0), sigmaX=14.0) * 0.75
    canvas = np.clip(canvas + win_layer * 0.90 + win_bloom, 0.0, 1.0)

    if mode == "golden_godrays":
        sun_3d = cam_p + np.array([0.0, 120.0, 28.0], dtype=np.float32)
        su, sv, _ = project_3d_points(sun_3d[None, :], cam_p, R_w2c, fx, fy)
        sx, sy = float(np.clip(su[0], 200, W - 200)), float(np.clip(sv[0], 80, H - 180))
        luma_src = np.clip((canvas[:, :, 2] - 0.55) * 2.0, 0.0, 1.0)
        godray = np.zeros((H, W), dtype=np.float32)
        for st in range(28):
            sc = 1.0 - 0.015 * st
            M_g = np.float32([[sc, 0, sx * (1.0 - sc)], [0, sc, sy * (1.0 - sc)]])
            godray += cv2.warpAffine(luma_src, M_g, (W, H)) * (0.94 ** st)
        godray /= 14.0
        canvas[:, :, 0] = np.clip(canvas[:, :, 0] + godray * 0.18, 0.0, 1.0)
        canvas[:, :, 1] = np.clip(canvas[:, :, 1] + godray * 0.52, 0.0, 1.0)
        canvas[:, :, 2] = np.clip(canvas[:, :, 2] + godray * 0.85, 0.0, 1.0)

    return canvas, cam_p, R_w2c, fx, fy


panel_1    = build_led_panel("1  ", "BILLBOARD // LED_MATRIX_01", 78, 34, 34, (1.0, 0.92, 0.52), (1.0, 0.75, 0.22), 6, 1, add_frame=True)
panel_12   = build_led_panel("12 ", "BILLBOARD // LED_MATRIX_01", 78, 34, 34, (1.0, 0.92, 0.52), (1.0, 0.75, 0.22), 6, 1, add_frame=True)
panel_123  = build_led_panel("123", "BILLBOARD // LED_MATRIX_01", 78, 34, 34, (1.0, 0.92, 0.52), (1.0, 0.75, 0.22), 6, 1, add_frame=True)
panel_chk  = build_led_panel("CHECKLIST", "MAX FEAT. CHROMEO // 116 BPM", 128, 22, 20, (0.98, 0.62, 0.96), (0.95, 0.25, 0.85), 5, 1, add_frame=False)
ring_3d_r  = build_3d_pixel_ring_plane(360, 6, (0.85, 0.96, 1.0), 68, crosshairs=True)
ring_3d_l  = build_3d_pixel_ring_plane(320, 6, (0.65, 0.78, 0.95), 32, crosshairs=False)

panel_two = build_led_panel("TWO", "SEQ // 02", 46, 20, 16, (0.95, 0.95, 0.98), (0.85, 0.75, 0.65), 5, 1, scanline=True, add_frame=True)
panel_of  = build_led_panel("OF EVERYTHING", "KINETIC_TYPE // SCANLINE", 135, 22, 16, (0.96, 0.96, 1.0), (0.75, 0.85, 1.0), 5, 1, scanline=True)
panel_you = build_led_panel("YOU", "", 52, 26, 21, (0.98, 0.98, 1.0), (0.85, 0.90, 1.0), 6, 1, scanline=True)
panel_des = build_led_panel("DESERVE", "SPECTRAL_DISPERSION // 6CH_RGB", 105, 26, 21, (1.0, 1.0, 1.0), (0.75, 0.55, 0.95), 6, 1, scanline=True, prism=True, add_frame=True)

panel_nd  = build_led_panel("NEED NO", "AXIS_X // +90 DEG", 95, 24, 18, (0.96, 0.95, 1.0), (0.85, 0.65, 0.45), 5, 0, add_frame=True)
panel_spc = build_led_panel("SPECIAL", "AXIS_Y // -80 DEG", 95, 24, 18, (0.96, 0.95, 1.0), (0.85, 0.65, 0.45), 5, 0, add_frame=True)
panel_occ = build_led_panel("OCCASION", "BARREL_ROLL // 360 DEG", 105, 24, 19, (0.94, 0.88, 1.0), (0.65, 0.42, 0.95), 5, 0, add_frame=True)

panel_gold_chk = build_led_panel("CHECKLIST", "CHORUS DROP // VOLUMETRIC GODRAYS", 125, 26, 21, (1.0, 0.96, 0.65), (1.0, 0.85, 0.25), 5, 0, add_frame=True)


def render_masterpiece_frame_60fps(seg_id, local_f, total_f, global_audio_f):
    rms, fft_bands = get_audio_telemetry_60fps(global_audio_f)
    u_t = local_f / max(1.0, float(total_f - 1))

    beat_phase = (global_audio_f % 31) / 31.0
    beat_pulse = math.exp(-((beat_phase * 5.5) ** 2))
    s_ramp = (
        (local_f // 31) + (1.0 - math.exp(-5.5 * beat_phase))
    ) / max(1.0, total_f / 31.0)
    s_prog = 0.55 * u_t + 0.45 * min(1.0, s_ramp)

    if seg_id == 1:
        cam_pos = (
            16.0 + 1.5 * math.sin(u_t * math.pi * 2.0),
            -48.0 + 20.0 * s_prog,
            28.5 + 4.5 * s_prog
        )
        pitch = 92.0 - 3.5 * s_prog
        roll = -5.0 * math.sin(u_t * math.pi * 3.0) + 4.0 * beat_pulse
        yaw = 1.5 * math.sin(u_t * math.pi * 2.0)
        canvas, cam_p, R_w2c, fx, fy = render_true_3d_city_pass(cam_pos, pitch, roll, yaw, 24.0, global_audio_f, beat_pulse, "cyber_night")

        active_p123 = panel_1 if u_t < 0.25 else (panel_12 if u_t < 0.52 else panel_123)
        canvas = warp_3d_plane_layer(
            canvas, active_p123,
            center_3d=(16.0, -14.0, 34.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
            width_3d=22.0, height_3d=11.0, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.05 + 0.35 * beat_pulse, dark_backing=0.72
        )
        # 3D Pixelated HUD Target Rings on Right & Bottom-Left of Billboard!
        canvas = warp_3d_plane_layer(
            canvas, ring_3d_r,
            center_3d=(25.5, -13.2, 34.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
            width_3d=11.0, height_3d=11.0, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.15
        )
        canvas = warp_3d_plane_layer(
            canvas, ring_3d_l,
            center_3d=(7.0, -13.2, 28.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
            width_3d=8.5, height_3d=8.5, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=0.95
        )
        canvas = warp_3d_plane_layer(
            canvas, panel_chk,
            center_3d=(16.0, -16.5, 25.0), right_vec=(1, 0, 0), up_vec=(0, 0.15, 1),
            width_3d=24.0, height_3d=5.8, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.05
        )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 01 // 3D LED MATRIX BILLBOARD",
            "ERA 01 // SWISS GRID 1957 x CYBER VOXEL",
            cam_pos, roll, rms, fft_bands, beat_pulse, "cyber_night"
        )

    elif seg_id == 2:
        cam_pos = (
            6.0 + 11.0 * s_prog,
            -38.0 + 25.0 * s_prog,
            39.0 - 3.5 * s_prog
        )
        pitch = 86.0 + 4.0 * s_prog
        roll = -7.0 + 14.0 * s_prog
        yaw = -8.0 + 10.0 * s_prog
        canvas, cam_p, R_w2c, fx, fy = render_true_3d_city_pass(cam_pos, pitch, roll, yaw, 24.0, global_audio_f, beat_pulse, "cyber_night")

        canvas = warp_3d_plane_layer(
            canvas, panel_two,
            center_3d=(2.5, -14.0, 42.5), right_vec=(1, 0.15, 0), up_vec=(0, 0, 1),
            width_3d=10.0, height_3d=5.0, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            dark_backing=0.55
        )
        if u_t >= 0.15:
            canvas = warp_3d_plane_layer(
                canvas, panel_of,
                center_3d=(11.5, -6.0, 39.0), right_vec=(1, 0.1, 0), up_vec=(0, 0, 1),
                width_3d=21.0, height_3d=5.0, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                dark_backing=0.55
            )
        if u_t >= 0.32:
            canvas = warp_3d_plane_layer(
                canvas, panel_you,
                center_3d=(7.5, -4.5, 33.5), right_vec=(1, 0.1, 0), up_vec=(0, 0, 1),
                width_3d=9.5, height_3d=5.2, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                dark_backing=0.55
            )
            g_shift = 0.65 * math.sin(local_f * 1.9) * (0.4 + beat_pulse)
            canvas = warp_3d_plane_layer(
                canvas, panel_des,
                center_3d=(21.5 + g_shift, -4.0, 33.5), right_vec=(1, 0.1, 0), up_vec=(0, 0, 1),
                width_3d=19.5, height_3d=5.5, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                intensity=1.15 + 0.35 * beat_pulse, dark_backing=0.65
            )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 03 // 6-CH SPECTRAL PRISM GLITCH",
            "ERA 02 // BAUHAUS OPTICS 1923 x RGB SPLIT",
            cam_pos, roll, rms, fft_bands, beat_pulse, "cyber_night"
        )

    elif seg_id == 3:
        cam_pos = (
            16.0,
            -36.0 + 28.0 * s_prog,
            44.0 - 4.0 * s_prog
        )
        pitch = 82.0 + 4.0 * math.sin(u_t * math.pi)
        roll = -15.0 + 210.0 * s_prog
        yaw = 0.0
        canvas, cam_p, R_w2c, fx, fy = render_true_3d_city_pass(cam_pos, pitch, roll, yaw, 22.0, global_audio_f, beat_pulse, "cyber_night")

        # Keep all 3 orthogonal 3D lyric planes tightly inside the central canyon (radius ~8 blocks from X=16, Z=41) so all 3 stay 100% framed during the 360 barrel roll!
        canvas = warp_3d_plane_layer(
            canvas, panel_nd,
            center_3d=(22.5, -2.0, 36.5), right_vec=(0.4, 0, -0.9), up_vec=(0.9, 0, 0.4),
            width_3d=14.5, height_3d=4.4, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            dark_backing=0.60
        )
        canvas = warp_3d_plane_layer(
            canvas, panel_spc,
            center_3d=(21.5, 3.0, 44.5), right_vec=(0.15, 0, -0.98), up_vec=(0.98, 0, 0.15),
            width_3d=14.5, height_3d=4.4, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            dark_backing=0.60
        )
        canvas = warp_3d_plane_layer(
            canvas, panel_occ,
            center_3d=(14.5, 6.0, 42.0), right_vec=(0.95, 0, -0.30), up_vec=(0.30, 0, 0.95),
            width_3d=17.5, height_3d=4.8, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.15 + 0.35 * beat_pulse, dark_backing=0.65
        )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 06 // 360 Z-AXIS BARREL ROLL CANYON",
            "ERA 03 // RUSSIAN CONSTRUCTIVISM 1921",
            cam_pos, roll, rms, fft_bands, beat_pulse, "cyber_night"
        )

    else:
        cam_pos = (
            16.0,
            -42.0 + 24.0 * s_prog,
            32.0 + 5.0 * s_prog
        )
        pitch = 92.0 + 2.0 * s_prog
        roll = 3.5 * math.sin(u_t * math.pi * 2.0)
        yaw = 0.0
        canvas, cam_p, R_w2c, fx, fy = render_true_3d_city_pass(cam_pos, pitch, roll, yaw, 24.0, global_audio_f, beat_pulse, "golden_godrays")

        canvas = warp_3d_plane_layer(
            canvas, panel_gold_chk,
            center_3d=(16.0, -6.0, 35.0), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
            width_3d=24.0, height_3d=6.2, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.18, dark_backing=0.72
        )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 08 // VOLUMETRIC GODRAYS CHORUS DROP",
            "ERA 04 // INTERNATIONAL TYPOGRAPHIC STYLE",
            cam_pos, roll, rms, fft_bands, beat_pulse, "golden_godrays"
        )

    if beat_pulse > 0.45:
        shift_px = int(round(4.0 * beat_pulse))
        if shift_px >= 1:
            M_r = np.float32([[1, 0, shift_px], [0, 1, 0]])
            M_b = np.float32([[1, 0, -shift_px], [0, 1, 0]])
            canvas[:, :, 2] = 0.65 * canvas[:, :, 2] + 0.35 * cv2.warpAffine(canvas[:, :, 2], M_r, (W, H))
            canvas[:, :, 0] = 0.65 * canvas[:, :, 0] + 0.35 * cv2.warpAffine(canvas[:, :, 0], M_b, (W, H))

    if local_f < 5:
        fl = ((5 - local_f) / 5.0) ** 1.8 * 0.75
        canvas = np.clip(canvas + fl, 0.0, 1.0)
    elif local_f >= total_f - 5:
        fl = ((local_f - (total_f - 6)) / 5.0) ** 1.8 * 0.75
        canvas = np.clip(canvas + fl, 0.0, 1.0)

    return (canvas * 255).astype(np.uint8)


if __name__ == "__main__":
    t_start = time.time()
    h1 = render_masterpiece_frame_60fps(1, 65, 120, 65)
    h2 = render_masterpiece_frame_60fps(2, 65, 120, 390)
    h3 = render_masterpiece_frame_60fps(3, 60, 120, 810)
    h4 = render_masterpiece_frame_60fps(4, 55, 120, 1220)

    row1 = np.hstack([cv2.resize(h1, (640, 360)), cv2.resize(h2, (640, 360))])
    row2 = np.hstack([cv2.resize(h3, (640, 360)), cv2.resize(h4, (640, 360))])
    sheet = np.vstack([row1, row2])
    sheet_path = output_dir / "Greenfield_LuBei_MotionDesign_60FPS_Styleframes.png"
    cv2.imwrite(str(sheet_path), sheet)
    print(f"Updated 4 Hero Styleframes rendered in {time.time() - t_start:.2f}s -> {sheet_path}")
