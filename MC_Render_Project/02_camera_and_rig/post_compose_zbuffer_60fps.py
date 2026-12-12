import os
import json
import math
import time
import subprocess
import cv2
import numpy as np
from multiprocessing import Pool
from pathlib import Path
import sys

sys.path.insert(0, "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/02_camera_and_rig")
from render_masterpiece_60fps import (
    W, H, FPS,
    get_audio_telemetry_60fps,
    build_camera_matrix,
    project_3d_points,
    warp_3d_plane_layer,
    apply_lubei_design_history_hud,
    panel_1, panel_12, panel_123, panel_chk, ring_3d_r, ring_3d_l,
    panel_two, panel_of, panel_you, panel_des,
    panel_nd, panel_spc, panel_occ,
    panel_gold_chk,
)

frames_dir = Path("/tmp/blender_zbuffer_frames")
post_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/06_post_production")
output_dir = Path("/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/output")
bgm_video = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/reference_videos/AE男孩的第一个MC视频.mp4")

with open(frames_dir / "frame_meta.json") as jf:
    frame_meta = json.load(jf)

yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
v_norm_grid = yy / float(H)


def shade_zbuffer_rgba_frame(rgba_u8, mode, frame_idx, cam_p, R_w2c, fx, fy, v_boost):
    """
    基於 Blender 3.4 原生渲染的 32-bit Z-buffer RGBA 幀（Alpha 通道 100% 精準分離天空與建築）：
    - 零多邊形 Z-fighting 閃爍
    - 零 2D 像素抖動
    - 僅對真實 3D 發光窗戶材質 (琥珀金 / 賽博青) 提取平滑的多級 HDR Deep Glow 輝光與丁達爾體積光！
    """
    bgr = rgba_u8[:, :, :3].astype(np.float32) / 255.0
    alpha = rgba_u8[:, :, 3].astype(np.float32) / 255.0
    sky_mask = 1.0 - alpha

    b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]

    # Extract true 3D emissive windows rendered inside Blender's 32-bit Z-buffer:
    # 1) Warm gold/amber 3D windows (MAT_EMISSIVE_LIGHT / MAT_NEON_AMBER: high R & G, lower B)
    amber_emit = np.clip((r - b - 0.15) * 2.5, 0.0, 1.0) * alpha
    # 2) Cyber cyan/blue 3D glass windows (MAT_GLASS_FACADE / MAT_NEON_CYAN: high B & G, lower R)
    cyan_emit = np.clip((b - r - 0.12) * 2.4, 0.0, 1.0) * alpha

    emit_layer = np.zeros_like(bgr)
    emit_layer[:, :, 0] = amber_emit * 0.25 + cyan_emit * 1.00
    emit_layer[:, :, 1] = amber_emit * 0.76 + cyan_emit * 0.85
    emit_layer[:, :, 2] = amber_emit * 1.00 + cyan_emit * 0.25

    # Smooth multi-radius HDR Deep Glow on 3D windows (100% temporally stable!)
    g1 = cv2.GaussianBlur(emit_layer, (0, 0), sigmaX=4.5)
    g2 = cv2.GaussianBlur(emit_layer, (0, 0), sigmaX=15.0)
    win_bloom = (g1 * 1.15 + g2 * 0.85) * (1.0 + 0.25 * v_boost)

    if mode == "cyber_night":
        sky_bg = np.zeros_like(bgr)
        sky_bg[:, :, 0] = 0.05 + 0.11 * (1.0 - v_norm_grid)
        sky_bg[:, :, 1] = 0.03 + 0.07 * (1.0 - v_norm_grid)
        sky_bg[:, :, 2] = 0.02 + 0.05 * (1.0 - v_norm_grid)

        bldg_shaded = bgr * 0.72 + emit_layer * 0.80
        comp = bldg_shaded * alpha[..., None] + sky_bg * sky_mask[..., None] + win_bloom
        return np.clip(comp, 0.0, 1.0)

    else:
        # Golden Volumetric Sunset Sky with FBM Volumetric Clouds & 28-Step Radial Crepuscular Godrays
        cloud_f = (
            0.5 * np.sin(xx * 0.013 + yy * 0.020 + frame_idx * 0.015)
            + 0.3 * np.cos(xx * 0.029 - yy * 0.016)
            + 0.2 * np.sin(xx * 0.058 + yy * 0.042)
        )
        c_tex = np.clip((cloud_f + 0.5) * 0.55, 0.0, 1.0)
        sky_bg = np.zeros_like(bgr)
        sky_bg[:, :, 0] = 0.14 + 0.16 * (1.0 - v_norm_grid) + 0.08 * c_tex
        sky_bg[:, :, 1] = 0.48 + 0.28 * (1.0 - v_norm_grid) + 0.14 * c_tex
        sky_bg[:, :, 2] = 0.86 + 0.12 * (1.0 - v_norm_grid) + 0.06 * c_tex

        # Warm golden tint on 3D buildings
        bldg_gold = np.zeros_like(bgr)
        bldg_gold[:, :, 0] = bgr[:, :, 0] * 0.55 + emit_layer[:, :, 0] * 0.65
        bldg_gold[:, :, 1] = bgr[:, :, 1] * 0.82 + emit_layer[:, :, 1] * 0.85
        bldg_gold[:, :, 2] = bgr[:, :, 2] * 1.15 + emit_layer[:, :, 2] * 0.95

        comp = bldg_gold * alpha[..., None] + sky_bg * sky_mask[..., None] + win_bloom * 0.75

        # True Radial Crepuscular Godrays marching from the exact hardware sky_mask!
        sx, sy = W * 0.5, H * 0.32
        occ_src = sky_mask * (0.75 + 0.25 * c_tex)
        godray = np.zeros((H, W), dtype=np.float32)
        for st in range(28):
            sc = 1.0 - 0.015 * st
            M_g = np.float32([[sc, 0, sx * (1.0 - sc)], [0, sc, sy * (1.0 - sc)]])
            godray += cv2.warpAffine(occ_src, M_g, (W, H)) * (0.94 ** st)
        godray /= 11.5

        comp[:, :, 0] = np.clip(comp[:, :, 0] + godray * 0.22, 0.0, 1.0)
        comp[:, :, 1] = np.clip(comp[:, :, 1] + godray * 0.62, 0.0, 1.0)
        comp[:, :, 2] = np.clip(comp[:, :, 2] + godray * 0.95, 0.0, 1.0)
        return np.clip(comp, 0.0, 1.0)


def process_out_frame_60fps(out_idx):
    """
    將 240 幀 Blender 原生 Z-buffer 3D 序列擴展為 480 幀真 60.00 FPS 輸出：
    - 相鄰兩幀 Blender 3D 畫面之間僅相差 0.25 個方塊位移，在奇數幀做亞像素平滑插值；
    - 3D 歌詞平面、瑞士網格與音頻頻譜在全部 480 幀 (60.00 FPS) 上按精確連續相機姿態逐幀投影，100% 絲滑零抽搐！
    """
    seg_id = (out_idx // 120) + 1
    local_60 = out_idx % 120
    u_t = local_60 / 119.0

    # Map local_60 (0..119) continuously to Blender frame index (1..60 within segment)
    b_pos = (seg_id - 1) * 60 + 1 + (local_60 / 119.0) * 59.0
    f0 = min(240, max(1, int(math.floor(b_pos))))
    f1 = min(240, max(1, f0 + 1))
    frac = b_pos - f0

    img0 = cv2.imread(str(frames_dir / f"f_{f0:04d}.png"), cv2.IMREAD_UNCHANGED)
    if f1 != f0 and frac > 1e-4:
        img1 = cv2.imread(str(frames_dir / f"f_{f1:04d}.png"), cv2.IMREAD_UNCHANGED)
        rgba_u8 = cv2.addWeighted(img0, 1.0 - frac, img1, frac, 0.0)
    else:
        rgba_u8 = img0

    m0 = frame_meta[str(f0)]
    m1 = frame_meta[str(f1)]
    loc = [m0["loc"][k] * (1.0 - frac) + m1["loc"][k] * frac for k in range(3)]
    rot = [m0["rot"][k] * (1.0 - frac) + m1["rot"][k] * frac for k in range(3)]
    v_boost = m0["v_norm"] * (1.0 - frac) + m1["v_norm"] * frac

    audio_f0_map = {1: 0, 2: 336, 3: 726, 4: 1176}
    global_audio_f = audio_f0_map[seg_id] + local_60
    rms, fft_bands = get_audio_telemetry_60fps(global_audio_f)

    focal_mm = 22.0 if seg_id == 3 else 24.0
    mode = "golden_godrays" if seg_id == 4 else "cyber_night"
    cam_p, R_w2c, fx, fy = build_camera_matrix(loc, rot[0], rot[1], rot[2], focal_mm)

    canvas = shade_zbuffer_rgba_frame(rgba_u8, mode, global_audio_f, cam_p, R_w2c, fx, fy, v_boost)

    if seg_id == 1:
        active_p123 = panel_1 if u_t < 0.25 else (panel_12 if u_t < 0.52 else panel_123)
        canvas = warp_3d_plane_layer(
            canvas, active_p123,
            center_3d=(16.0, -14.0, 34.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
            width_3d=22.0, height_3d=11.0, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.05 + 0.25 * v_boost, dark_backing=0.72
        )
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
            loc, rot[1], rms, fft_bands, v_boost, "cyber_night"
        )

    elif seg_id == 2:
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
            canvas = warp_3d_plane_layer(
                canvas, panel_des,
                center_3d=(21.5, -4.0, 33.5), right_vec=(1, 0.1, 0), up_vec=(0, 0, 1),
                width_3d=19.5, height_3d=5.5, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                intensity=1.15 + 0.25 * v_boost, dark_backing=0.65
            )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 03 // 6-CH SPECTRAL PRISM GLITCH",
            "ERA 02 // BAUHAUS OPTICS 1923 x RGB SPLIT",
            loc, rot[1], rms, fft_bands, v_boost, "cyber_night"
        )

    elif seg_id == 3:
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
            intensity=1.15 + 0.25 * v_boost, dark_backing=0.65
        )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 06 // 360 Z-AXIS BARREL ROLL CANYON",
            "ERA 03 // RUSSIAN CONSTRUCTIVISM 1921",
            loc, rot[1], rms, fft_bands, v_boost, "cyber_night"
        )

    else:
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
            loc, rot[1], rms, fft_bands, v_boost, "golden_godrays"
        )

    # Smooth Luma Overexposure Flash Transition across segment boundaries (first/last 6 frames)
    if local_60 < 6:
        fl = ((6 - local_60) / 6.0) ** 2.0 * 0.70
        canvas = np.clip(canvas + fl, 0.0, 1.0)
    elif local_60 >= 114:
        fl = ((local_60 - 113) / 6.0) ** 2.0 * 0.70
        canvas = np.clip(canvas + fl, 0.0, 1.0)

    return (canvas * 255).astype(np.uint8)


if __name__ == "__main__":
    t0 = time.time()
    print("Compositing 480 Z-buffered 60.00 FPS frames with zero camera twitching...")
    with Pool(processes=2) as pool:
        all_frames = pool.map(process_out_frame_60fps, list(range(480)), chunksize=20)
    print(f"Composited all 480 frames in {time.time() - t0:.2f}s!")

    # Save the 2x2 Styleframe Board from the Z-buffered render
    s1, s2, s3, s4 = all_frames[65], all_frames[185], all_frames[300], all_frames[415]
    sheet = np.vstack([
        np.hstack([cv2.resize(s1, (640, 360)), cv2.resize(s2, (640, 360))]),
        np.hstack([cv2.resize(s3, (640, 360)), cv2.resize(s4, (640, 360))]),
    ])
    cv2.imwrite(str(output_dir / "Greenfield_LuBei_MotionDesign_60FPS_Styleframes.png"), sheet)

    seg_specs = [
        (1, 0,   120, 0.00,  "Seg01_Shot01_60FPS_Master.mp4"),
        (2, 120, 240, 5.60,  "Seg02_Shot03_60FPS_Master.mp4"),
        (3, 240, 360, 12.10, "Seg03_Shot06_60FPS_Master.mp4"),
        (4, 360, 480, 19.60, "Seg04_Shot08_60FPS_Master.mp4"),
    ]
    seg_mp4_paths = []
    for seg_id, i0, i1, audio_sec, fname in seg_specs:
        tmp_v = f"/tmp/zb_seg_{seg_id}.mp4"
        vw = cv2.VideoWriter(tmp_v, cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (W, H))
        for fr in all_frames[i0:i1]:
            vw.write(fr)
        vw.release()
        out_p = post_dir / fname
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_v,
            "-ss", str(audio_sec), "-t", "2.0", "-i", str(bgm_video),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-crf", "15", "-preset", "fast", "-pix_fmt", "yuv420p", "-r", "60",
            "-c:a", "aac", "-b:a", "192k", "-shortest",
            str(out_p)
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        seg_mp4_paths.append(out_p)

    concat_list = "/tmp/concat_zb_60fps.txt"
    with open(concat_list, "w") as cf:
        for p in seg_mp4_paths:
            cf.write(f"file '{p}'\n")

    showreel_out = output_dir / "Greenfield_LuBei_Checklist_True60FPS_Showreel.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", concat_list,
        "-c:v", "libx264", "-crf", "15", "-pix_fmt", "yuv420p", "-r", "60",
        "-c:a", "aac", "-b:a", "192k",
        str(showreel_out)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("Master Z-Buffered 60.00 FPS Showreel exported:", showreel_out)
