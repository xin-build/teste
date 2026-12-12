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
from post_compose_zbuffer_60fps import shade_zbuffer_rgba_frame

frames_dir = Path("/tmp/blender_zbuffer_frames")
post_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/06_post_production")
output_dir = Path("/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/output")
bgm_video = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/reference_videos/AE男孩的第一个MC视频.mp4")

with open(frames_dir / "frame_meta.json") as jf:
    frame_meta = json.load(jf)

# ==============================================================================
# Anti-Motion-Sickness "Hold & Snap" (定格-瞬推-锁死) Beat-Synced Step Curve
# Exact 60.00 FPS measured audio beat frames per 120-frame (2.00s) segment:
# - Seg 1 (audio 0.00s..2.00s): beats at local_60 = [25, 55, 71, 98]
# - Seg 2 (audio 5.60s..7.60s): beats at local_60 = [26, 40, 85, 113]
# - Seg 3 (audio 12.10s..14.10s): beats at local_60 = [1, 30, 74, 108]
# - Seg 4 (audio 19.60s..21.60s): beats at local_60 = [19, 48, 66, 92]
# ==============================================================================
SEG_EXACT_BEATS = {
    1: [25, 55, 71, 98],
    2: [26, 40, 85, 113],
    3: [1, 30, 74, 108],
    4: [19, 48, 66, 92],
}

def build_hold_and_snap_curve(beat_list, n_frames=120):
    """
    构建专业动态设计级「Hold & Snap（拍间稳如脚架，拍点 5 帧干脆推进并锁死）」运动曲线：
    - 拍间速度仅占 12%（缓慢平稳呼吸，杜绝晕 3D）
    - 在实测音频重拍帧 beat_list 处，通过宽度仅 2.2 帧的窄高斯脉冲完成干脆利落的卡点推镜
    - 返回：(pos_curve [0..1], snap_impulse [0..1])
    """
    f_arr = np.arange(n_frames, dtype=np.float64)
    v = np.full(n_frames, 0.08, dtype=np.float64)
    snap_env = np.zeros(n_frames, dtype=np.float64)
    for bf in beat_list:
        pulse = np.exp(-0.5 * ((f_arr - bf) / 2.1) ** 2)
        v += 2.60 * pulse
        snap_env = np.maximum(snap_env, pulse)
    s = np.cumsum(v)
    s = (s - s[0]) / max(1e-9, s[-1] - s[0])
    return s, snap_env

HOLD_SNAP_TABLE = {seg_id: build_hold_and_snap_curve(b_list) for seg_id, b_list in SEG_EXACT_BEATS.items()}


def process_anti_dizzy_frame_60fps(out_idx):
    seg_id = (out_idx // 120) + 1
    local_60 = out_idx % 120

    s_curve, snap_env = HOLD_SNAP_TABLE[seg_id]
    s_prog = float(s_curve[local_60])
    beat_snap = float(snap_env[local_60])

    # For Seg 3 (Shot 06), restrict camera roll range to a comfortable 28% of the Blender path (max 45 deg step tilt, ZERO 200-deg nausea spin!)
    path_span = 22.0 if seg_id == 3 else 58.0
    b_pos = (seg_id - 1) * 60 + 1 + s_prog * path_span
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
    # CRITICAL ANTI-3D-SICKNESS FIX: Lock Roll = 0.0 deg in Seg 1, 2, 4 (zero drunken swaying!),
    # and use a clean 3-step locked Dutch angle in Seg 3!
    rot_x = m0["rot"][0] * (1.0 - frac) + m1["rot"][0] * frac
    rot_z = m0["rot"][2] * (1.0 - frac) + m1["rot"][2] * frac
    if seg_id == 3:
        rot_y = s_prog * 42.0  # Clean, controlled 42-deg step tilt synced to beats
    else:
        rot_y = 0.0  # 100% level horizon! Zero nausea!

    audio_f0_map = {1: 0, 2: 336, 3: 726, 4: 1176}
    global_audio_f = audio_f0_map[seg_id] + local_60
    rms, fft_bands = get_audio_telemetry_60fps(global_audio_f)

    focal_mm = 24.0
    mode = "golden_godrays" if seg_id == 4 else "cyber_night"
    cam_p, R_w2c, fx, fy = build_camera_matrix(loc, rot_x, rot_y, rot_z, focal_mm)

    canvas = shade_zbuffer_rgba_frame(rgba_u8, mode, global_audio_f, cam_p, R_w2c, fx, fy, beat_snap)

    # Scale punch on the 3D typography planes on exact beat_snap frames (Scale Overshoot 1.0 -> 1.12 on beat!)
    scale_punch = 1.0 + 0.12 * beat_snap

    if seg_id == 1:
        # Exact beat-synced ignition:
        # Beat 1 (f=25, 0.417s "CHECK-"): "1" ignites
        # Beat 3 (f=71, 1.183s "ONE"): "1 2" ignites
        # Beat 4 (f=98, 1.633s "TWO"): "1 2 3" ignites
        if local_60 >= 25:
            active_p123 = panel_1 if local_60 < 71 else (panel_12 if local_60 < 98 else panel_123)
            canvas = warp_3d_plane_layer(
                canvas, active_p123,
                center_3d=(16.0, -14.0, 34.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
                width_3d=22.0 * scale_punch, height_3d=11.0 * scale_punch,
                cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                intensity=1.08 + 0.35 * beat_snap, dark_backing=0.75
            )
        if local_60 >= 55:
            canvas = warp_3d_plane_layer(
                canvas, ring_3d_r,
                center_3d=(25.5, -13.2, 34.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
                width_3d=11.0 * scale_punch, height_3d=11.0 * scale_punch,
                cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                intensity=1.15
            )
        canvas = warp_3d_plane_layer(
            canvas, panel_chk,
            center_3d=(16.0, -16.5, 25.0), right_vec=(1, 0, 0), up_vec=(0, 0.15, 1),
            width_3d=24.0, height_3d=5.8, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.05 + 0.25 * beat_snap
        )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 01 // HOLD-AND-SNAP BEAT SYNC",
            "ERA 01 // SWISS GRID 1957 x CYBER VOXEL",
            loc, rot_y, rms, fft_bands, beat_snap, "cyber_night"
        )

    elif seg_id == 2:
        # Exact vocal beats: f=26 ("TWO"), f=40 ("OF EVERYTHING"), f=85 ("YOU"), f=113 ("DESERVE")
        if local_60 >= 10:
            canvas = warp_3d_plane_layer(
                canvas, panel_two,
                center_3d=(4.0, -14.0, 41.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
                width_3d=10.0, height_3d=5.0, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                dark_backing=0.60
            )
        if local_60 >= 26:
            canvas = warp_3d_plane_layer(
                canvas, panel_of,
                center_3d=(13.5, -6.0, 38.5), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
                width_3d=21.0 * scale_punch, height_3d=5.0 * scale_punch,
                cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                dark_backing=0.60
            )
        if local_60 >= 65:
            canvas = warp_3d_plane_layer(
                canvas, panel_you,
                center_3d=(8.5, -4.5, 33.0), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
                width_3d=9.5, height_3d=5.2, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                dark_backing=0.60
            )
        if local_60 >= 85:
            canvas = warp_3d_plane_layer(
                canvas, panel_des,
                center_3d=(22.0, -4.0, 33.0), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
                width_3d=19.5 * scale_punch, height_3d=5.5 * scale_punch,
                cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                intensity=1.18 + 0.35 * beat_snap, dark_backing=0.70
            )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 03 // 6-CH SPECTRAL PRISM GLITCH",
            "ERA 02 // BAUHAUS OPTICS 1923 x RGB SPLIT",
            loc, rot_y, rms, fft_bands, beat_snap, "cyber_night"
        )

    elif seg_id == 3:
        # Exact vocal beats: f=1 ("NEED NO"), f=30 ("SPECIAL"), f=74 ("OCCASION")
        canvas = warp_3d_plane_layer(
            canvas, panel_nd,
            center_3d=(21.5, -4.0, 36.5), right_vec=(0.86, 0, -0.50), up_vec=(0.50, 0, 0.86),
            width_3d=14.5, height_3d=4.4, cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            dark_backing=0.65
        )
        if local_60 >= 30:
            canvas = warp_3d_plane_layer(
                canvas, panel_spc,
                center_3d=(20.5, 1.0, 43.0), right_vec=(0.50, 0, -0.86), up_vec=(0.86, 0, 0.50),
                width_3d=14.5 * scale_punch, height_3d=4.4 * scale_punch,
                cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                dark_backing=0.65
            )
        if local_60 >= 74:
            canvas = warp_3d_plane_layer(
                canvas, panel_occ,
                center_3d=(14.5, 5.0, 41.0), right_vec=(0.95, 0, -0.30), up_vec=(0.30, 0, 0.95),
                width_3d=17.5 * scale_punch, height_3d=4.8 * scale_punch,
                cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
                intensity=1.18 + 0.35 * beat_snap, dark_backing=0.70
            )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 06 // STEP-LOCKED CONSTRUCTIVIST CANYON",
            "ERA 03 // RUSSIAN CONSTRUCTIVISM 1921",
            loc, rot_y, rms, fft_bands, beat_snap, "cyber_night"
        )

    else:
        # Exact Chorus Drop Beat at f=19 (19.917s "CHECKLIST!") + f=48 ("1") + f=66 ("2") + f=92 ("3")
        canvas = warp_3d_plane_layer(
            canvas, panel_gold_chk,
            center_3d=(16.0, -6.0, 35.0), right_vec=(1, 0, 0), up_vec=(0, 0, 1),
            width_3d=24.0 * scale_punch, height_3d=6.2 * scale_punch,
            cam_pos=cam_p, R_w2c=R_w2c, fx=fx, fy=fy,
            intensity=1.18 + 0.30 * beat_snap, dark_backing=0.75
        )
        canvas = apply_lubei_design_history_hud(
            canvas, global_audio_f,
            "SHOT 08 // VOLUMETRIC GODRAYS CHORUS DROP",
            "ERA 04 // INTERNATIONAL TYPOGRAPHIC STYLE",
            loc, rot_y, rms, fft_bands, beat_snap, "golden_godrays"
        )

    # Crisp Beat-Flash Accent (subtle +18% border glow on exact beat_snap peak so every drum hit is visually felt!)
    if beat_snap > 0.15:
        canvas = np.clip(canvas * (1.0 + 0.18 * beat_snap), 0.0, 1.0)

    if local_60 < 5:
        fl = ((5 - local_60) / 5.0) ** 2.0 * 0.65
        canvas = np.clip(canvas + fl, 0.0, 1.0)
    elif local_60 >= 115:
        fl = ((local_60 - 114) / 5.0) ** 2.0 * 0.65
        canvas = np.clip(canvas + fl, 0.0, 1.0)

    return (canvas * 255).astype(np.uint8)


if __name__ == "__main__":
    t0 = time.time()
    print("Rendering 480 Anti-3D-Sickness Hold-and-Snap Beat-Synced 60.00 FPS frames...")
    with Pool(processes=2) as pool:
        all_frames = pool.map(process_anti_dizzy_frame_60fps, list(range(480)), chunksize=20)
    print(f"Rendered 480 Hold-and-Snap frames in {time.time() - t0:.2f}s!")

    seg_specs = [
        (1, 0,   120, 0.00,  "Seg01_Shot01_60FPS_Master.mp4"),
        (2, 120, 240, 5.60,  "Seg02_Shot03_60FPS_Master.mp4"),
        (3, 240, 360, 12.10, "Seg03_Shot06_60FPS_Master.mp4"),
        (4, 360, 480, 19.60, "Seg04_Shot08_60FPS_Master.mp4"),
    ]
    seg_mp4_paths = []
    for seg_id, i0, i1, audio_sec, fname in seg_specs:
        tmp_v = f"/tmp/hs_seg_{seg_id}.mp4"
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

    concat_list = "/tmp/concat_hs_60fps.txt"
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
    print("Exported Hold-and-Snap Anti-3D-Sickness 60.00 FPS Showreel:", showreel_out)
