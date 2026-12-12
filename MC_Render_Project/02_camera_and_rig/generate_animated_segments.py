import os
import math
import subprocess
import cv2
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/02_camera_and_rig")
from cinematic_segment_compositor import (
    make_led_pixel_text_layer,
    draw_pixel_hud_ring,
    apply_3d_materials_and_volumetric_sky,
)

seg_base_dir = Path("/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/intermediate/segment_passes")
preview_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/03_local_vanilla_preview")
post_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/06_post_production")
output_dir = Path("/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/output")
bgm_path = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/reference_videos/AE男孩的第一个MC视频.mp4")
post_dir.mkdir(parents=True, exist_ok=True)

# Pre-build reusable LED text assets for fast 30fps segment animation rendering
txt_1 = make_led_pixel_text_layer("1  ", 78, 34, 34, (1.0, 0.92, 0.52), (1.0, 0.75, 0.22), 6, 1)
txt_12 = make_led_pixel_text_layer("12 ", 78, 34, 34, (1.0, 0.92, 0.52), (1.0, 0.75, 0.22), 6, 1)
txt_123 = make_led_pixel_text_layer("123", 78, 34, 34, (1.0, 0.92, 0.52), (1.0, 0.75, 0.22), 6, 1)
txt_chk_purple = make_led_pixel_text_layer("CHECKLIST", 128, 22, 20, (0.98, 0.62, 0.96), (0.95, 0.25, 0.85), 5, 1)

txt_two = make_led_pixel_text_layer("TWO", 46, 20, 16, (0.95, 0.95, 0.98), (0.85, 0.75, 0.65), 5, 1, True)
txt_of = make_led_pixel_text_layer("OF EVERYTHING", 135, 22, 16, (0.96, 0.96, 1.0), (0.75, 0.85, 1.0), 5, 1, True)
txt_you = make_led_pixel_text_layer("YOU", 52, 26, 21, (0.98, 0.98, 1.0), (0.85, 0.90, 1.0), 6, 1, True)
txt_des = make_led_pixel_text_layer("DESERVE", 105, 26, 21, (1.0, 1.0, 1.0), (0.75, 0.55, 0.95), 6, 1, True, True)

txt_occ = make_led_pixel_text_layer("OCCASION", 105, 24, 19, (0.94, 0.88, 1.0), (0.65, 0.42, 0.95), 5, 0)
txt_spc = make_led_pixel_text_layer("SPECIAL", 95, 24, 18, (0.96, 0.95, 1.0), (0.85, 0.65, 0.45), 5, 0)
txt_nd = make_led_pixel_text_layer("NEED NO", 95, 24, 18, (0.96, 0.95, 1.0), (0.85, 0.65, 0.45), 5, 0)

txt_chk_gold = make_led_pixel_text_layer("CHECKLIST", 125, 26, 21, (1.0, 0.98, 0.85), (0.88, 0.85, 0.35), 5, 0)

# Load and pre-process the rendered 3D keyframes for each segment
def load_3d_pass(f_no, mode="cyber_night", sun_xy=(560, 220)):
    p = seg_base_dir / f"base_f{f_no:04d}.png"
    bgr = cv2.imread(str(p))
    comp, bldg_mask, eff_sky = apply_3d_materials_and_volumetric_sky(bgr, mode=mode, sun_xy=sun_xy)
    return comp

def interp_3d_frames(f_list, total_out_frames, mode="cyber_night", sun_xy=(560, 220)):
    key_imgs = [load_3d_pass(fno, mode=mode, sun_xy=sun_xy) for fno in f_list]
    out_frames = []
    n_keys = len(key_imgs)
    for i in range(total_out_frames):
        pos = i / max(1, total_out_frames - 1) * (n_keys - 1)
        k0 = min(int(math.floor(pos)), n_keys - 1)
        k1 = min(k0 + 1, n_keys - 1)
        alpha = pos - k0
        # Apply speed-ramp S-curve easing between key poses
        smooth_a = alpha * alpha * (3.0 - 2.0 * alpha)
        blended = key_imgs[k0] * (1.0 - smooth_a) + key_imgs[k1] * smooth_a
        out_frames.append(blended)
    return out_frames

w, h = 1280, 720
fps = 30

# ==============================================================================
# SEGMENT 1: Shot 01 (0.00s - 3.50s -> 105 frames @ 30fps)
# Features: Dynamic 1 -> 12 -> 123 beat ignition, laser sweep, rotating HUD rings, camera punch-in on beat
# ==============================================================================
seg1_bases = interp_3d_frames([1, 6, 11, 16, 20, 25, 30], 75, mode="cyber_night")
seg1_frames = []
yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
center_focus = np.exp(-(((xx - w*0.5)/(w*0.36))**2 + ((yy - h*0.52)/(h*0.34))**2))[..., None]

for idx, base_f in enumerate(seg1_bases):
    t = idx / float(fps)
    blurred_bg = cv2.GaussianBlur(base_f, (0, 0), sigmaX=7.0)
    comp = base_f * center_focus + blurred_bg * (1.0 - center_focus)

    # Beat pulse zoom on beats (t=0.42s -> f=12, t=1.18s -> f=35, t=1.63s -> f=49)
    beat_pulse = 0.0
    for bt in [0.35, 1.05, 1.55]:
        if abs(t - bt) < 0.15:
            beat_pulse = max(beat_pulse, math.exp(-((t - bt) / 0.06) ** 2))

    # Billboard panel
    panel_layer = np.zeros_like(comp)
    pts_panel = np.array([[345, 250], [895, 225], [905, 495], [355, 510]], dtype=np.int32)
    cv2.fillPoly(panel_layer, [pts_panel], (0.07, 0.07, 0.10))
    cv2.polylines(panel_layer, [pts_panel], True, (0.42, 0.40, 0.50), 3, cv2.LINE_AA)
    comp = np.where(panel_layer > 0, comp * 0.20 + panel_layer, comp)

    # Sequential beat-synced LED ignition: "CHECKLIST" -> "1" -> "1 2" -> "1 2 3"
    if t < 0.85:
        active_123 = txt_1
    elif t < 1.45:
        active_123 = txt_12
    else:
        active_123 = txt_123

    th, tw, _ = active_123.shape
    src_pts = np.float32([[72, 60], [tw - 72, 60], [tw - 72, th - 60], [72, th - 60]])
    dst_pts = np.float32([[355, 240], [890, 220], [900, 515], [362, 530]])
    M_123 = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_123 = cv2.warpPerspective(active_123, M_123, (w, h))
    comp = np.clip(comp + warped_123 * (1.0 + 0.45 * beat_pulse), 0.0, 1.0)

    # CHECKLIST purple LED text
    ch, cw, _ = txt_chk_purple.shape
    src_c = np.float32([[60, 50], [cw - 60, 50], [cw - 60, ch - 50], [60, ch - 50]])
    dst_c = np.float32([[385, 565], [965, 562], [975, 675], [378, 672]])
    M_c = cv2.getPerspectiveTransform(src_c, dst_c)
    warped_chk = cv2.warpPerspective(txt_chk_purple, M_c, (w, h))
    comp = np.clip(comp + warped_chk, 0.0, 1.0)

    # Animated HUD Rings + sweeping purple laser beam
    comp = draw_pixel_hud_ring(comp, center_xy=(935, 335), radius=int(120 + 6 * math.sin(t * 6.0)), dot_pitch=6)
    comp = draw_pixel_hud_ring(comp, center_xy=(350, 520), radius=92, dot_pitch=6, color_bgr=(0.65, 0.75, 0.90), num_dots=28)

    laser_x = int(350 + (t / 2.5) * 620)
    flare = np.zeros_like(comp)
    cv2.line(flare, (0, 310), (350, 310), (1.0, 0.78, 0.30), 2)
    cv2.line(flare, (max(350, laser_x - 280), 410), (min(1020, laser_x + 80), 405), (0.95, 0.42, 0.92), 4)
    comp = np.clip(comp + cv2.GaussianBlur(flare, (0, 0), sigmaX=4.5), 0.0, 1.0)

    # Exit whip-zoom transition on last 5 frames
    if idx >= 70:
        flash = ((idx - 69) / 5.0) ** 2 * 0.65
        comp = np.clip(comp + flash, 0.0, 1.0)
    seg1_frames.append((comp * 255).astype(np.uint8))


# ==============================================================================
# SEGMENT 2: Shot 03 (5.60s - 7.77s -> 65 frames @ 30fps)
# Features: Progressive lyric pop-in (TWO -> OF EVERYTHING -> YOU DESERVE), RGB Prism Glitch jitter, Luma Flash out
# ==============================================================================
seg2_bases = interp_3d_frames([31, 38, 45, 52, 60], 65, mode="cyber_night")
seg2_frames = []

def paste_add(dst, layer, xc, yc, scale=1.0):
    if scale != 1.0:
        layer = cv2.resize(layer, (0, 0), fx=scale, fy=scale)
    lh, lw, _ = layer.shape
    x0, y0 = int(xc - lw // 2), int(yc - lh // 2)
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(w, x0 + lw), min(h, y0 + lh)
    lx1, ly1 = x1 - x0, y1 - y0
    lx2, ly2 = lx1 + (x2 - x1), ly1 + (y2 - y1)
    if x2 > x1 and y2 > y1:
        dst[y1:y2, x1:x2] = np.clip(dst[y1:y2, x1:x2] + layer[ly1:ly2, lx1:lx2], 0.0, 1.0)

for idx, base_f in enumerate(seg2_bases):
    t = idx / float(fps)
    comp = cv2.GaussianBlur(base_f, (0, 0), sigmaX=9.0)

    # "TWO" always present, slight parallax drift
    paste_add(comp, txt_two, 80 - idx * 0.4, 185)
    # "OF EVERYTHING" pops in at t >= 0.25s
    if t >= 0.20:
        pop_s = 1.0 + 0.25 * math.exp(-((t - 0.20) / 0.08) ** 2)
        paste_add(comp, txt_of, 435 - idx * 0.3, 302, scale=pop_s)
    # "YOU" pops in at t >= 0.70s
    if t >= 0.65:
        paste_add(comp, txt_you, 345, 392)
    # "DESERVE" rainbow prism glitch pops in at t >= 0.95s with horizontal glitch jitter!
    if t >= 0.90:
        jitter_x = int(8.0 * math.sin(idx * 1.9)) if (idx % 3 == 0) else 0
        paste_add(comp, txt_des, 765 + jitter_x, 392)

    # Luma Overexposure White/Gold Flash transition at the end of Shot 03 (matching Frame 0467 Luma=232!)
    if idx >= 57:
        luma_flash = ((idx - 56) / 8.0) ** 1.8 * 0.95
        comp = np.clip(comp * (1.0 + luma_flash) + luma_flash * np.array([0.75, 0.92, 1.0], dtype=np.float32), 0.0, 1.0)
    seg2_frames.append((comp * 255).astype(np.uint8))


# ==============================================================================
# SEGMENT 3: Shot 06 (12.10s - 16.35s -> 90 frames @ 30fps)
# Features: 360-deg Z-axis Dutch Roll inside skyscraper canyon + beat-synced orthogonal lyric ignition
# ==============================================================================
seg3_bases = interp_3d_frames([61, 68, 75, 82, 90, 100], 90, mode="cyber_night")
seg3_frames = []

for idx, base_f in enumerate(seg3_bases):
    t = idx / float(fps)
    # Dynamic speed-ramped spin blur (stronger on beat transitions at f=15, 42, 68)
    beat_spin = 1.0
    for bf in [15, 42, 68]:
        if abs(idx - bf) <= 5:
            beat_spin = 2.4
    spin_acc = np.zeros_like(base_f)
    for deg in [-1.5 * beat_spin, -0.75 * beat_spin, 0.0, 0.75 * beat_spin, 1.5 * beat_spin]:
        M_rot = cv2.getRotationMatrix2D((w/2, h/2), deg, 1.02)
        spin_acc += cv2.warpAffine(base_f, M_rot, (w, h)) / 5.0
    comp = spin_acc

    # Progressive Z-roll offset on lyrics so they rotate WITH the 3D canyon
    roll_delta = (idx - 45) * 0.45

    # 1) "NEED NO" ignites first (t >= 0.1s)
    w_nd_strength = 1.0 if t >= 0.15 else 0.25
    M_nd = cv2.getRotationMatrix2D((txt_nd.shape[1]/2, txt_nd.shape[0]/2), -65.0 + roll_delta, 1.0)
    M_nd[0, 2] += 1135 - txt_nd.shape[1]/2
    M_nd[1, 2] += 565 - txt_nd.shape[0]/2
    w_nd = cv2.warpAffine(txt_nd * w_nd_strength, M_nd, (w, h))

    # 2) "SPECIAL" ignites on beat 2 (t >= 0.75s)
    w_spc_strength = 1.15 if t >= 0.75 else 0.22
    M_spc = cv2.getRotationMatrix2D((txt_spc.shape[1]/2, txt_spc.shape[0]/2), -80.0 + roll_delta, 1.0)
    M_spc[0, 2] += 1055 - txt_spc.shape[1]/2
    M_spc[1, 2] += 125 - txt_spc.shape[0]/2
    w_spc = cv2.warpAffine(txt_spc * w_spc_strength, M_spc, (w, h))

    # 3) "OCCASION" ignites on beat 3 (t >= 1.45s)
    w_occ_strength = 1.25 if t >= 1.45 else 0.18
    M_occ = cv2.getRotationMatrix2D((txt_occ.shape[1]/2, txt_occ.shape[0]/2), -17.0 + roll_delta, 1.0)
    M_occ[0, 2] += 460 - txt_occ.shape[1]/2
    M_occ[1, 2] += 210 - txt_occ.shape[0]/2
    w_occ = cv2.warpAffine(txt_occ * w_occ_strength, M_occ, (w, h))

    comp = np.clip(comp + w_nd + w_spc + w_occ, 0.0, 1.0)

    # Golden Luma Flash transition on last 7 frames leading into Shot 08 Chorus Drop!
    if idx >= 82:
        gold_flash = ((idx - 81) / 8.0) ** 1.7 * 0.95
        comp = np.clip(comp + gold_flash * np.array([0.45, 0.85, 1.0], dtype=np.float32), 0.0, 1.0)
    seg3_frames.append((comp * 255).astype(np.uint8))


# ==============================================================================
# SEGMENT 4: Shot 08 (19.60s - 23.58s -> 75 frames @ 30fps)
# Features: Golden Volumetric Godrays Chorus Drop + Volumetric Clouds + Pulsing CHECKLIST
# ==============================================================================
seg4_bases = interp_3d_frames([101, 108, 115, 122, 130], 75, mode="golden_godrays", sun_xy=(560, 220))
seg4_frames = []

for idx, base_f in enumerate(seg4_bases):
    t = idx / float(fps)
    comp = base_f.copy()

    # Smooth decay from opening Golden Luma Flash
    if idx < 6:
        open_flash = ((6 - idx) / 6.0) ** 1.8 * 0.65
        comp = np.clip(comp + open_flash * np.array([0.45, 0.85, 1.0], dtype=np.float32), 0.0, 1.0)

    # Chorus beat-synced breathing scale on CHECKLIST
    scale_pulse = 1.0 + 0.06 * math.sin(t * 2.0 * math.pi * (116.0 / 60.0))
    scaled_chk = cv2.resize(txt_chk_gold, (0, 0), fx=scale_pulse, fy=scale_pulse)
    ch, cw, _ = scaled_chk.shape
    x0 = (w - cw) // 2 - 40
    y0 = 360 - ch // 2
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(w, x0 + cw), min(h, y0 + ch)
    sub = scaled_chk[:y2-y1, :x2-x1]
    txt_intensity = np.max(sub, axis=2, keepdims=True)
    comp[y1:y2, x1:x2] = comp[y1:y2, x1:x2] * (1.0 - txt_intensity * 0.55) + sub * 0.95
    seg4_frames.append((np.clip(comp, 0.0, 1.0) * 255).astype(np.uint8))


def write_segment_mp4(frames, out_path, audio_start_sec):
    tmp_raw = "/tmp/seg_raw.mp4"
    vw = cv2.VideoWriter(tmp_raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for fr in frames:
        vw.write(fr)
    vw.release()
    dur = len(frames) / float(fps)
    subprocess.run([
        "ffmpeg", "-y",
        "-i", tmp_raw,
        "-ss", str(audio_start_sec), "-t", str(dur), "-i", str(bgm_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest",
        str(out_path)
    ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Exported beat-synced segment video: {out_path.name} ({out_path.stat().st_size / 1024:.1f} KB)")

write_segment_mp4(seg1_frames, post_dir / "Seg01_Shot01_LED_Billboard_123.mp4", 0.00)
write_segment_mp4(seg2_frames, post_dir / "Seg02_Shot03_CyberGlitch_YouDeserve.mp4", 5.60)
write_segment_mp4(seg3_frames, post_dir / "Seg03_Shot06_DutchRoll360_Canyon.mp4", 12.10)
write_segment_mp4(seg4_frames, post_dir / "Seg04_Shot08_GoldenGodrays_Drop.mp4", 19.60)

# Also assemble the combined 4-Segment Master Preview Video with continuous BGM
all_frames = seg1_frames + seg2_frames + seg3_frames + seg4_frames
master_mp4 = output_dir / "Greenfield_Checklist_4Segments_Animated_Preview.mp4"
write_segment_mp4(all_frames, master_mp4, 0.00)
