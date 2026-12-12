import os
import math
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

seg_base_dir = Path("/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/intermediate/segment_passes")
ref_seg_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/reference_videos/segments")
preview_dir = Path("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/03_local_vanilla_preview")
output_dir = Path("/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/output")


def make_led_pixel_text_layer(text, grid_w, grid_h, font_size, fg_bgr, glow_bgr, dot_pitch=6, dot_gap=1, scanline_only=False, rainbow_prism=False):
    pad_g = 12
    full_gw = grid_w + pad_g * 2
    full_gh = grid_h + pad_g * 2

    pil_img = Image.new("L", (full_gw, full_gh), 0)
    draw = ImageDraw.Draw(pil_img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    tx = (full_gw - tw) // 2 - bbox[0]
    ty = (full_gh - th) // 2 - bbox[1]
    draw.text((tx, ty), text, fill=255, font=font)
    mask_small = (np.array(pil_img) > 105).astype(np.uint8)

    out_h, out_w = full_gh * dot_pitch, full_gw * dot_pitch
    canvas = np.zeros((out_h, out_w, 3), dtype=np.float32)
    up_mask = np.repeat(np.repeat(mask_small, dot_pitch, axis=0), dot_pitch, axis=1).astype(np.float32)

    grille = np.ones((out_h, out_w), dtype=np.float32)
    if scanline_only:
        for r in range(out_h):
            if (r % dot_pitch) in (0, 1):
                grille[r, :] = 0.04
    else:
        for g in range(dot_gap):
            grille[g::dot_pitch, :] = 0.06
            grille[:, g::dot_pitch] = 0.06

    led_core = up_mask * grille

    if rainbow_prism:
        # Crisp 6-band rainbow spectral prism without white-out saturation
        shifts = [
            (-16, (0.08, 0.12, 0.95)),  # Red (BGR)
            (-10, (0.08, 0.72, 0.95)),  # Orange-Yellow
            (-3,  (0.18, 0.92, 0.25)),  # Vivid Green
            (+4,  (0.95, 0.88, 0.12)),  # Cyan
            (+11, (0.95, 0.30, 0.18)),  # Royal Blue
            (+17, (0.88, 0.18, 0.90)),  # Magenta
        ]
        for dx, col_bgr in shifts:
            M = np.float32([[1, 0, dx], [0, 1, 0]])
            shifted = cv2.warpAffine(led_core, M, (out_w, out_h))
            for c in range(3):
                canvas[:, :, c] = np.maximum(canvas[:, :, c], shifted * col_bgr[c] * 0.95)
        # Keep scanline dark slots crisp
        canvas *= grille[..., None]
        g1 = cv2.GaussianBlur(canvas, (0, 0), sigmaX=3.5)
        g2 = cv2.GaussianBlur(canvas, (0, 0), sigmaX=12.0)
        return np.clip(canvas * 1.15 + g1 * 0.45 + g2 * 0.30, 0.0, 1.0)
    else:
        for c in range(3):
            canvas[:, :, c] = led_core * fg_bgr[c] + (up_mask * (1.0 - grille)) * (glow_bgr[c] * 0.28)
        glow_layer = np.zeros_like(canvas)
        for c in range(3):
            glow_layer[:, :, c] = up_mask * glow_bgr[c]
        g1 = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=4.0)
        g2 = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=15.0)
        g3 = cv2.GaussianBlur(glow_layer, (0, 0), sigmaX=34.0)
        return np.clip(canvas * 1.22 + g1 * 0.62 + g2 * 0.48 + g3 * 0.35, 0.0, 1.0)


def draw_pixel_hud_ring(img_f, center_xy, radius, dot_pitch=6, color_bgr=(0.82, 0.95, 1.0), num_dots=68):
    h, w, _ = img_f.shape
    ring_layer = np.zeros_like(img_f)
    cx, cy = center_xy
    for i in range(num_dots):
        ang = 2 * math.pi * i / num_dots
        px = int(round((cx + radius * math.cos(ang)) / dot_pitch)) * dot_pitch
        py = int(round((cy + radius * math.sin(ang)) / dot_pitch)) * dot_pitch
        if 0 <= px < w - dot_pitch and 0 <= py < h - dot_pitch:
            ring_layer[py : py + dot_pitch - 1, px : px + dot_pitch - 1] = color_bgr
    g1 = cv2.GaussianBlur(ring_layer, (0, 0), sigmaX=3.5)
    g2 = cv2.GaussianBlur(ring_layer, (0, 0), sigmaX=14.0)
    return np.clip(img_f + ring_layer * 1.2 + g1 * 0.8 + g2 * 0.55, 0.0, 1.0)


def apply_3d_materials_and_volumetric_sky(base_bgr, mode="cyber_night", sun_xy=(560, 220)):
    h, w, _ = base_bgr.shape
    img = base_bgr.astype(np.float32) / 255.0
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    # Exact background sky detection: uniform Workbench world color or zero-gradient background
    gray = cv2.cvtColor(base_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_mag = np.clip(np.hypot(gx, gy), 0.0, 1.0)
    edge_proximity = np.clip(cv2.GaussianBlur(edge_mag, (0, 0), sigmaX=6.0) * 4.5, 0.0, 1.0)

    sky_raw = (
        (b > 0.34) & (b < 0.48) &
        (g > 0.25) & (g < 0.39) &
        (r > 0.19) & (r < 0.33) &
        (edge_proximity < 0.08)
    ).astype(np.float32)
    sky_mask = cv2.GaussianBlur(sky_raw, (9, 9), 0)
    bldg_mask = np.clip(1.0 - sky_mask, 0.0, 1.0)

    # CRITICAL FIX: Only allow window emission on 3D building facades that have architectural edge structure (edge_proximity > 0.18),
    # never on large flat sky/roof polygons!
    facade_structure = np.clip((edge_proximity - 0.15) * 2.2, 0.0, 1.0) * bldg_mask
    glass_mask = np.clip((b - r - 0.08) * 5.0, 0.0, 1.0) * facade_structure
    emissive_mask = ((r > 0.68) & (g > 0.60)).astype(np.float32) * facade_structure

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")

    if mode == "cyber_night":
        night_bldg = np.zeros_like(img)
        night_bldg[:, :, 0] = img[:, :, 0] * 0.22 + edge_mag * 0.12
        night_bldg[:, :, 1] = img[:, :, 1] * 0.17 + edge_mag * 0.09
        night_bldg[:, :, 2] = img[:, :, 2] * 0.14 + edge_mag * 0.08

        # Sparse, realistic skyscraper window lights (only ~22% of rooms lit, clustered along real 3D facade edges)
        win_active = np.clip(glass_mask * 1.2 + emissive_mask * 1.6 + edge_mag * 0.45, 0.0, 1.0)
        room_hash = ((np.sin((xx // 9) * 12.9898 + (yy // 11) * 78.233) * 43758.5453) % 1.0 > 0.62).astype(np.float32)
        lit_3d_windows = win_active * room_hash * facade_structure

        warm_zone = (((np.sin((xx // 35) * 3.1 + (yy // 35) * 7.3)) > -0.2)).astype(np.float32)
        cyan_zone = 1.0 - warm_zone

        win_layer = np.zeros_like(img)
        win_layer[:, :, 0] += lit_3d_windows * warm_zone * 0.25 + lit_3d_windows * cyan_zone * 1.00
        win_layer[:, :, 1] += lit_3d_windows * warm_zone * 0.68 + lit_3d_windows * cyan_zone * 0.82
        win_layer[:, :, 2] += lit_3d_windows * warm_zone * 1.00 + lit_3d_windows * cyan_zone * 0.28

        # Creamy circular bokeh discs on lit windows
        bokeh_layer = np.zeros_like(img)
        np.random.seed(42)
        by_idx, bx_idx = np.nonzero(lit_3d_windows > 0.40)
        if len(bx_idx) > 0:
            sample_ids = np.random.choice(len(bx_idx), size=min(95, len(bx_idx)), replace=False)
            for idx in sample_ids:
                px, py = int(bx_idx[idx]), int(by_idx[idx])
                rad = int(np.random.choice([4, 6, 8, 11]))
                col = (0.30, 0.72, 1.0) if (px + py) % 3 != 0 else (1.0, 0.82, 0.35)
                cv2.circle(bokeh_layer, (px, py), rad, col, -1, cv2.LINE_AA)
        bokeh_layer = cv2.GaussianBlur(bokeh_layer, (0, 0), sigmaX=4.5) * 0.75
        win_bloom = cv2.GaussianBlur(win_layer, (0, 0), sigmaX=6.5) * 1.1 + bokeh_layer

        v_norm = yy / float(h)
        sky_grad = np.zeros_like(img)
        sky_grad[:, :, 0] = 0.05 + 0.09 * (1.0 - v_norm)
        sky_grad[:, :, 1] = 0.03 + 0.06 * (1.0 - v_norm)
        sky_grad[:, :, 2] = 0.02 + 0.04 * (1.0 - v_norm)

        comp = night_bldg * bldg_mask[..., None] + sky_grad * sky_mask[..., None] + win_layer * 0.75 + win_bloom
        return np.clip(comp, 0.0, 1.0), bldg_mask, sky_mask

    elif mode == "golden_godrays":
        gold_bldg = np.zeros_like(img)
        gold_bldg[:, :, 0] = img[:, :, 0] * 0.36
        gold_bldg[:, :, 1] = img[:, :, 1] * 0.54
        gold_bldg[:, :, 2] = img[:, :, 2] * 0.74

        win_3d = np.clip(glass_mask * 1.2 + emissive_mask * 1.6 + edge_mag * 0.60, 0.0, 1.0) * bldg_mask
        win_layer = np.zeros_like(img)
        win_layer[:, :, 0] = win_3d * 0.72
        win_layer[:, :, 1] = win_3d * 0.94
        win_layer[:, :, 2] = win_3d * 1.00
        win_bloom = cv2.GaussianBlur(win_layer, (0, 0), sigmaX=5.5) * 0.85

        sx, sy = sun_xy
        dist = np.hypot((xx - sx) / (w * 0.28), (yy - sy) / (h * 0.42))
        sun_core = np.exp(-(dist ** 2) * 1.5)
        canyon_shaft = np.exp(-(((xx - sx) / (w * 0.16)) ** 2)) * np.exp(-(((yy - h * 0.42) / (h * 0.48)) ** 2))

        cloud_f = (
            0.5 * np.sin(xx * 0.015 + yy * 0.022)
            + 0.3 * np.cos(xx * 0.031 - yy * 0.018)
            + 0.2 * np.sin(xx * 0.062 + yy * 0.045)
        )
        cloud_tex = np.clip((cloud_f + 0.5) * 0.55, 0.0, 1.0)
        effective_sky = np.clip(sky_mask + canyon_shaft * 0.85, 0.0, 1.0)

        occ_source = effective_sky * (0.60 + 0.32 * sun_core + 0.15 * cloud_tex)
        godray_acc = np.zeros((h, w), dtype=np.float32)
        num_steps = 32
        for step in range(num_steps):
            scale = 1.0 - 0.016 * step
            M = np.float32([
                [scale, 0, sx * (1.0 - scale)],
                [0, scale, sy * (1.0 - scale)]
            ])
            warped = cv2.warpAffine(occ_source, M, (w, h))
            godray_acc += warped * (0.94 ** step)
        godray_acc /= (num_steps * 0.48)

        # Warm golden haze (high R & G, moderate B so cyan-white CHECKLIST text pops with high contrast!)
        godray_bgr = np.zeros_like(img)
        godray_bgr[:, :, 0] = godray_acc * 0.28
        godray_bgr[:, :, 1] = godray_acc * 0.68
        godray_bgr[:, :, 2] = godray_acc * 0.98

        comp = (
            gold_bldg * (1.0 - effective_sky * 0.55)[..., None]
            + win_layer * (1.0 - effective_sky * 0.40)[..., None]
            + win_bloom * 0.65
            + godray_bgr * 0.82
        )
        return np.clip(comp, 0.0, 1.0), bldg_mask, effective_sky


def render_shot01_v3(base_png_path):
    base_bgr = cv2.imread(str(base_png_path))
    h, w, _ = base_bgr.shape
    comp, _, _ = apply_3d_materials_and_volumetric_sky(base_bgr, mode="cyber_night")

    blurred_bg = cv2.GaussianBlur(comp, (0, 0), sigmaX=7.5)
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    center_focus = np.exp(-(((xx - w*0.5)/(w*0.36))**2 + ((yy - h*0.52)/(h*0.34))**2))
    comp = comp * center_focus[..., None] + blurred_bg * (1.0 - center_focus[..., None])

    panel_layer = np.zeros_like(comp)
    pts_panel = np.array([[345, 250], [895, 225], [905, 495], [355, 510]], dtype=np.int32)
    cv2.fillPoly(panel_layer, [pts_panel], (0.07, 0.07, 0.10))
    cv2.polylines(panel_layer, [pts_panel], True, (0.42, 0.40, 0.50), 3, cv2.LINE_AA)
    comp = np.where(panel_layer > 0, comp * 0.20 + panel_layer, comp)

    txt_123 = make_led_pixel_text_layer(
        "123", grid_w=78, grid_h=34, font_size=34,
        fg_bgr=(1.0, 0.92, 0.52), glow_bgr=(1.0, 0.75, 0.22),
        dot_pitch=6, dot_gap=1
    )
    th, tw, _ = txt_123.shape
    src_pts = np.float32([[72, 60], [tw - 72, 60], [tw - 72, th - 60], [72, th - 60]])
    dst_pts = np.float32([[355, 240], [890, 220], [900, 515], [362, 530]])
    M_123 = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_123 = cv2.warpPerspective(txt_123, M_123, (w, h))
    comp = np.clip(comp + warped_123, 0.0, 1.0)

    txt_chk = make_led_pixel_text_layer(
        "CHECKLIST", grid_w=128, grid_h=22, font_size=20,
        fg_bgr=(0.98, 0.62, 0.96), glow_bgr=(0.95, 0.25, 0.85),
        dot_pitch=5, dot_gap=1
    )
    ch, cw, _ = txt_chk.shape
    src_c = np.float32([[60, 50], [cw - 60, 50], [cw - 60, ch - 50], [60, ch - 50]])
    dst_c = np.float32([[385, 565], [965, 562], [975, 675], [378, 672]])
    M_c = cv2.getPerspectiveTransform(src_c, dst_c)
    warped_chk = cv2.warpPerspective(txt_chk, M_c, (w, h))
    comp = np.clip(comp + warped_chk, 0.0, 1.0)

    comp = draw_pixel_hud_ring(comp, center_xy=(935, 335), radius=122, dot_pitch=6, color_bgr=(0.82, 0.96, 1.0), num_dots=68)
    comp = draw_pixel_hud_ring(comp, center_xy=(350, 520), radius=92, dot_pitch=6, color_bgr=(0.65, 0.75, 0.90), num_dots=28)

    flare = np.zeros_like(comp)
    cv2.line(flare, (0, 310), (350, 310), (1.0, 0.78, 0.30), 2)
    cv2.line(flare, (600, 410), (960, 405), (0.95, 0.42, 0.92), 4)
    comp = np.clip(comp + cv2.GaussianBlur(flare, (0, 0), sigmaX=4.5), 0.0, 1.0)
    return (comp * 255).astype(np.uint8)


def render_shot03_v3(base_png_path):
    base_bgr = cv2.imread(str(base_png_path))
    h, w, _ = base_bgr.shape
    comp, _, _ = apply_3d_materials_and_volumetric_sky(base_bgr, mode="cyber_night")
    comp = cv2.GaussianBlur(comp, (0, 0), sigmaX=9.5)

    def paste_additive(dst, layer, x_center, y_center):
        lh, lw, _ = layer.shape
        x0 = int(x_center - lw // 2)
        y0 = int(y_center - lh // 2)
        x1, y1 = max(0, x0), max(0, y0)
        x2, y2 = min(w, x0 + lw), min(h, y0 + lh)
        lx1, ly1 = x1 - x0, y1 - y0
        lx2, ly2 = lx1 + (x2 - x1), ly1 + (y2 - y1)
        if x2 > x1 and y2 > y1:
            dst[y1:y2, x1:x2] = np.clip(dst[y1:y2, x1:x2] + layer[ly1:ly2, lx1:lx2], 0.0, 1.0)

    txt_two = make_led_pixel_text_layer(
        "TWO", grid_w=46, grid_h=20, font_size=16,
        fg_bgr=(0.95, 0.95, 0.98), glow_bgr=(0.85, 0.75, 0.65),
        dot_pitch=5, dot_gap=1, scanline_only=True
    )
    paste_additive(comp, txt_two, 80, 185)

    txt_of = make_led_pixel_text_layer(
        "OF EVERYTHING", grid_w=135, grid_h=22, font_size=16,
        fg_bgr=(0.96, 0.96, 1.0), glow_bgr=(0.75, 0.85, 1.0),
        dot_pitch=5, dot_gap=1, scanline_only=True
    )
    paste_additive(comp, txt_of, 435, 302)

    txt_you = make_led_pixel_text_layer(
        "YOU", grid_w=52, grid_h=26, font_size=21,
        fg_bgr=(0.98, 0.98, 1.0), glow_bgr=(0.85, 0.90, 1.0),
        dot_pitch=6, dot_gap=1, scanline_only=True
    )
    paste_additive(comp, txt_you, 345, 392)

    txt_des = make_led_pixel_text_layer(
        "DESERVE", grid_w=105, grid_h=26, font_size=21,
        fg_bgr=(1.0, 1.0, 1.0), glow_bgr=(0.75, 0.55, 0.95),
        dot_pitch=6, dot_gap=1, scanline_only=True, rainbow_prism=True
    )
    paste_additive(comp, txt_des, 765, 392)

    return (comp * 255).astype(np.uint8)


def render_shot06_v3(base_png_path):
    base_bgr = cv2.imread(str(base_png_path))
    h, w, _ = base_bgr.shape
    comp, _, _ = apply_3d_materials_and_volumetric_sky(base_bgr, mode="cyber_night")

    spin_acc = np.zeros_like(comp)
    for deg in [-2.0, -1.0, 0.0, 1.0, 2.0]:
        M_rot = cv2.getRotationMatrix2D((w/2, h/2), deg, 1.02)
        spin_acc += cv2.warpAffine(comp, M_rot, (w, h)) / 5.0
    comp = spin_acc

    txt_occ = make_led_pixel_text_layer(
        "OCCASION", grid_w=105, grid_h=24, font_size=19,
        fg_bgr=(0.94, 0.88, 1.0), glow_bgr=(0.65, 0.42, 0.95),
        dot_pitch=5, dot_gap=0
    )
    M_occ = cv2.getRotationMatrix2D((txt_occ.shape[1]/2, txt_occ.shape[0]/2), -17.0, 1.0)
    M_occ[0, 2] += 460 - txt_occ.shape[1]/2
    M_occ[1, 2] += 210 - txt_occ.shape[0]/2
    w_occ = cv2.warpAffine(txt_occ, M_occ, (w, h))

    txt_spc = make_led_pixel_text_layer(
        "SPECIAL", grid_w=95, grid_h=24, font_size=18,
        fg_bgr=(0.96, 0.95, 1.0), glow_bgr=(0.85, 0.65, 0.45),
        dot_pitch=5, dot_gap=0
    )
    M_spc = cv2.getRotationMatrix2D((txt_spc.shape[1]/2, txt_spc.shape[0]/2), -80.0, 1.0)
    M_spc[0, 2] += 1055 - txt_spc.shape[1]/2
    M_spc[1, 2] += 125 - txt_spc.shape[0]/2
    w_spc = cv2.warpAffine(txt_spc, M_spc, (w, h))

    txt_nd = make_led_pixel_text_layer(
        "NEED NO", grid_w=95, grid_h=24, font_size=18,
        fg_bgr=(0.96, 0.95, 1.0), glow_bgr=(0.85, 0.65, 0.45),
        dot_pitch=5, dot_gap=0
    )
    M_nd = cv2.getRotationMatrix2D((txt_nd.shape[1]/2, txt_nd.shape[0]/2), -65.0, 1.0)
    M_nd[0, 2] += 1135 - txt_nd.shape[1]/2
    M_nd[1, 2] += 565 - txt_nd.shape[0]/2
    w_nd = cv2.warpAffine(txt_nd, M_nd, (w, h))

    comp = np.clip(comp + w_occ + w_spc + w_nd, 0.0, 1.0)
    return (comp * 255).astype(np.uint8)


def render_shot08_v3(base_png_path):
    base_bgr = cv2.imread(str(base_png_path))
    h, w, _ = base_bgr.shape
    comp, bldg_mask, eff_sky = apply_3d_materials_and_volumetric_sky(base_bgr, mode="golden_godrays", sun_xy=(560, 220))

    txt_chk = make_led_pixel_text_layer(
        "CHECKLIST", grid_w=125, grid_h=26, font_size=21,
        fg_bgr=(1.0, 0.98, 0.85), glow_bgr=(0.88, 0.85, 0.35),
        dot_pitch=5, dot_gap=0
    )
    ch, cw, _ = txt_chk.shape
    x0 = (w - cw) // 2 - 40
    y0 = 360 - ch // 2
    x1, y1 = max(0, x0), max(0, y0)
    x2, y2 = min(w, x0 + cw), min(h, y0 + ch)

    sub = txt_chk[:y2-y1, :x2-x1]
    txt_intensity = np.max(sub, axis=2, keepdims=True)
    # Soft warm-amber contrast backing around text so cyan-white letters stay 100% crisp against the bright sun core!
    comp[y1:y2, x1:x2] = comp[y1:y2, x1:x2] * (1.0 - txt_intensity * 0.55) + sub * 0.95
    comp = np.clip(comp, 0.0, 1.0)
    return (comp * 255).astype(np.uint8)


pairs = [
    ("Shot01", seg_base_dir / "base_f0020.png", ref_seg_dir / "Shot01_LED_Billboard_Checklist123_ref_3_2.13s.png", render_shot01_v3),
    ("Shot03", seg_base_dir / "base_f0045.png", ref_seg_dir / "Shot03_CyberTower_Two_YouDeserve_Glitch_ref_3_7.48s.png", render_shot03_v3),
    ("Shot06", seg_base_dir / "base_f0082.png", ref_seg_dir / "Shot06_DutchRoll360_SpecialOccasion_CelebrateIt_ref_2_14.07s.png", render_shot06_v3),
    ("Shot08", seg_base_dir / "base_f0115.png", ref_seg_dir / "Shot08_GoldenGodrays_ChorusDrop_ref_1_20.40s.png", render_shot08_v3),
]

compare_imgs = []
for tag, base_p, ref_p, fn in pairs:
    our_img = fn(base_p)
    our_out = preview_dir / f"{tag}_Greenfield_Rendered_v3.png"
    cv2.imwrite(str(our_out), our_img)

    ref_img = cv2.imread(str(ref_p))
    ref_resized = cv2.resize(ref_img, (640, 360))
    our_resized = cv2.resize(our_img, (640, 360))
    compare = np.hstack([ref_resized, our_resized])
    cv2.putText(compare, f"REFERENCE ({tag})", (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(compare, f"OUR GREENFIELD V3 ({tag})", (658, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (120, 255, 140), 2, cv2.LINE_AA)
    comp_out = preview_dir / f"Compare_{tag}_Ref_vs_Ours.png"
    cv2.imwrite(str(comp_out), compare)
    compare_imgs.append(compare)

# Save a 4-shot Master Comparison Board to output_dir so user can inspect all 4 verified segments at once!
master_board = np.vstack(compare_imgs)
cv2.imwrite(str(output_dir / "Greenfield_Checklist_4Segments_QA_Comparison_Board.png"), master_board)
print("Round 3 comparison sheets and Master QA Comparison Board generated!")
