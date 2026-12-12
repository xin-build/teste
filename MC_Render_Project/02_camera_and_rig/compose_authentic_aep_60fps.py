import argparse
import concurrent.futures
import json
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
PROJ_DIR = SCRIPT_DIR.parent
ROOT_DIR = PROJ_DIR.parent

DEFAULT_BLENDER_DIR = ROOT_DIR / "_cache" / "blender_full_frames"
FINAL_39S_DIR = ROOT_DIR / "_cache" / "final_full39s_frames"
FINAL_8S_DIR = ROOT_DIR / "_cache" / "final_showreel8s_frames"
OUT_DIR = PROJ_DIR / "04_renders_and_outputs"
SEG_OUT_DIR = OUT_DIR / "segments_60fps"
AUDIO_DIR = PROJ_DIR / "01_inputs" / "audio"


def resolve_font(candidates):
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


FONT_LED_PATH = resolve_font([
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
])
FONT_BOLD_PATH = resolve_font([
    r"C:\Windows\Fonts\bahnschrift.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\segoeuib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
])
FONT_SERIF_PATH = resolve_font([
    r"C:\Windows\Fonts\georgiab.ttf",
    r"C:\Windows\Fonts\timesbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
])

_FONT_CACHE = {}


def get_font(kind, size):
    key = (kind, max(6, int(size)))
    if key not in _FONT_CACHE:
        if kind == "serif":
            path = FONT_SERIF_PATH
        elif kind == "led":
            path = FONT_LED_PATH
        else:
            path = FONT_BOLD_PATH
        _FONT_CACHE[key] = ImageFont.truetype(path, key[1]) if path else ImageFont.load_default()
    return _FONT_CACHE[key]


# Starfield bokeh + crisp stars (Night sky & Shot 02 starfield interlude)
np.random.seed(202312)
NUM_STARDUST = 165
STARDUST_DATA = [
    {
        "x_norm": float(np.random.uniform(0.01, 0.99)),
        "y_norm": float(np.random.uniform(0.01, 0.98)),
        "vx": float(np.random.uniform(-0.18, 0.18)),
        "vy": float(np.random.uniform(-0.12, 0.12)),
        "r": int(np.random.choice([1, 1, 2, 3, 5, 8])),
        "bokeh": bool(np.random.rand() < 0.38),
        "phase": float(np.random.uniform(0, math.pi * 2)),
        "col": [(255, 240, 215), (215, 244, 255), (245, 222, 255), (175, 225, 255)][int(np.random.randint(0, 4))],
    }
    for _ in range(NUM_STARDUST)
]

# Precomputed firework bursts for Shot 12 (f=1975..2120)
np.random.seed(202412)
FIREWORKS = []
_FW_COLORS = [
    (255, 235, 110),  # Electric cyan (BGR)
    (255, 130, 245),  # Neon magenta
    (120, 255, 145),  # Emerald green
    (125, 220, 255),  # Gold
]
for fw_idx, (f_b, cx_n, cy_n, col_b) in enumerate([
    (1972, 0.68, 0.34, _FW_COLORS[2]),
    (1996, 0.80, 0.28, _FW_COLORS[1]),
    (2022, 0.62, 0.25, _FW_COLORS[0]),
    (2048, 0.74, 0.38, _FW_COLORS[1]),
    (2074, 0.56, 0.30, _FW_COLORS[2]),
    (2095, 0.72, 0.24, _FW_COLORS[3]),
]):
    sparks = []
    for _ in range(56):
        ang = float(np.random.uniform(0, math.pi * 2))
        spd = float(np.random.uniform(0.35, 1.0)) * float(np.random.uniform(0.06, 0.14))
        sparks.append((math.cos(ang) * spd, math.sin(ang) * spd, float(np.random.uniform(0.7, 1.2))))
    FIREWORKS.append({"f0": f_b, "cx": cx_n, "cy": cy_n, "col": col_b, "sparks": sparks})


def compute_audio_beat_envelope(wav_path: Path, n_frames: int, fps: float = 60.0):
    if not wav_path.exists():
        return [0.0] * n_frames
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
        mono = raw.reshape(-1, ch).mean(axis=1)
    spf = sr / fps
    rms_arr = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        i0 = int(i * spf)
        i1 = min(len(mono), int((i + 1) * spf) + 128)
        if i1 > i0:
            rms_arr[i] = float(np.sqrt(np.mean(mono[i0:i1] ** 2)))
    med = np.median(rms_arr) + 1e-6
    norm = np.clip((rms_arr - med * 0.82) / (np.max(rms_arr) - med * 0.82 + 1e-6), 0.0, 1.0)
    env = np.zeros(n_frames, dtype=np.float32)
    cur = 0.0
    for i in range(n_frames):
        cur = float(norm[i]) if norm[i] > cur else cur * 0.83
        env[i] = cur
    return [float(x) for x in env]


class FrameGrids:
    def __init__(self, w, h):
        self.W, self.H = w, h
        self.HW, self.HH = w // 2, h // 2
        self.y_grid, self.x_grid = np.mgrid[0:h, 0:w].astype(np.float32)
        self.norm_y = self.y_grid / float(h)
        self.norm_x = self.x_grid / float(w)
        hy, hx = np.mgrid[0:self.HH, 0:self.HW].astype(np.float32)
        self.hy_grid, self.hx_grid = hy, hx
        self.hnorm_y = hy / float(self.HH)
        self.hnorm_x = hx / float(self.HW)
        self.hp1 = np.clip(self.hnorm_y / 0.48, 0.0, 1.0)[..., None]
        self.hp2 = np.clip((self.hnorm_y - 0.48) / 0.52, 0.0, 1.0)[..., None]
        self.hhorizon_mask = np.clip(1.0 - np.abs(self.hnorm_y - 0.34) / 0.34, 0.0, 1.0) ** 1.25
        self.tilt_mask = np.clip((np.abs(self.norm_y - 0.50) - 0.14) / 0.34, 0.0, 1.0)[..., None]


def render_sky_for_env(G: FrameGrids, env: str, gf: int, local_f: int, seg_len: int):
    t = gf / 60.0
    u = local_f / max(1.0, float(seg_len - 1))

    if env == "twilight":
        # Dusk (0..95) -> crisp diagonal/flash transition -> Deep Cyber Night (96..244)!
        if gf < 96:
            top = np.array([48, 36, 42], dtype=np.float32)
            mid = np.array([92, 82, 118], dtype=np.float32)
            bot = np.array([128, 128, 168], dtype=np.float32)
            cloud_col = np.array([150, 145, 165], dtype=np.float32)
            sun_uv, sun_col, sun_str = (0.72, 0.24), (175, 185, 225), 0.36
        else:
            top = np.array([14, 8, 5], dtype=np.float32)
            mid = np.array([28, 15, 9], dtype=np.float32)
            bot = np.array([48, 26, 15], dtype=np.float32)
            cloud_col = np.array([42, 28, 20], dtype=np.float32)
            sun_uv, sun_col, sun_str = (0.74, 0.24), (110, 75, 48), 0.14
    elif env in ("starfield", "black_outro"):
        return np.zeros((G.H, G.W, 3), dtype=np.float32)
    elif env in ("cyber_night", "wet_night"):
        top = np.array([12, 7, 4], dtype=np.float32)
        mid = np.array([26, 14, 8], dtype=np.float32)
        bot = np.array([46, 25, 14], dtype=np.float32)
        cloud_col = np.array([44, 28, 18], dtype=np.float32)
        sun_uv, sun_col, sun_str = (0.78, 0.24), (105, 70, 42), 0.14
    elif env == "underwater":
        top = np.array([140, 88, 12], dtype=np.float32)
        mid = np.array([92, 54, 6], dtype=np.float32)
        bot = np.array([56, 26, 3], dtype=np.float32)
        cloud_col = np.array([195, 145, 38], dtype=np.float32)
        sun_uv, sun_col, sun_str = (0.50, 0.08), (235, 185, 65), 0.58
    elif env in ("golden_dusk", "dusk_gold", "chorus_godrays"):
        top = np.array([78, 60, 48], dtype=np.float32)
        mid = np.array([96, 148, 218], dtype=np.float32)
        bot = np.array([158, 210, 248], dtype=np.float32)
        cloud_col = np.array([210, 232, 252], dtype=np.float32)
        sun_uv, sun_col, sun_str = (0.64, 0.28), (195, 230, 255), 0.62
    elif env == "winter_sunset":
        top = np.array([68, 68, 124], dtype=np.float32)
        mid = np.array([108, 152, 224], dtype=np.float32)
        bot = np.array([168, 208, 248], dtype=np.float32)
        cloud_col = np.array([224, 236, 252], dtype=np.float32)
        sun_uv, sun_col, sun_str = (0.66, 0.24), (195, 225, 252), 0.50
    elif env == "night_to_day":
        # Sharp Night-to-Daylight Cumulus Wipe (starts night f=1709, sweeps diagonally to crisp daylight sky!)
        wipe_u = np.clip((u - 0.05) / 0.22, 0.0, 1.0)
        diag_pos = G.hnorm_x * 0.72 + (1.0 - G.hnorm_y) * 0.28
        day_m = np.clip((wipe_u * 1.25 - diag_pos) / 0.14, 0.0, 1.0)[..., None]
        top_n = np.array([16, 9, 5], dtype=np.float32)
        mid_n = np.array([32, 18, 10], dtype=np.float32)
        bot_n = np.array([54, 30, 16], dtype=np.float32)
        top_d = np.array([222, 138, 46], dtype=np.float32)
        mid_d = np.array([242, 192, 112], dtype=np.float32)
        bot_d = np.array([250, 238, 212], dtype=np.float32)
        sky_n = (top_n * (1.0 - G.hp1) + mid_n * G.hp1) * (1.0 - G.hp2) + bot_n * G.hp2
        sky_d = (top_d * (1.0 - G.hp1) + mid_d * G.hp1) * (1.0 - G.hp2) + bot_d * G.hp2
        # Fluffy bright cumulus cloud banks in daylight sky!
        cx = G.hnorm_x * 4.5 + t * 0.16
        cy = G.hnorm_y * 7.8
        c_pat = np.sin(cx + np.cos(cy * 0.8)) + 0.55 * np.cos(cx * 2.2 - cy * 1.4) + 0.3 * np.sin(cx * 4.4 + cy * 2.6)
        clouds = np.clip((c_pat - 0.0) * 0.68, 0.0, 1.0)
        c_alpha = (clouds * G.hhorizon_mask * 0.78)[..., None]
        sky_d = sky_d * (1.0 - c_alpha) + np.array([255, 253, 250], dtype=np.float32) * c_alpha
        sky_h = sky_n * (1.0 - day_m) + sky_d * day_m
        return cv2.resize(np.clip(sky_h, 0, 255), (G.W, G.H), interpolation=cv2.INTER_LINEAR)
    else:  # dusk_night
        fade = np.clip(u / 0.85, 0.0, 1.0)
        top = np.array([34, 22, 16], dtype=np.float32) * (1.0 - fade * 0.65)
        mid = np.array([62, 40, 28], dtype=np.float32) * (1.0 - fade * 0.70)
        bot = np.array([88, 58, 38], dtype=np.float32) * (1.0 - fade * 0.72)
        cloud_col = np.array([96, 72, 56], dtype=np.float32) * (1.0 - fade * 0.65)
        sun_uv, sun_col, sun_str = (0.30, 0.32), (145, 165, 210), 0.22 * (1.0 - fade)

    sky_h = (top * (1.0 - G.hp1) + mid * G.hp1) * (1.0 - G.hp2) + bot * G.hp2
    cx = G.hnorm_x * 4.8 + t * 0.18
    cy = G.hnorm_y * 8.2
    c_pat = (
        np.sin(cx + np.cos(cy * 0.7 + t * 0.14))
        + 0.5 * np.cos(cx * 2.1 - cy * 1.3 + t * 0.26)
        + 0.25 * np.sin(cx * 4.1 + cy * 2.3 - t * 0.34)
    )
    clouds = np.clip((c_pat - 0.05) * 0.65, 0.0, 1.0)
    c_alpha = (clouds * G.hhorizon_mask * 0.42)[..., None]
    sky_h = sky_h * (1.0 - c_alpha) + cloud_col * c_alpha

    sx, sy = sun_uv[0] * G.HW, sun_uv[1] * G.HH
    sr_sc = G.HW / 640.0
    dist_sq = (G.hx_grid - sx) ** 2 + (G.hy_grid - sy) ** 2
    glow = np.exp(-dist_sq / (2.0 * ((140.0 * sr_sc) ** 2)))[..., None]
    sky_h += glow * np.array(sun_col, dtype=np.float32) * sun_str
    return cv2.resize(np.clip(sky_h, 0, 255), (G.W, G.H), interpolation=cv2.INTER_LINEAR)


def render_starfield_layer(G: FrameGrids, gf: int, intensity: float = 1.0):
    stars = np.zeros((G.H, G.W, 3), dtype=np.float32)
    bokeh = np.zeros((G.H // 2, G.W // 2, 3), dtype=np.float32)
    for p in STARDUST_DATA:
        px = int((p["x_norm"] * G.W + gf * p["vx"]) % G.W)
        py = int((p["y_norm"] * G.H + gf * p["vy"]) % G.H)
        tw = (0.42 + 0.58 * math.sin(gf * 0.14 + p["phase"])) * intensity
        if tw <= 0.16:
            continue
        col_f = tuple(int(v * tw) for v in p["col"])
        if p["bokeh"]:
            cv2.circle(bokeh, (px // 2, py // 2), max(2, p["r"]), col_f, -1, lineType=cv2.LINE_AA)
        else:
            cv2.circle(stars, (px, py), p["r"], col_f, -1, lineType=cv2.LINE_AA)
    bokeh_blur = cv2.resize(cv2.GaussianBlur(bokeh, (0, 0), sigmaX=6.0, sigmaY=6.0), (G.W, G.H))
    return np.clip(stars + bokeh_blur * 0.72, 0, 255)


def render_shot12_fireworks(comp: np.ndarray, alpha: np.ndarray, gf: int):
    """Render glowing multi-color particle firework bursts in sky behind skyline in Shot 12!"""
    sky_mask = np.clip(1.0 - alpha[:, :, 0], 0.0, 1.0)
    fw_layer = np.zeros_like(comp)
    H, W = comp.shape[:2]
    for fw in FIREWORKS:
        age = gf - fw["f0"]
        if not (0 <= age <= 52):
            continue
        u = age / 52.0
        env = math.sin(min(1.0, age / 6.0) * math.pi * 0.5) * ((1.0 - u) ** 1.4)
        cx, cy = fw["cx"] * W, fw["cy"] * H
        col = fw["col"]
        for vx, vy, sc in fw["sparks"]:
            t = age / 60.0
            sx = int(cx + vx * W * (t * 2.2) * sc)
            sy = int(cy + vy * H * (t * 2.2) * sc + 0.14 * H * (t ** 2))
            tx = int(cx + vx * W * (max(0.0, t - 0.08) * 2.2) * sc)
            ty = int(cy + vy * H * (max(0.0, t - 0.08) * 2.2) * sc + 0.14 * H * (max(0.0, t - 0.08) ** 2))
            if 0 <= sx < W and 0 <= sy < H:
                c_tr = tuple(int(c * env) for c in col)
                cv2.line(fw_layer, (tx, ty), (sx, sy), c_tr, 2, lineType=cv2.LINE_AA)
                cv2.circle(fw_layer, (sx, sy), 3, (int(255 * env), int(255 * env), int(255 * env)), -1, lineType=cv2.LINE_AA)
    if np.any(fw_layer):
        small = cv2.resize(fw_layer, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        bloom = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigmaX=7.0), (W, H))
        comp += (fw_layer + bloom * 1.4) * sky_mask[..., None]
    return comp


def composite_scene_atmosphere(G: FrameGrids, rgba, depth_img, meta_item, gf: int, beat_env: float, depth_max_m: float = 450.0, use_linear_depth: bool = True):
    env = meta_item["env"]
    local_f = int(meta_item["local_f"])
    seg_len = int(meta_item["seg_len"])
    u = local_f / max(1.0, float(seg_len - 1))

    if meta_item.get("skip_3d", False):
        comp = np.zeros((G.H, G.W, 3), dtype=np.float32)
        if env == "starfield":
            comp = render_starfield_layer(G, gf, 1.0)
        return comp, np.ones((G.H, G.W), dtype=np.float32) * depth_max_m

    alpha = rgba[:, :, 3:4].astype(np.float32) / 255.0
    rgb_f = rgba[:, :, :3].astype(np.float32)

    if use_linear_depth:
        z_norm = depth_img.astype(np.float32) / (65535.0 if depth_img.dtype == np.uint16 else 255.0)
        depth_raw = z_norm * float(depth_max_m)
    else:
        z_norm = depth_img.astype(np.float32) / 255.0
        depth_raw = 8.0 + 380.0 * np.sqrt(np.clip(z_norm, 0.0, 1.0))

    depth_map = np.where(alpha[:, :, 0] > 0.35, depth_raw, float(depth_max_m))
    mist_f = np.clip((depth_raw - 8.0) / 360.0, 0.0, 1.0)[..., None]

    # Subtle grading & window emissive punch
    b, g, r = rgb_f[:, :, 0], rgb_f[:, :, 1], rgb_f[:, :, 2]
    is_lit = ((r > 190) | (b > 205)) & (alpha[:, :, 0] > 0.5)
    if env in ("golden_dusk", "dusk_gold", "chorus_godrays", "winter_sunset"):
        rgb_f[:, :, 0] *= 0.86
        rgb_f[:, :, 1] *= 1.02
        rgb_f[:, :, 2] *= 1.18
    elif env == "underwater":
        rgb_f[:, :, 0] = rgb_f[:, :, 0] * 1.18 + 8.0
        rgb_f[:, :, 1] = rgb_f[:, :, 1] * 1.06 + 4.0
        rgb_f[:, :, 2] = rgb_f[:, :, 2] * 0.55
    elif env == "night_to_day":
        day_t = np.clip((u - 0.06) / 0.25, 0.0, 1.0)
        day_t = day_t * day_t * (3.0 - 2.0 * day_t)
        rgb_f *= (0.92 + 0.22 * day_t)
    elif env in ("cyber_night", "wet_night", "twilight", "dusk_night"):
        rgb_f[is_lit] = np.clip(rgb_f[is_lit] * (1.12 + 0.16 * beat_env), 0, 255)

    sky = render_sky_for_env(G, env, gf, local_f, seg_len)
    if env in ("cyber_night", "wet_night", "dusk_night") or (env == "twilight" and gf >= 96):
        sky = np.clip(sky + render_starfield_layer(G, gf, 0.55), 0, 255)
    comp = rgb_f * alpha + sky * (1.0 - alpha)

    if env == "dusk_night" and 1970 <= gf <= 2124:
        comp = render_shot12_fireworks(comp, alpha, gf)

    # Real 3D Depth Volumetric Fog
    if env == "underwater":
        fog_col = np.array([128, 78, 10], dtype=np.float32)
        fog_amt = np.clip((depth_map[:, :, None] - 5.0) / 56.0, 0.0, 0.88) * alpha
        comp = comp * (1.0 - fog_amt) + fog_col * fog_amt
        t = gf / 60.0
        ray_x = G.norm_x * 8.5 + G.norm_y * 3.2 + t * 2.2
        caust = np.clip(np.sin(ray_x) * np.cos(ray_x * 0.55 - t * 1.6), 0.0, 1.0) ** 2.0
        top_falloff = np.clip(1.0 - G.norm_y * 1.30, 0.0, 1.0)
        comp += (caust * top_falloff * 0.45)[..., None] * np.array([255, 228, 115], dtype=np.float32)
    else:
        if env in ("golden_dusk", "dusk_gold", "chorus_godrays"):
            fog_col, fog_density = np.array([115, 178, 236], dtype=np.float32), 0.40
        elif env == "winter_sunset":
            fog_col, fog_density = np.array([150, 190, 232], dtype=np.float32), 0.34
        elif env == "night_to_day":
            day_t = np.clip((u - 0.06) / 0.25, 0.0, 1.0)
            fog_col = np.array([42, 28, 18], dtype=np.float32) * (1.0 - day_t) + np.array([235, 220, 202], dtype=np.float32) * day_t
            fog_density = 0.28
        elif env == "twilight" and gf < 96:
            fog_col, fog_density = np.array([120, 115, 138], dtype=np.float32), 0.34
        else:
            fog_col, fog_density = np.array([34, 20, 12], dtype=np.float32), 0.30
        comp = comp * (1.0 - mist_f * fog_density * alpha) + fog_col * (mist_f * fog_density * alpha)

    # Golden Sun Godrays
    if env in ("golden_dusk", "chorus_godrays", "winter_sunset") or (env == "twilight" and gf < 96):
        sw, sh = G.W // 4, G.H // 4
        sky_gap = cv2.resize((1.0 - alpha[:, :, 0]) * np.clip(1.0 - G.norm_y * 1.08, 0.0, 1.0), (sw, sh))
        cx, cy = int(0.64 * sw), int(0.26 * sh)
        rays = np.zeros_like(sky_gap)
        for s in np.linspace(1.0, 1.46, 7):
            M = np.array([[s, 0, (1.0 - s) * cx], [0, s, (1.0 - s) * cy]], dtype=np.float32)
            rays += cv2.warpAffine(sky_gap, M, (sw, sh), borderMode=cv2.BORDER_REPLICATE)
        rays_full = cv2.resize(rays / 7.0, (G.W, G.H), interpolation=cv2.INTER_LINEAR)[..., None]
        ray_str = 0.30 if env == "chorus_godrays" else (0.14 if env == "twilight" else 0.18)
        comp += rays_full * np.array([145, 205, 252], dtype=np.float32) * (ray_str + 0.08 * beat_env)

    # Tilt-Shift DOF & Aqua Plunge on Shot 09
    if env == "winter_sunset":
        small = cv2.resize(comp, (G.HW, G.HH), interpolation=cv2.INTER_LINEAR)
        blur_dof = cv2.resize(cv2.GaussianBlur(small, (0, 0), sigmaX=4.8, sigmaY=4.8), (G.W, G.H))
        comp = comp * (1.0 - G.tilt_mask * 0.88) + blur_dof * (G.tilt_mask * 0.88)
        if local_f > seg_len - 20:
            bp = np.clip((local_f - (seg_len - 20)) / 20.0, 0.0, 1.0)
            small_bk = cv2.resize(comp, (G.W // 4, G.H // 4), interpolation=cv2.INTER_LINEAR)
            soft_bk = cv2.resize(cv2.GaussianBlur(small_bk, (0, 0), sigmaX=6.5 * bp + 0.5), (G.W, G.H))
            comp = comp * (1.0 - bp * 0.72) + soft_bk * (bp * 0.72)
            comp = comp * (1.0 - bp * 0.55) + np.array([220, 195, 70], dtype=np.float32) * (bp * 0.55)

    # Smooth transition fades (Shot 01 -> Starfield Shot 02, Shot 12 -> Black Outro Shot 13)
    if env == "twilight" and local_f < 14:
        comp *= (local_f / 14.0) ** 1.5
    elif env == "twilight" and local_f > seg_len - 28:
        fd = (local_f - (seg_len - 28)) / 28.0
        comp *= (1.0 - fd ** 1.4)
    elif env == "starfield":
        fd = min(1.0, local_f / 18.0)
        comp = comp * (1.0 - fd) + render_starfield_layer(G, gf, fd)
    elif env == "black_outro":
        fd = min(1.0, local_f / 26.0)
        comp *= (1.0 - fd * fd)
    elif env == "dusk_night" and local_f > seg_len - 18:
        fd = (local_f - (seg_len - 18)) / 18.0
        comp *= (1.0 - fd * 0.55)

    return np.clip(comp, 0, 255), depth_map


# ==============================================================================
# AE-Boy BCC LED + Multi-Octave Deep Glow + Han Animate Engine
# ==============================================================================
_CARD_SETTLED_CACHE = {}
_BULB_STAMP_CACHE = {}


def _get_bulb_stamp(pitch: int):
    if pitch not in _BULB_STAMP_CACHE:
        yy, xx = np.mgrid[0:pitch, 0:pitch].astype(np.float32)
        c0 = (pitch - 1) * 0.5
        rr = np.sqrt((xx - c0) ** 2 + (yy - c0) ** 2) / (pitch * 0.42)
        bulb_core = np.clip(1.0 - rr ** 2.6, 0.0, 1.0)
        bulb_hot = np.clip(1.0 - (rr * 1.48) ** 2.2, 0.0, 1.0)
        _BULB_STAMP_CACHE[pitch] = (bulb_core, bulb_hot)
    return _BULB_STAMP_CACHE[pitch]


def _deep_glow_bloom(src_bgr_f32: np.ndarray, glow_bgr, gains=(0.82, 0.65, 0.48, 0.28), sigmas=(4.0, 13.0, 34.0, 74.0)):
    h, w = src_bgr_f32.shape[:2]
    lum = np.max(src_bgr_f32, axis=2, keepdims=True) / 255.0
    tint_src = lum * np.array(glow_bgr, dtype=np.float32)[None, None, :]
    acc = src_bgr_f32.copy()
    for gain, sig in zip(gains, sigmas):
        if sig <= 6.0:
            acc += cv2.GaussianBlur(src_bgr_f32, (0, 0), sigmaX=sig, borderType=cv2.BORDER_CONSTANT) * gain
        elif sig <= 18.0:
            s2 = cv2.resize(tint_src, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
            b2 = cv2.GaussianBlur(s2, (0, 0), sigmaX=sig * 0.5, borderType=cv2.BORDER_CONSTANT)
            acc += cv2.resize(b2, (w, h), interpolation=cv2.INTER_LINEAR) * gain
        else:
            s4 = cv2.resize(tint_src, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
            b4 = cv2.GaussianBlur(s4, (0, 0), sigmaX=sig * 0.25, borderType=cv2.BORDER_CONSTANT)
            acc += cv2.resize(b4, (w, h), interpolation=cv2.INTER_LINEAR) * gain
    return acc


def _render_text_card_dynamic(
    text: str,
    style: str,
    color_rgb,
    glow_rgb,
    cw=1280,
    ch=320,
    led_rows=14,
    char_progress=None,
    glitch_amt=0.0,
    chroma_px=0.0,
    sweep_u=None,
    shatter_u=0.0,
    seed=1,
    sub_label="",
):
    rng = np.random.RandomState(seed)
    fg_bgr = np.array([color_rgb[2], color_rgb[1], color_rgb[0]], dtype=np.float32)
    gl_bgr = np.array([glow_rgb[2], glow_rgb[1], glow_rgb[0]], dtype=np.float32)
    wh_bgr = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    if style == "bcc_led":
        pad_px = 5
        gh = led_rows + pad_px * 2
        pitch = max(10, ch // gh)
        gw = max(56, cw // pitch)
        dummy = Image.new("L", (16, 16), 0)
        d0 = ImageDraw.Draw(dummy)
        fsize = led_rows + 3
        track_pad = 1.6 if len(text) <= 14 else 1.1
        fit_ok = False
        while fsize >= 7:
            font = get_font("led", fsize)
            advs = [d0.textlength(c, font=font) + track_pad for c in text]
            tot_w = sum(advs) - track_pad
            bb = d0.textbbox((0, 0), text, font=font)
            if tot_w <= gw - 10 and (bb[3] - bb[1]) <= led_rows + 2:
                fit_ok = True
                break
            fsize -= 1
        if not fit_ok:
            # Expand LED column grid so long lines (e.g. 28 chars) NEVER clip inside the matrix!
            font = get_font("led", max(8, led_rows - 1))
            track_pad = 1.0
            advs = [d0.textlength(c, font=font) + track_pad for c in text]
            tot_w = sum(advs) - track_pad
            bb = d0.textbbox((0, 0), text, font=font)
            gw = max(gw, int(math.ceil(tot_w + 14)))
            pitch = max(6, min(14, int(cw // max(1, gw))))

        mask_coarse = np.zeros((gh, gw), dtype=np.float32)
        cur_x = (gw - tot_w) * 0.5
        base_y = (gh - (bb[3] - bb[1])) * 0.5 - bb[1]
        for idx, ch_s in enumerate(text):
            adv = d0.textlength(ch_s, font=font)
            p = 1.0 if char_progress is None else float(np.clip(char_progress[idx], 0.0, 1.0))
            if p > 0.02 and ch_s != " ":
                s_ov = 1.0 + 2.2 * ((p - 1.0) ** 3) + 1.2 * ((p - 1.0) ** 2)
                sc = 0.25 + 0.75 * s_ov
                dy = (1.0 - p) ** 2 * (-3.0)
                g_img = Image.new("L", (gw, gh), 0)
                ImageDraw.Draw(g_img).text((cur_x, base_y + dy), ch_s, fill=255, font=font)
                g_arr = (np.array(g_img) > 85).astype(np.float32)
                if abs(sc - 1.0) > 0.02:
                    cx_c = cur_x + adv * 0.5
                    cy_c = gh * 0.5
                    M = np.float32([[sc, 0, cx_c * (1.0 - sc)], [0, sc, cy_c * (1.0 - sc)]])
                    g_arr = (cv2.warpAffine(g_arr, M, (gw, gh), flags=cv2.INTER_NEAREST) > 0.4).astype(np.float32)
                flash = 1.0 + 0.65 * math.exp(-((p - 0.55) / 0.25) ** 2) if p < 0.98 else 1.0
                mask_coarse = np.maximum(mask_coarse, g_arr * flash)
            cur_x += adv + track_pad

        oh, ow = gh * pitch, gw * pitch
        bulb_core, bulb_hot = _get_bulb_stamp(pitch)
        if shatter_u <= 0.01:
            jit = rng.uniform(0.92, 1.08, size=(gh, gw)).astype(np.float32)
            mask_up = cv2.resize(mask_coarse * jit, (ow, oh), interpolation=cv2.INTER_NEAREST)
            b_core = np.tile(bulb_core, (gh, gw))
            b_hot = np.tile(bulb_hot, (gh, gw))
            canvas = (
                b_core[..., None] * fg_bgr[None, None, :] * 0.86
                + b_hot[..., None] * wh_bgr[None, None, :] * 0.92
            ) * mask_up[..., None]
        else:
            canvas = np.zeros((oh, ow, 3), dtype=np.float32)
            ys_on, xs_on = np.nonzero(mask_coarse > 0.05)
            for gy, gx in zip(ys_on, xs_on):
                val = float(mask_coarse[gy, gx]) * rng.uniform(0.92, 1.08)
                px0, py0 = gx * pitch, gy * pitch
                px0 = int(px0 + rng.uniform(-50, 50) * shatter_u)
                py0 = int(py0 + rng.uniform(-32, 32) * shatter_u)
                val *= max(0.0, 1.0 - shatter_u * 1.15)
                if 0 <= px0 <= ow - pitch and 0 <= py0 <= oh - pitch and val > 0.02:
                    canvas[py0:py0 + pitch, px0:px0 + pitch] += (bulb_core[..., None] * fg_bgr * 0.86 + bulb_hot[..., None] * wh_bgr * 0.92) * val

        if ow != cw or oh != ch:
            canvas = cv2.resize(canvas, (cw, ch), interpolation=cv2.INTER_LINEAR)
    else:
        # Clean geometric glow / chroma hologram / glitch mosaic typography!
        dummy = Image.new("L", (16, 16), 0)
        d0 = ImageDraw.Draw(dummy)
        fkind = "serif" if style == "gold_bevel" else "bold"
        fsize = 210
        while fsize > 38:
            font = get_font(fkind, fsize)
            bb = d0.textbbox((0, 0), text, font=font)
            if (bb[2] - bb[0]) <= cw - 96 and (bb[3] - bb[1]) <= ch - 60:
                break
            fsize -= 8

        tot_w = bb[2] - bb[0]
        cur_x = (cw - tot_w) * 0.5 - bb[0]
        base_y = (ch - (bb[3] - bb[1])) * 0.5 - bb[1]
        canvas = np.zeros((ch, cw, 3), dtype=np.float32)

        # Render crisp per-character mask with Han Animate pop overshoot
        mask_full = np.zeros((ch, cw), dtype=np.float32)
        for idx, ch_s in enumerate(text):
            adv = d0.textlength(ch_s, font=font)
            p = 1.0 if char_progress is None else float(np.clip(char_progress[idx], 0.0, 1.0))
            if p > 0.02 and ch_s != " ":
                s_ov = 1.0 + 2.1 * ((p - 1.0) ** 3) + 1.1 * ((p - 1.0) ** 2)
                sc = 0.28 + 0.72 * s_ov
                dy = (1.0 - p) ** 2 * (-28.0)
                if shatter_u > 0.01:
                    dy += rng.uniform(-35, 35) * shatter_u
                g_img = Image.new("L", (cw, ch), 0)
                ImageDraw.Draw(g_img).text((cur_x, base_y + dy), ch_s, fill=255, font=font)
                g_arr = np.array(g_img, dtype=np.float32) / 255.0
                if abs(sc - 1.0) > 0.015:
                    cx_c = cur_x + adv * 0.5
                    cy_c = ch * 0.5
                    M = np.float32([[sc, 0, cx_c * (1.0 - sc)], [0, sc, cy_c * (1.0 - sc)]])
                    g_arr = cv2.warpAffine(g_arr, M, (cw, ch), flags=cv2.INTER_LINEAR)
                flash = 1.0 + 0.55 * math.exp(-((p - 0.55) / 0.25) ** 2) if p < 0.98 else 1.0
                mask_full = np.maximum(mask_full, g_arr * flash)
            cur_x += adv

        if shatter_u > 0.02:
            # CC Pixel Polly block breakup on exit!
            blk = 16
            for _ in range(int(26 * shatter_u)):
                bx0 = rng.randint(0, cw - blk)
                by0 = rng.randint(0, ch - blk)
                dx = rng.randint(-int(60 * shatter_u), int(60 * shatter_u) + 1)
                dy = rng.randint(-int(30 * shatter_u), int(30 * shatter_u) + 1)
                patch = mask_full[by0:by0 + blk, bx0:bx0 + blk].copy()
                mask_full[by0:by0 + blk, bx0:bx0 + blk] *= (1.0 - shatter_u)
                nx0, ny0 = np.clip(bx0 + dx, 0, cw - blk), np.clip(by0 + dy, 0, ch - blk)
                mask_full[ny0:ny0 + blk, nx0:nx0 + blk] = np.maximum(mask_full[ny0:ny0 + blk, nx0:nx0 + blk], patch * (1.0 - shatter_u * 0.6))

        canvas = mask_full[..., None] * (0.55 * fg_bgr + 0.45 * wh_bgr)
        if style == "chroma_hologram":
            # 3-layer holographic trail (Cyan / White / Magenta-Gold)
            c1 = np.roll(mask_full, -10, axis=1)[..., None] * np.array([255, 225, 70], dtype=np.float32)
            c2 = np.roll(mask_full, +10, axis=1)[..., None] * np.array([110, 85, 255], dtype=np.float32)
            canvas = np.maximum(canvas, c1 * 0.72)
            canvas = np.maximum(canvas, c2 * 0.72)

    if sweep_u is not None:
        yy_f, xx_f = np.mgrid[0:ch, 0:cw].astype(np.float32)
        diag = (xx_f / cw) + 0.35 * (yy_f / ch)
        band = np.exp(-((diag - sweep_u) / 0.065) ** 2)[..., None]
        canvas += canvas * band * 0.95

    if glitch_amt > 0.01:
        num_slices = int(8 + 20 * glitch_amt)
        for _ in range(num_slices):
            sy0 = rng.randint(0, ch - 14)
            sh = rng.randint(4, max(6, int(24 * glitch_amt)))
            dx = rng.randint(-int(65 * glitch_amt), int(65 * glitch_amt) + 1)
            canvas[sy0:min(ch, sy0 + sh)] = np.roll(canvas[sy0:min(ch, sy0 + sh)], dx, axis=1)

    if chroma_px > 0.5:
        dx_c = int(round(chroma_px))
        b_ch = np.roll(canvas[:, :, 0], -dx_c, axis=1)
        r_ch = np.roll(canvas[:, :, 2], +dx_c, axis=1)
        canvas[:, :, 0] = np.maximum(canvas[:, :, 0], b_ch * 0.88)
        canvas[:, :, 2] = np.maximum(canvas[:, :, 2], r_ch * 0.88)

    if sub_label:
        u8_tmp = np.clip(canvas, 0, 255).astype(np.uint8)
        cv2.putText(u8_tmp, sub_label, (cw // 2 - len(sub_label) * 8, ch - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (230, 245, 255), 1, cv2.LINE_AA)
        canvas = u8_tmp.astype(np.float32)

    bloomed = _deep_glow_bloom(canvas, gl_bgr)
    # Feather quad borders smoothly so glow never shows rectangular clipping!
    ry = np.minimum(np.arange(ch, dtype=np.float32), np.arange(ch - 1, -1, -1, dtype=np.float32))
    rx = np.minimum(np.arange(cw, dtype=np.float32), np.arange(cw - 1, -1, -1, dtype=np.float32))
    edge_y = np.clip(ry / 18.0, 0.0, 1.0)
    edge_x = np.clip(rx / 24.0, 0.0, 1.0)
    border_fade = edge_y[:, None] * edge_x[None, :]
    bloomed *= border_fade[..., None]
    core_m = np.clip(np.max(canvas, axis=2) / 230.0, 0.0, 1.0) * border_fade
    alpha_m = np.clip(np.max(bloomed, axis=2) / 200.0, 0.0, 1.0)
    return np.clip(bloomed, 0, 520).astype(np.float32), alpha_m.astype(np.float32), core_m.astype(np.float32)


def _build_trim_ring_frame(size=480, trim_u=1.0, dots=0, crosshairs=False, arc_only=False, color_rgb=(230, 248, 255), spin_deg=0.0):
    ring = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    rad = int(size * 0.40)
    col_bgr = (color_rgb[2], color_rgb[1], color_rgb[0])
    ang_span = 360.0 * float(np.clip(trim_u, 0.0, 1.0))
    if dots > 0:
        n_draw = max(1, int(dots * np.clip(trim_u, 0.0, 1.0)))
        for i in range(n_draw):
            ang = math.radians(spin_deg) + 2.0 * math.pi * i / dots
            px = int(round(cx + rad * math.cos(ang)))
            py = int(round(cy + rad * math.sin(ang)))
            cv2.circle(ring, (px, py), 4, col_bgr, -1, lineType=cv2.LINE_AA)
    elif arc_only:
        cv2.ellipse(ring, (cx, cy), (rad, rad), spin_deg, -135, -135 + ang_span * 0.65, col_bgr, 5, lineType=cv2.LINE_AA)
    else:
        cv2.ellipse(ring, (cx, cy), (rad, rad), spin_deg, -90, -90 + ang_span, col_bgr, 5, lineType=cv2.LINE_AA)
        if crosshairs and trim_u > 0.25:
            d = int(rad * 0.72 * min(1.0, (trim_u - 0.25) / 0.65))
            r_rad = math.radians(spin_deg)
            c, s = math.cos(r_rad), math.sin(r_rad)
            for dx0, dy0 in [(d, d), (-d, d)]:
                rx = int(dx0 * c - dy0 * s)
                ry = int(dx0 * s + dy0 * c)
                cv2.line(ring, (cx - rx, cy - ry), (cx + rx, cy + ry), col_bgr, 4, lineType=cv2.LINE_AA)

    bloomed = _deep_glow_bloom(ring, col_bgr, gains=(0.9, 0.7, 0.45, 0.2), sigmas=(3.0, 10.0, 24.0, 48.0))
    alpha_m = np.clip(np.max(bloomed, axis=2) / 180.0, 0.0, 1.0)
    return bloomed.astype(np.float32), alpha_m.astype(np.float32), alpha_m.astype(np.float32)


def get_animated_card_frame(item_idx: int, item: dict, age: float, active_dur: float, tail_dur: float, beat_hit: float, gf: int):
    total_dur = active_dur + tail_dur
    if age < 0 or age >= total_dur:
        return None

    style = item.get("style", "bcc_led")
    text = item.get("text", "")

    # 1. Trim Paths Shape Ring / Orbital Arc!
    if style == "trim_ring":
        u_life = age / max(1.0, active_dur)
        trim_u = min(1.0, age / max(4.0, active_dur * 0.35))
        if age > active_dur - 10.0:
            fade = max(0.0, (active_dur - age) / 10.0)
        else:
            fade = 1.0
        spin_d = (gf - item["start"]) * float(item.get("spin", 1.2))
        rgb_img, a_img, core_img = _build_trim_ring_frame(
            480, trim_u=trim_u, dots=int(item.get("dots", 0)),
            crosshairs=bool(item.get("crosshairs", False)),
            arc_only=bool(item.get("arc_only", False)),
            color_rgb=item.get("color", (230, 248, 255)), spin_deg=spin_d
        )
        return rgb_img, a_img, core_img, float((1.0 + 0.2 * beat_hit) * fade), float(fade)

    # 2. Shot 01 Dynamic Countdown LED Panel (1 -> 1 2 -> 1 2 3 synced to vocal count + dusk->night flash!)
    if style == "stage_billboard":
        if gf < 76:
            txt, age_loc = "1", float(gf - 48)
        elif gf < 94:
            txt, age_loc = "1 2", float(gf - 76)
        else:
            txt, age_loc = "1 2 3", float(gf - 94)
        n_ch = max(1, len(txt))
        cp = [min(1.0, max(0.0, (age_loc - i * 0.9) / 3.8)) for i in range(n_ch)]
        swp = ((age_loc - 4.0) / 22.0) * 1.4 if 4 <= age_loc <= 26 else None
        fade = max(0.0, min(1.0, (active_dur - age) / 10.0)) if age > active_dur - 10 else min(1.0, age / 5.0)
        rgb_img, a_img, core_img = _render_text_card_dynamic(
            txt, "bcc_led", (195, 250, 255), (50, 215, 255),
            cw=1280, ch=360, led_rows=14, char_progress=cp,
            glitch_amt=0.22 if age_loc < 4 else 0.0, sweep_u=swp, seed=gf, sub_label=""
        )
        return rgb_img, a_img, core_img, float((1.15 + 0.25 * beat_hit) * fade), float(fade)

    # 3. Standard & VFX Animated Typography (Han Animate + Glitch + Sweep + Pixel Polly Shatter!)
    n_ch = max(1, len(text))
    stagger = float(item.get("stagger", min(1.8, max(0.6, active_dur * 0.28 / n_ch))))
    char_dur = float(item.get("char_dur", 8.0))
    anim_in_end = n_ch * stagger + char_dur

    # Tail fade & CC Pixel Polly exit on final frames
    shatter_u = 0.0
    if age <= active_dur:
        alpha_env = 1.0
    else:
        tu = min(1.0, (age - active_dur) / max(1.0, tail_dur))
        # Smooth architectural persistence in 3D tunnel!
        alpha_env = (1.0 - tu) ** 1.35
        if tu > 0.72 and item.get("shatter_exit", False):
            shatter_u = (tu - 0.72) / 0.28

    if tail_dur == 0 and age > active_dur - 10.0:
        ex_u = min(1.0, max(0.0, (age - (active_dur - 10.0)) / 10.0))
        alpha_env *= (1.0 - ex_u ** 1.4)
        if item.get("shatter_exit", True):
            shatter_u = ex_u * 0.75

    if item.get("fade_out_end", False) and age > active_dur - 36.0:
        alpha_env *= max(0.0, (active_dur - age) / 36.0)

    if alpha_env <= 0.015:
        return None

    glitch_amt = 0.0
    if item.get("glitch_in", False) and age < 12.0:
        glitch_amt = max(0.0, 1.0 - age / 12.0) * 0.85
    elif style == "glitch_mosaic" and age < 14.0:
        glitch_amt = max(0.0, 1.0 - age / 14.0) * 1.15
    elif item.get("flicker", False):
        # Subtle outro neon current micro-displacement
        if (gf % 19) == 0:
            glitch_amt = 0.14

    chroma_px = 0.0
    if style == "chroma_hologram":
        chroma_px = 10.0 + 6.0 * beat_hit
    elif item.get("glitch_in", False) and age < 10.0:
        chroma_px = (1.0 - age / 10.0) * 12.0

    sweep_u = None
    if item.get("sweep", False) and 8.0 <= age <= 34.0:
        sweep_u = ((age - 8.0) / 26.0) * 1.45

    is_settled = (age >= anim_in_end) and (glitch_amt <= 0.01) and (sweep_u is None) and (shatter_u <= 0.01) and (not item.get("flicker", False))
    if is_settled and item_idx in _CARD_SETTLED_CACHE:
        rgb_img, a_img, core_img = _CARD_SETTLED_CACHE[item_idx]
    else:
        cp = [min(1.0, max(0.0, (age - i * stagger) / char_dur)) for i in range(n_ch)]
        rgb_img, a_img, core_img = _render_text_card_dynamic(
            text=text,
            style=style,
            color_rgb=item.get("color", (240, 252, 255)),
            glow_rgb=item.get("glow", (80, 210, 255)),
            cw=1280,
            ch=320,
            led_rows=int(item.get("led_rows", 14)),
            char_progress=cp,
            glitch_amt=glitch_amt,
            chroma_px=chroma_px,
            sweep_u=sweep_u,
            shatter_u=shatter_u,
            seed=item_idx * 131 + int(age),
            sub_label=item.get("sub", ""),
        )
        if is_settled:
            _CARD_SETTLED_CACHE[item_idx] = (rgb_img, a_img, core_img)

    flk = 1.0
    if item.get("flicker", False):
        flk = 0.88 + 0.10 * math.sin(gf * 0.25) + 0.05 * math.sin(gf * 0.91)
    boost = (0.98 + 0.22 * beat_hit) * flk * alpha_env
    return rgb_img, a_img, core_img, float(boost), float(alpha_env)


# ==============================================================================
# Exact AEP-Synced 3D World-Locked Lyrics Timeline (Frames 0..2359 @ 60fps!)
# ==============================================================================
FULL39S_LYRICS = [
    # --- Shot 01 (0..244): Downtown Glass Avenue + Cyan 1-2-3 + Neon Violet CHECKLIST + Trim Rings ---
    {"start": 4,    "dur": 40,  "tail": 0,  "f_hero": 20,  "world_mode": "world_fixed", "orient": "camera_hero", "text": "", "style": "trim_ring", "color": (250, 253, 255), "crosshairs": True, "spin": 2.2, "w_screen": 0.28, "depth": 14.0, "uv_hero": (0.28, 0.22), "z_occ": False},
    {"start": 6,    "dur": 224, "tail": 0,  "f_hero": 106, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "CHECKLIST", "style": "bcc_led", "led_rows": 14, "color": (252, 210, 255), "glow": (215, 70, 255), "w_screen": 0.50, "depth": 26.0, "uv_hero": (0.0, 0.16), "sweep": True, "z_occ": False, "stagger": 0.45, "char_dur": 4.0},
    {"start": 48,   "dur": 184, "tail": 0,  "f_hero": 106, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "1 2 3", "style": "stage_billboard", "w_screen": 0.60, "depth": 26.0, "uv_hero": (0.0, -0.09), "z_occ": False},
    {"start": 114,  "dur": 76,  "tail": 0,  "f_hero": 140, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "", "style": "trim_ring", "dots": 56, "spin": 0.8, "color": (210, 246, 255), "w_screen": 0.30, "depth": 30.0, "uv_hero": (0.20, -0.06), "z_occ": False},
    {"start": 144,  "dur": 78,  "tail": 0,  "f_hero": 165, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "", "style": "trim_ring", "arc_only": True, "spin": 1.6, "color": (225, 240, 255), "w_screen": 0.44, "depth": 28.0, "uv_hero": (0.0, -0.02), "z_occ": False},

    # --- Shot 02 (245..345): Starfield Bokeh Interlude (ONE / I PUT YOU / FIRST + Trim Rings + Optical Flares) ---
    {"start": 246,  "dur": 52,  "tail": 0,  "f_hero": 274, "world_mode": "void_space", "text": "ONE",       "w_screen": 0.34, "depth": 18.0, "uv_hero": (0.0, 0.02),  "tilt": -6.0, "style": "clean_glow", "color": (248, 252, 255), "glow": (125, 210, 255), "has_ring": True, "has_flare": True},
    {"start": 286,  "dur": 58,  "tail": 0,  "f_hero": 312, "world_mode": "void_space", "text": "I PUT YOU", "w_screen": 0.48, "depth": 17.0, "uv_hero": (0.0, 0.14),  "tilt": 7.0,  "style": "clean_glow", "color": (255, 255, 255), "glow": (165, 220, 255), "has_arc": True, "has_flare": True, "stagger": 2.2},
    {"start": 307,  "dur": 46,  "tail": 0,  "f_hero": 332, "world_mode": "void_space", "text": "FIRST",     "w_screen": 0.40, "depth": 16.5, "uv_hero": (0.02, -0.16),"tilt": -5.0, "style": "gold_bevel", "color": (255, 224, 130), "glow": (255, 180, 60),  "has_ring": True, "has_flare": True},

    # --- Shot 03 (346..469): Glass Tower Dive (3D Spatial Persistence + RGB Chroma Glitch!) ---
    {"start": 352,  "dur": 85,  "tail": 35, "f_hero": 374, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "TWO",           "w_screen": 0.36, "depth": 13.5, "uv_hero": (-0.08, 0.02), "yaw_off": 12.0,  "style": "bcc_led", "led_rows": 14, "color": (245, 252, 255), "glow": (110, 218, 255)},
    {"start": 376,  "dur": 78,  "tail": 30, "f_hero": 408, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "OF EVERYTHING", "w_screen": 0.52, "depth": 14.5, "uv_hero": (0.04, -0.04), "yaw_off": -8.0,  "style": "clean_glow", "color": (255, 255, 255), "glow": (135, 215, 255), "stagger": 1.3},
    {"start": 418,  "dur": 52,  "tail": 0,  "f_hero": 448, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "YOU DESERVE",   "w_screen": 0.52, "depth": 11.5, "uv_hero": (0.02, 0.14),  "yaw_off": 0.0,   "style": "chroma_hologram", "color": (255, 252, 245), "glow": (160, 215, 255), "glitch_in": True, "has_flare": True},

    # --- Shot 04 (470..573): Golden Skyline -> Whip-Pan across Illuminated Facade (THREE / WISHES / PLEASE) ---
    {"start": 472,  "dur": 68,  "tail": 25, "f_hero": 492, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "THREE",  "w_screen": 0.44, "depth": 17.5, "uv_hero": (-0.04, 0.14), "yaw_off": 8.0,   "style": "bcc_led", "led_rows": 14, "color": (255, 252, 240), "glow": (255, 205, 115)},
    {"start": 498,  "dur": 58,  "tail": 18, "f_hero": 524, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "WISHES", "w_screen": 0.46, "depth": 16.0, "uv_hero": (0.02, -0.04), "yaw_off": 10.0,  "style": "glitch_mosaic", "color": (255, 255, 255), "glow": (255, 215, 140), "glitch_in": True},
    {"start": 528,  "dur": 46,  "tail": 0,  "f_hero": 554, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "PLEASE", "w_screen": 0.50, "depth": 13.5, "uv_hero": (0.04, 0.06),  "yaw_off": -8.0,  "style": "bcc_led", "led_rows": 14, "color": (245, 252, 255), "glow": (125, 225, 255)},

    # --- Shot 05 (574..729): Illuminated Boulevard Canyon (GET YOU / DIAMONDS / RUB YOUR FEET) ---
    {"start": 568,  "dur": 96,  "tail": 35, "f_hero": 592, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "GET YOU",       "w_screen": 0.42, "depth": 14.0, "uv_hero": (0.08, -0.02), "yaw_off": -6.0, "style": "bcc_led", "led_rows": 13, "color": (255, 232, 130), "glow": (255, 185, 55)},
    {"start": 598,  "dur": 122, "tail": 45, "f_hero": 638, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "DIAMONDS",      "w_screen": 0.48, "depth": 16.5, "uv_hero": (-0.02, 0.14), "yaw_off": 0.0,  "style": "bcc_led", "led_rows": 14, "color": (170, 248, 255), "glow": (45, 215, 255), "sweep": True},
    {"start": 644,  "dur": 88,  "tail": 45, "f_hero": 686, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "RUB YOUR FEET", "w_screen": 0.50, "depth": 15.0, "uv_hero": (0.0, -0.10),  "yaw_off": 0.0,  "style": "bcc_led", "led_rows": 13, "color": (248, 252, 255), "glow": (120, 220, 255)},

    # --- Shot 06 (730..981): 360° Barrel-Roll Glass Canyon 3D Persistence Tunnel! ---
    {"start": 726,  "dur": 165, "tail": 85, "f_hero": 750, "world_mode": "world_fixed", "orient": "camera_hero", "text": "DON'T NEED NO", "w_screen": 0.46, "depth": 14.5, "uv_hero": (0.0, -0.08),  "yaw_off": 8.0,  "tilt": -4.0, "style": "clean_glow", "color": (252, 254, 255), "glow": (120, 215, 255)},
    {"start": 758,  "dur": 165, "tail": 85, "f_hero": 788, "world_mode": "world_fixed", "orient": "camera_hero", "text": "SPECIAL",       "w_screen": 0.44, "depth": 14.5, "uv_hero": (0.02, 0.08),  "yaw_off": -8.0, "tilt": 4.0,  "style": "clean_glow", "color": (252, 254, 255), "glow": (120, 215, 255)},
    {"start": 802,  "dur": 155, "tail": 75, "f_hero": 838, "world_mode": "world_fixed", "orient": "camera_hero", "text": "OCCASION",      "w_screen": 0.48, "depth": 15.0, "uv_hero": (0.0, 0.0),    "yaw_off": 6.0,  "tilt": -2.0, "style": "clean_glow", "color": (242, 218, 255), "glow": (185, 110, 255)},
    {"start": 856,  "dur": 125, "tail": 65, "f_hero": 880, "world_mode": "world_fixed", "orient": "camera_hero", "text": "GIRL I",        "w_screen": 0.36, "depth": 14.5, "uv_hero": (0.0, -0.14),  "yaw_off": -5.0, "tilt": -2.0, "style": "clean_glow", "color": (255, 255, 255), "glow": (145, 220, 255)},
    {"start": 886,  "dur": 115, "tail": 55, "f_hero": 935, "world_mode": "world_fixed", "orient": "camera_hero", "text": "CELEBRATE IT",  "w_screen": 0.52, "depth": 15.0, "uv_hero": (0.0, 0.04),   "yaw_off": 0.0,  "tilt": 0.0,  "style": "chroma_hologram", "color": (255, 255, 255), "glow": (140, 225, 255), "glitch_in": True},

    # --- Shot 07 (982..1175): Canyon Pullout Roll Completion & Pink Climax (SO / GO / AHEAD AND / MAKE IT / YOUR) ---
    {"start": 968,  "dur": 98,  "tail": 45, "f_hero": 992,  "world_mode": "world_fixed", "orient": "camera_hero", "text": "SO",        "w_screen": 0.36, "depth": 14.0, "uv_hero": (-0.06, -0.02),"style": "bcc_led", "led_rows": 14, "color": (225, 250, 255), "glow": (55, 210, 255)},
    {"start": 990,  "dur": 98,  "tail": 45, "f_hero": 1014, "world_mode": "world_fixed", "orient": "camera_hero", "text": "GO",        "w_screen": 0.36, "depth": 14.5, "uv_hero": (0.08, 0.04),  "style": "bcc_led", "led_rows": 14, "color": (225, 250, 255), "glow": (55, 210, 255)},
    {"start": 1006, "dur": 112, "tail": 40, "f_hero": 1042, "world_mode": "world_fixed", "orient": "camera_hero", "text": "AHEAD AND", "w_screen": 0.52, "depth": 14.5, "uv_hero": (0.0, -0.08),  "style": "chroma_hologram", "color": (240, 252, 255), "glow": (75, 215, 255), "glitch_in": True},
    {"start": 1044, "dur": 128, "tail": 0,  "f_hero": 1096, "world_mode": "world_fixed", "orient": "camera_hero", "text": "MAKE IT",   "w_screen": 0.50, "depth": 15.0, "uv_hero": (0.0, -0.04),  "style": "bcc_led", "led_rows": 13, "color": (220, 250, 255), "glow": (45, 205, 255), "sweep": True},
    {"start": 1090, "dur": 85,  "tail": 0,  "f_hero": 1138, "world_mode": "world_fixed", "orient": "camera_hero", "text": "YOUR",      "w_screen": 0.46, "depth": 15.0, "uv_hero": (0.0, 0.14),   "style": "bcc_led", "led_rows": 14, "color": (255, 200, 232), "glow": (255, 55, 165), "sweep": True},

    # --- Shot 08 (1176..1415): Chorus Drop Golden Godray Skyline (Exact AEP 1176..1415!) ---
    {"start": 1176, "dur": 104, "tail": 24, "f_hero": 1192, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "CHECKLIST",     "w_screen": 0.50, "depth": 18.0, "uv_hero": (-0.02, 0.04), "style": "bcc_led", "led_rows": 14, "color": (225, 252, 255), "glow": (45, 205, 255), "has_flare": True, "z_occ": False, "stagger": 0.45, "char_dur": 4.0},
    {"start": 1222, "dur": 72,  "tail": 16, "f_hero": 1236, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "1",             "w_screen": 0.30, "depth": 15.5, "uv_hero": (0.14, -0.06), "style": "bcc_led", "led_rows": 14, "color": (235, 252, 255), "glow": (65, 210, 255), "z_occ": False},
    {"start": 1240, "dur": 68,  "tail": 16, "f_hero": 1256, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "2",             "w_screen": 0.30, "depth": 16.0, "uv_hero": (-0.08, 0.04), "style": "bcc_led", "led_rows": 14, "color": (235, 252, 255), "glow": (65, 210, 255), "z_occ": False},
    {"start": 1264, "dur": 56,  "tail": 12, "f_hero": 1280, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "3",             "w_screen": 0.32, "depth": 16.5, "uv_hero": (0.12, 0.08),  "style": "bcc_led", "led_rows": 14, "color": (235, 252, 255), "glow": (65, 210, 255), "z_occ": False},
    {"start": 1291, "dur": 48,  "tail": 14, "f_hero": 1308, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "YOU",           "w_screen": 0.42, "depth": 16.0, "uv_hero": (-0.10, -0.06),"style": "bcc_led", "led_rows": 13, "color": (195, 248, 255), "glow": (35, 195, 255), "z_occ": False, "stagger": 0.45, "char_dur": 4.0},
    {"start": 1306, "dur": 46,  "tail": 14, "f_hero": 1322, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "CAN",           "w_screen": 0.42, "depth": 16.5, "uv_hero": (0.10, 0.04),  "style": "bcc_led", "led_rows": 13, "color": (195, 248, 255), "glow": (35, 195, 255), "z_occ": False},
    {"start": 1318, "dur": 68,  "tail": 22, "f_hero": 1344, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "TELL ME",       "w_screen": 0.46, "depth": 17.5, "uv_hero": (0.02, -0.14), "yaw_off": -10.0, "style": "bcc_led", "led_rows": 13, "color": (225, 252, 255), "glow": (45, 215, 255), "z_occ": False},
    {"start": 1344, "dur": 68,  "tail": 0,  "f_hero": 1378, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "WHAT YOU NEED", "w_screen": 0.54, "depth": 17.5, "uv_hero": (0.02, 0.14),  "yaw_off": 10.0,  "style": "bcc_led", "led_rows": 13, "color": (225, 252, 255), "glow": (45, 215, 255), "sweep": True, "z_occ": False},
    {"start": 1392, "dur": 24,  "tail": 0,  "f_hero": 1406, "world_mode": "void_space",  "text": "BABY",          "w_screen": 0.44, "depth": 15.0, "uv_hero": (0.0, 0.0),    "style": "gold_bevel", "color": (255, 240, 195), "glow": (255, 190, 90)},

    # --- Shot 09 (1416..1547): Cozy Sunset HarborTown Tilt-Shift -> Water Plunge ---
    {"start": 1418, "dur": 68,  "tail": 22, "f_hero": 1448, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "CHECK THIS", "w_screen": 0.46, "depth": 14.5, "uv_hero": (-0.02, -0.02), "yaw_off": -6.0, "style": "bcc_led", "led_rows": 14, "color": (230, 254, 255), "glow": (75, 230, 255), "z_occ": False},
    {"start": 1474, "dur": 36,  "tail": 18, "f_hero": 1486, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "A",          "w_screen": 0.30, "depth": 15.0, "uv_hero": (-0.16, -0.10), "yaw_off": 12.0, "style": "bcc_led", "led_rows": 14, "color": (240, 255, 255), "glow": (125, 235, 255), "z_occ": False},
    {"start": 1484, "dur": 36,  "tail": 18, "f_hero": 1496, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "B",          "w_screen": 0.30, "depth": 16.5, "uv_hero": (-0.02, -0.04), "yaw_off": 0.0,  "style": "bcc_led", "led_rows": 14, "color": (240, 255, 255), "glow": (125, 235, 255), "z_occ": False},
    {"start": 1495, "dur": 38,  "tail": 14, "f_hero": 1510, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "C",          "w_screen": 0.30, "depth": 18.0, "uv_hero": (0.14, 0.02),   "yaw_off": -12.0,"style": "bcc_led", "led_rows": 14, "color": (240, 255, 255), "glow": (125, 235, 255), "z_occ": False},
    {"start": 1524, "dur": 24,  "tail": 0,  "f_hero": 1536, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "YOU",        "w_screen": 0.38, "depth": 14.0, "uv_hero": (0.0, 0.04),    "style": "clean_glow", "color": (225, 255, 255), "glow": (75, 235, 255), "z_occ": False},

    # --- Shot 10A (1548..1585): OPEN UNDERWATER SEA-LANTERN CANAL + 525Hz Low-Pass! ---
    {"start": 1548, "dur": 38,  "tail": 0,  "f_hero": 1564, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "YOU MAKE IT", "w_screen": 0.50, "depth": 11.5, "uv_hero": (0.0, 0.0), "style": "bcc_led", "led_rows": 13, "color": (215, 254, 255), "glow": (45, 225, 255), "z_occ": False},

    # --- Shot 10B (1586..1708): Glossy Wet Night Waterfront (LOOK / LOOK SO EASY / ON THE / GUEST LIST) ---
    {"start": 1586, "dur": 26,  "tail": 10, "f_hero": 1596, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "LOOK",         "w_screen": 0.38, "depth": 16.0, "uv_hero": (0.0, -0.05), "yaw_off": -4.0, "style": "bcc_led", "led_rows": 14, "color": (225, 252, 255), "glow": (75, 225, 255), "z_occ": False, "stagger": 0.45, "char_dur": 4.5},
    {"start": 1598, "dur": 56,  "tail": 24, "f_hero": 1624, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "LOOK SO EASY", "w_screen": 0.50, "depth": 16.5, "uv_hero": (0.0, 0.14),  "yaw_off": -6.0, "style": "bcc_led", "led_rows": 13, "color": (225, 252, 255), "glow": (75, 225, 255), "z_occ": False},
    {"start": 1614, "dur": 58,  "tail": 20, "f_hero": 1644, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "ON THE",       "w_screen": 0.40, "depth": 16.5, "uv_hero": (-0.08, -0.14),"yaw_off": 8.0, "style": "bcc_led", "led_rows": 13, "color": (225, 252, 255), "glow": (55, 215, 255), "z_occ": False},
    {"start": 1642, "dur": 66,  "tail": 0,  "f_hero": 1678, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "GUEST LIST",   "w_screen": 0.48, "depth": 16.0, "uv_hero": (0.0, 0.02),  "yaw_off": 0.0,  "style": "bcc_led", "led_rows": 14, "color": (235, 253, 255), "glow": (80, 225, 255), "sweep": True, "z_occ": False},

    # --- Shot 11 (1709..1925): Grand Bridge Night-to-Day Wipe + Upper Overhead Truss! ---
    {"start": 1709, "dur": 76,  "tail": 24, "f_hero": 1726, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "IT'S YOU AND ME",   "w_screen": 0.50, "depth": 19.5, "uv_hero": (0.0, 0.04),  "style": "clean_glow", "color": (250, 254, 255), "glow": (115, 215, 255), "z_occ": False, "stagger": 0.55, "char_dur": 5.0},
    {"start": 1746, "dur": 86,  "tail": 24, "f_hero": 1796, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "WE GON' NEED SOME", "w_screen": 0.54, "depth": 20.0, "uv_hero": (0.0, -0.04), "style": "clean_glow", "color": (245, 252, 255), "glow": (115, 215, 255), "z_occ": False},
    {"start": 1820, "dur": 105, "tail": 0,  "f_hero": 1882, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "PRIVACY",           "w_screen": 0.52, "depth": 36.0, "uv_hero": (0.0, -0.05), "style": "bcc_led", "led_rows": 14, "color": (195, 248, 255), "glow": (35, 195, 255), "glitch_in": True, "sweep": True, "z_occ": False},

    # --- Shot 12 (1926..2125): Evening Neon Skyline + Sky Voxel Constellation + Fireworks ---
    {"start": 1926, "dur": 76,  "tail": 22, "f_hero": 1940, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "I CAN GIVE YOU WHAT YOU WANT", "w_screen": 0.58, "depth": 23.0, "uv_hero": (0.0, 0.04),  "style": "bcc_led", "led_rows": 13, "color": (225, 252, 255), "glow": (85, 220, 255), "sweep": True, "z_occ": False, "stagger": 0.25, "char_dur": 3.5},
    {"start": 1984, "dur": 72,  "tail": 22, "f_hero": 2020, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "YOU JUST NEED TO",             "w_screen": 0.54, "depth": 20.5, "uv_hero": (0.0, -0.05), "style": "bcc_led", "led_rows": 13, "color": (235, 252, 255), "glow": (115, 220, 255), "z_occ": False},
    {"start": 2032, "dur": 74,  "tail": 18, "f_hero": 2074, "world_mode": "world_fixed", "orient": "horizon_wall", "text": "PUT IT ON A",                  "w_screen": 0.48, "depth": 20.0, "uv_hero": (0.0, 0.05),  "style": "bcc_led", "led_rows": 13, "color": (225, 250, 255), "glow": (95, 220, 255), "z_occ": False},

    # --- Shot 13 (2126..2359): Serene Dark Pure-Black CHECKLIST Finale (fades cleanly before 39.0s) ---
    {"start": 2124, "dur": 202, "tail": 0,  "f_hero": 2220, "world_mode": "void_space", "text": "CHECKLIST", "w_screen": 0.44, "depth": 18.0, "uv_hero": (0.0, 0.0), "style": "bcc_led", "led_rows": 13, "color": (195, 248, 255), "glow": (55, 200, 255), "flicker": True, "fade_out_end": True},
]


def build_horizon_frame_rotation(R_bl: np.ndarray):
    fwd = -R_bl[:, 2]
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, world_up))) > 0.92:
        return R_bl[:, 0], R_bl[:, 1]
    right = np.cross(fwd, world_up)
    right /= max(1e-9, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    up /= max(1e-9, float(np.linalg.norm(up)))
    return right, up


def rotate_about_axis(v: np.ndarray, axis: np.ndarray, rad: float):
    c, s = math.cos(rad), math.sin(rad)
    return v * c + np.cross(axis, v) * s + axis * float(np.dot(axis, v)) * (1.0 - c)


def resolve_world_lyric_placement(item, frames_meta, W, H):
    wmode = item.get("world_mode", "world_fixed")
    s_f = max(0, min(2359, int(item["start"])))
    e_f = max(s_f, min(2359, int(item["start"] + item["dur"] - 1)))
    f_hero = max(0, min(2359, int(item.get("f_hero", (s_f + e_f) // 2))))
    mh = frames_meta[str(f_hero + 1)]
    c_h = np.array(mh["pos_bl"], dtype=np.float64)
    R_h = np.array(mh["R_bl"], dtype=np.float64)
    f_px_h = float(W) * (mh["lens_mm"] / 36.0)
    fwd_h = -R_h[:, 2]

    depth = float(item.get("depth", 17.0))
    ux, vy = item.get("uv_hero", (0.0, 0.0))
    dx_m = float(ux) * float(W) * depth / f_px_h
    dy_m = -float(vy) * float(H) * depth / f_px_h

    w_screen = float(item.get("w_screen", 0.48))
    hw_m = (w_screen * float(W) * depth / f_px_h) * 0.5
    if item.get("style") == "trim_ring":
        hh_m = hw_m
    elif item.get("style") == "stage_billboard":
        hh_m = hw_m * (360.0 / 1280.0)
    else:
        hh_m = hw_m * (320.0 / 1280.0)

    tilt_rad = math.radians(float(item.get("tilt", 0.0)))
    yaw_rad = math.radians(float(item.get("yaw_off", 0.0)))

    orient = item.get("orient", "horizon_wall")
    if orient == "camera_hero" or wmode == "void_space":
        u_base, v_base = R_h[:, 0].copy(), R_h[:, 1].copy()
    else:
        u_base, v_base = build_horizon_frame_rotation(R_h)

    u_yaw = rotate_about_axis(u_base, v_base, yaw_rad)
    v_yaw = v_base.copy()
    u_w = u_yaw * math.cos(tilt_rad) + v_yaw * math.sin(tilt_rad)
    v_w = -u_yaw * math.sin(tilt_rad) + v_yaw * math.cos(tilt_rad)
    u_w /= max(1e-9, float(np.linalg.norm(u_w)))
    v_w /= max(1e-9, float(np.linalg.norm(v_w)))

    c_w = c_h + fwd_h * depth + R_h[:, 0] * dx_m + R_h[:, 1] * dy_m

    # Guard against accidental OOB clipping at hero framing (plus start frame on backward-moving Shot 12)
    if wmode == "world_fixed" and item.get("text", ""):
        hero_shot = mh["shot_id"]
        check_fs = [f_hero]
        if hero_shot == 13 and str(s_f + 1) in frames_meta and frames_meta[str(s_f + 1)]["shot_id"] == hero_shot:
            check_fs.append(s_f)
        max_span_x = 0.0
        for cf in check_fs:
            mc = frames_meta[str(cf + 1)]
            cc = np.array(mc["pos_bl"], dtype=np.float64)
            Rc = np.array(mc["R_bl"], dtype=np.float64)
            fc = float(W) * (mc["lens_mm"] / 36.0)
            xs = []
            for corner in (
                c_w - u_w * hw_m + v_w * hh_m,
                c_w + u_w * hw_m + v_w * hh_m,
                c_w + u_w * hw_m - v_w * hh_m,
                c_w - u_w * hw_m - v_w * hh_m,
            ):
                rel_c = Rc.T @ (corner - cc)
                zc = -float(rel_c[2])
                if zc <= 2.5:
                    xs = []
                    break
                xs.append(W * 0.5 + fc * (float(rel_c[0]) / zc))
            if xs:
                max_span_x = max(max_span_x, max(xs) - min(xs))
        if max_span_x > W * 0.80:
            shrink = (W * 0.80) / max_span_x
            hw_m *= shrink
            hh_m *= shrink

    return c_w, u_w, v_w, hw_m, hh_m, depth, ux


def draw_anamorphic_flare(frame_f32: np.ndarray, cx: int, cy: int, color_bgr, intensity: float, width_px: int):
    """Smooth exponential anamorphic horizontal optical flare + central starburst (NO crude stick lines!)."""
    H, W = frame_f32.shape[:2]
    if intensity <= 0.02 or cy < -80 or cy >= H + 80:
        return
    y0, y1 = max(0, cy - 42), min(H, cy + 42)
    x0, x1 = max(0, cx - width_px), min(W, cx + width_px)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dy = np.abs(yy - float(cy))
    dx = np.abs(xx - float(cx))
    streak = np.exp(-dy / 2.2) * np.exp(-dx / (width_px * 0.34))
    halo = np.exp(-((dy ** 2) / (18.0 ** 2) + (dx ** 2) / (46.0 ** 2)))
    fl = (streak * 0.90 + halo * 0.65)[..., None] * np.array(color_bgr, dtype=np.float32)[None, None, :] * intensity
    roi = frame_f32[y0:y1, x0:x1]
    frame_f32[y0:y1, x0:x1] = np.clip(roi + fl, 0, 255)


def composite_lyrics_on_frame(frame_f32: np.ndarray, depth_map: np.ndarray, mf: dict, gf: int, beat_hit: float, resolved_lyrics):
    H, W = frame_f32.shape[:2]
    c_pos = np.array(mf["pos_bl"], dtype=np.float64)
    R_bl = np.array(mf["R_bl"], dtype=np.float64)
    f_px = float(W) * (mf["lens_mm"] / 36.0)

    draw_list = []
    for item_idx, (item, c_w, u_w, v_w, hw_m, hh_m, res_d, res_ux) in enumerate(resolved_lyrics):
        s_f = item["start"]
        dur = item["dur"]
        tail = item.get("tail", 0)
        if not (s_f <= gf < s_f + dur + tail):
            continue
        age = float(gf - s_f)
        age_u = age / max(1.0, float(dur))
        wmode = item.get("world_mode", "world_fixed")

        if wmode == "void_space":
            d_dyn = res_d * (1.07 - 0.14 * min(1.3, age_u))
            cur_c = c_pos + (-R_bl[:, 2]) * d_dyn + R_bl[:, 1] * (-float(item.get("uv_hero", (0, 0))[1]) * float(H) * d_dyn / f_px)
            tilt_r = math.radians(float(item.get("tilt", 0.0)))
            cur_u = R_bl[:, 0] * math.cos(tilt_r) + R_bl[:, 1] * math.sin(tilt_r)
            cur_v = -R_bl[:, 0] * math.sin(tilt_r) + R_bl[:, 1] * math.cos(tilt_r)
        else:
            cur_c, cur_u, cur_v = c_w, u_w, v_w

        corners_w = [
            cur_c - cur_u * hw_m + cur_v * hh_m,
            cur_c + cur_u * hw_m + cur_v * hh_m,
            cur_c + cur_u * hw_m - cur_v * hh_m,
            cur_c - cur_u * hw_m - cur_v * hh_m,
        ]
        dst = []
        depths = []
        behind = False
        for cw in corners_w:
            rel = R_bl.T @ (cw - c_pos)
            zc = -float(rel[2])
            if zc <= 0.65:
                behind = True
                break
            dst.append([W * 0.5 + f_px * (float(rel[0]) / zc), H * 0.5 - f_px * (float(rel[1]) / zc)])
            depths.append(zc)
        if behind:
            continue

        dst_np = np.array(dst, dtype=np.float32)
        min_x, max_x = float(dst_np[:, 0].min()), float(dst_np[:, 0].max())
        min_y, max_y = float(dst_np[:, 1].min()), float(dst_np[:, 1].max())
        if max_x < -40 or min_x >= W + 40 or max_y < -40 or min_y >= H + 40:
            continue
        draw_list.append((float(np.mean(depths)), item_idx, item, dst_np, depths, age, float(dur), float(tail), float(res_d)))

    draw_list.sort(key=lambda x: -x[0])

    for mean_d, item_idx, item, dst_np, depths, age, active_dur, tail_dur, res_d in draw_list:
        res_card = get_animated_card_frame(item_idx, item, age, active_dur, tail_dur, beat_hit, gf)
        if res_card is None:
            continue
        rgb_img, a_img, core_img, boost, alpha_env = res_card
        wmode = item.get("world_mode", "world_fixed")
        if wmode == "world_fixed":
            if mean_d < res_d * 0.68:
                near_u = float(np.clip((mean_d - res_d * 0.36) / max(0.5, res_d * 0.32), 0.0, 1.0))
                near_fade = near_u ** 1.35
                if near_fade <= 0.015:
                    continue
                boost *= near_fade
                alpha_env *= near_fade
            elif mean_d > res_d * 3.8:
                far_fade = float(np.clip(1.0 - (mean_d - res_d * 3.8) / (res_d * 3.5), 0.15, 1.0))
                boost *= far_fade
                alpha_env *= far_fade

        ch, cw = rgb_img.shape[:2]
        src_pts = np.float32([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]])

        x0 = max(0, int(math.floor(dst_np[:, 0].min())) - 4)
        y0 = max(0, int(math.floor(dst_np[:, 1].min())) - 4)
        x1 = min(W, int(math.ceil(dst_np[:, 0].max())) + 4)
        y1 = min(H, int(math.ceil(dst_np[:, 1].max())) + 4)
        bw, bh = x1 - x0, y1 - y0
        if bw <= 2 or bh <= 2:
            continue

        dst_local = dst_np.copy()
        dst_local[:, 0] -= float(x0)
        dst_local[:, 1] -= float(y0)
        M = cv2.getPerspectiveTransform(src_pts, dst_local)

        w_rgb = cv2.warpPerspective(rgb_img, M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        w_a = cv2.warpPerspective(a_img, M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        w_core = cv2.warpPerspective(core_img, M, (bw, bh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

        vis_z = np.ones((bh, bw), dtype=np.float32)
        if item.get("z_occ", True) and wmode != "void_space":
            try:
                A_mat = np.array([
                    [dst_local[0, 0], dst_local[0, 1], 1.0],
                    [dst_local[1, 0], dst_local[1, 1], 1.0],
                    [dst_local[2, 0], dst_local[2, 1], 1.0],
                ], dtype=np.float64)
                b_vec = np.array([1.0 / depths[0], 1.0 / depths[1], 1.0 / depths[2]], dtype=np.float64)
                ca, cb, cc = np.linalg.solve(A_mat, b_vec)
                ly, lx = np.mgrid[0:bh, 0:bw].astype(np.float32)
                inv_z = ca * lx + cb * ly + cc
                lyric_z = 1.0 / np.maximum(inv_z, 1e-4)
                city_z_roi = depth_map[y0:y1, x0:x1]
                vis_z = np.clip((city_z_roi - (lyric_z - 0.18)) / 0.38, 0.0, 1.0)
            except np.linalg.LinAlgError:
                pass

        roi_bg = frame_f32[y0:y1, x0:x1, :]
        # Localized glyph-only soft drop shadow + dark rim for high contrast on bright daylight/sunset skies (ZERO rectangular box!)
        roi_luma = (0.114 * roi_bg[:, :, 0] + 0.587 * roi_bg[:, :, 1] + 0.299 * roi_bg[:, :, 2]) / 255.0
        bright_factor = np.clip((roi_luma - 0.35) / 0.45, 0.0, 1.0)
        glyph_shadow_tight = cv2.GaussianBlur(w_core, (0, 0), sigmaX=4.5, borderType=cv2.BORDER_CONSTANT)
        glyph_shadow_wide = cv2.GaussianBlur(np.roll(w_core, 5, axis=0), (0, 0), sigmaX=10.5, borderType=cv2.BORDER_CONSTANT)
        shadow_strength = 0.40 + 0.32 * bright_factor
        glyph_dim = np.clip(np.maximum(glyph_shadow_tight * 0.85, glyph_shadow_wide) * vis_z * alpha_env * shadow_strength, 0.0, 0.68)
        roi_shadowed = roi_bg * (1.0 - glyph_dim[..., None])

        glow_contrib = w_rgb * (boost * vis_z)[..., None]
        c_norm = np.clip(glow_contrib / 255.0, 0.0, 3.8)
        roi_n = np.clip(roi_shadowed / 255.0, 0.0, 1.0)
        out_n = roi_n + (1.0 - roi_n) * (1.0 - np.exp(-c_norm * 1.45))
        core_blend = np.clip(w_core * vis_z * alpha_env * 0.48, 0.0, 1.0)[..., None]
        frame_f32[y0:y1, x0:x1, :] = np.clip(
            (out_n * 255.0) * (1.0 - core_blend) + np.clip(glow_contrib, 0, 255) * core_blend,
            0, 255,
        )

        # Starfield / Beat Trim Rings & Exponential Optical Flares!
        cx_r, cy_r = int((dst_np[0, 0] + dst_np[2, 0]) * 0.5), int((dst_np[0, 1] + dst_np[2, 1]) * 0.5)
        if item.get("has_ring", False) and alpha_env > 0.12:
            rad_r = max(28, int(0.16 * (x1 - x0 + y1 - y0)))
            sweep_deg = (age / max(1.0, active_dur)) * 310.0
            ang_trim = min(330.0, (age / max(1.0, active_dur * 0.45)) * 330.0)
            col_r = (140 * alpha_env, 210 * alpha_env, 255 * alpha_env) if item.get("style") == "gold_bevel" else (235 * alpha_env, 245 * alpha_env, 255 * alpha_env)
            cv2.ellipse(frame_f32, (cx_r, cy_r), (rad_r, int(rad_r * 0.94)), -18, sweep_deg - ang_trim, sweep_deg, col_r, 3, lineType=cv2.LINE_AA)
        if item.get("has_arc", False) and alpha_env > 0.12:
            rad_a = int(W * 0.34)
            prog = age / max(1.0, active_dur)
            cv2.ellipse(frame_f32, (cx_r + int(W * 0.04), cy_r + int(H * 0.24)), (rad_a, rad_a), 0, -145 + prog * 35, -35 + prog * 45, (230 * alpha_env, 245 * alpha_env, 255 * alpha_env), 3, lineType=cv2.LINE_AA)
        if item.get("has_flare", False) and alpha_env > 0.15:
            fl_col = (145, 205, 255) if item.get("style") == "gold_bevel" else (255, 225, 165)
            draw_anamorphic_flare(frame_f32, cx_r, cy_r, fl_col, intensity=0.52 * alpha_env, width_px=int(W * 0.36))

    return np.clip(frame_f32, 0, 255)


def apply_filmic_transitions_and_motion(frame_f32: np.ndarray, gf: int, meta_item: dict, prev_R, next_R, beat_env: float):
    H, W = frame_f32.shape[:2]
    out = frame_f32

    # Velocity-driven directional/rotational motion blur (RSMB) on whip-pans & barrel rolls!
    if prev_R is not None and next_R is not None and not meta_item.get("skip_3d", False):
        R_cur = np.array(meta_item["R_bl"], dtype=np.float64)
        ang_delta = float(np.linalg.norm(R_cur - prev_R))
        if ang_delta > 0.025:
            blur_str = min(0.024, ang_delta * 0.085)
            M1 = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), blur_str * 180.0 / math.pi, 1.0 + blur_str * 0.45)
            M2 = cv2.getRotationMatrix2D((W * 0.5, H * 0.5), -blur_str * 180.0 / math.pi, 1.0 - blur_str * 0.45)
            b1 = cv2.warpAffine(out, M1, (W, H), borderMode=cv2.BORDER_REPLICATE)
            b2 = cv2.warpAffine(out, M2, (W, H), borderMode=cv2.BORDER_REPLICATE)
            out = out * 0.52 + b1 * 0.24 + b2 * 0.24

    # S_WarpChroma brief RGB edge pulse on hard bass drops!
    if gf in (466, 467, 468, 469, 470, 573, 574, 575, 1024, 1025, 1175, 1176, 1177, 1547, 1548, 1714, 1715):
        sh_px = 6
        b_ch = np.roll(out[:, :, 0], -sh_px, axis=1)
        r_ch = np.roll(out[:, :, 2], +sh_px, axis=1)
        out[:, :, 0] = out[:, :, 0] * 0.6 + b_ch * 0.4
        out[:, :, 2] = out[:, :, 2] * 0.6 + r_ch * 0.4

    # Filmic Luma Flashes on exact reference beat cuts + Shot 01 dusk->night wipe flash!
    fl = 0.0
    if 91 <= gf <= 102:
        fl = math.exp(-((gf - 96.0) / 2.4) ** 2) * 0.56
    elif 465 <= gf <= 475:
        fl = math.exp(-((gf - 470.0) / 2.5) ** 2) * 0.65
    elif 571 <= gf <= 578:
        fl = math.exp(-((gf - 574.0) / 2.0) ** 2) * 0.42
    elif 1020 <= gf <= 1030:
        fl = math.exp(-((gf - 1024.0) / 2.2) ** 2) * 0.45
    elif 1171 <= gf <= 1183:
        fl = math.exp(-((gf - 1176.0) / 2.6) ** 2) * 0.68
    elif 1541 <= gf <= 1550:
        fl = math.exp(-((gf - 1546.0) / 2.2) ** 2) * 0.55
    if fl > 0.01:
        flash_col = np.array([255, 232, 195], dtype=np.float32) if 1538 <= gf <= 1552 else (
            np.array([225, 244, 255], dtype=np.float32) if gf > 1100 else np.array([255, 250, 245], dtype=np.float32)
        )
        # Screen-style optical bloom flash preserving skyscraper highlights (no solid 255 whiteout!)
        out = out + (flash_col - out * 0.35) * fl

    return np.clip(out, 0, 255).astype(np.uint8)


class _G:
    pass


def _init_worker(blender_dir_str, meta_dict, beats_list, out_dir_str, w, h):
    _G.W, _G.H = w, h
    _G.grids = FrameGrids(w, h)
    _G.blender_dir = Path(blender_dir_str)
    _G.meta = meta_dict
    _G.beats = beats_list
    _G.out_dir = Path(out_dir_str)
    _G.depth_max_m = float(meta_dict.get("depth_max_m", 450.0))
    _G.resolved = []
    for item in FULL39S_LYRICS:
        res = resolve_world_lyric_placement(item, meta_dict["frames"], w, h)
        _G.resolved.append((item, *res))


def _process_single_frame(gf: int):
    bf = gf + 1
    mf = _G.meta["frames"][str(bf)]
    img_path = _G.blender_dir / mf["file"]
    d_rel = mf.get("depth_file") or mf.get("mist_file")
    use_linear = "depth_file" in mf
    depth_path = _G.blender_dir / d_rel

    if mf.get("skip_3d", False) or not img_path.exists():
        rgba = np.zeros((_G.H, _G.W, 4), dtype=np.uint8)
        depth_img = np.full((_G.H, _G.W), 65535 if use_linear else 255, dtype=np.uint16 if use_linear else np.uint8)
    else:
        rgba = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            rgba = np.zeros((_G.H, _G.W, 4), dtype=np.uint8)
        elif rgba.shape[1] != _G.W or rgba.shape[0] != _G.H:
            rgba = cv2.resize(rgba, (_G.W, _G.H), interpolation=cv2.INTER_LINEAR)
        depth_img = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED) if depth_path.exists() else None
        if depth_img is None:
            depth_img = np.full((_G.H, _G.W), 65535 if use_linear else 255, dtype=np.uint16 if use_linear else np.uint8)
        else:
            if depth_img.ndim == 3:
                depth_img = depth_img[:, :, 0]
            if depth_img.shape[1] != _G.W or depth_img.shape[0] != _G.H:
                depth_img = cv2.resize(depth_img, (_G.W, _G.H), interpolation=cv2.INTER_NEAREST)

    beat_env = _G.beats[gf] if gf < len(_G.beats) else 0.0
    comp_f32, depth_map = composite_scene_atmosphere(_G.grids, rgba, depth_img, mf, gf, beat_env, _G.depth_max_m, use_linear)
    comp_f32 = composite_lyrics_on_frame(comp_f32, depth_map, mf, gf, beat_env, _G.resolved)

    prev_R = np.array(_G.meta["frames"][str(bf - 1)]["R_bl"], dtype=np.float64) if str(bf - 1) in _G.meta["frames"] else None
    next_R = np.array(_G.meta["frames"][str(bf + 1)]["R_bl"], dtype=np.float64) if str(bf + 1) in _G.meta["frames"] else None
    final_bgr = apply_filmic_transitions_and_motion(comp_f32, gf, mf, prev_R, next_R, beat_env)

    out_p = _G.out_dir / f"f_{gf + 1:04d}.png"
    cv2.imwrite(str(out_p), final_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return gf


def encode_mp4(frame_pattern: str, out_mp4: Path, fps: int = 60, audio_path: Path = None, ss_sec: float = 0.0, n_frames: int = None, start_num: int = 1):
    ffmpeg = shutil.which("ffmpeg") or r"C:\ffmpeg-master-latest-win64-gpl\bin\ffmpeg.EXE"
    cmd = [ffmpeg, "-y", "-framerate", str(fps), "-start_number", str(start_num), "-i", frame_pattern]
    if audio_path and audio_path.exists():
        if ss_sec > 0:
            cmd += ["-ss", f"{ss_sec:.4f}"]
        cmd += ["-i", str(audio_path), "-c:a", "aac", "-b:a", "192k"]
    if n_frames is not None:
        cmd += ["-frames:v", str(n_frames), "-t", f"{n_frames / float(fps):.4f}"]
    elif audio_path and audio_path.exists():
        cmd += ["-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)]
    subprocess.run(cmd, check=True)


def build_qa_sheet(frame_dir: Path, frame_nums: list, labels: list, out_path: Path, cols: int = 4, tile_w: int = 480, tile_h: int = 270):
    tiles = []
    for fno, lbl in zip(frame_nums, labels):
        img = cv2.imread(str(frame_dir / f"f_{fno:04d}.png"))
        if img is None:
            img = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        else:
            img = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.putText(img, lbl, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        tiles.append(img)
    pad = (cols - len(tiles) % cols) % cols
    tiles += [np.zeros((tile_h, tile_w, 3), dtype=np.uint8)] * pad
    rows = [np.hstack(tiles[r * cols : (r + 1) * cols]) for r in range(len(tiles) // cols)]
    cv2.imwrite(str(out_path), np.vstack(rows))


def main():
    parser = argparse.ArgumentParser(description="AE-Boy BCC LED & Han-Animate 60FPS Compositor (v5)")
    parser.add_argument("--blender-dir", type=str, default=str(DEFAULT_BLENDER_DIR))
    parser.add_argument("--mode", type=str, default="both", choices=["full39s", "showreel8s", "segments", "both", "keyframes"])
    parser.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4) - 1))
    args = parser.parse_args()

    t0 = time.time()
    blender_dir = Path(args.blender_dir)
    meta = json.load(open(blender_dir / "aep_full39s_meta.json", "r", encoding="utf-8"))
    W, H = int(meta["width"]), int(meta["height"])
    total_frames = int(meta["total_frames"])

    audio_full = AUDIO_DIR / "checklist_original_48k.wav"
    audio_8s = AUDIO_DIR / "checklist_authentic_8seg_8s_v2.wav"
    if not audio_8s.exists():
        audio_8s = AUDIO_DIR / "checklist_authentic_8seg_8s.wav"

    beats = compute_audio_beat_envelope(audio_full, total_frames, fps=60.0)

    if args.mode == "keyframes":
        kf_dir = ROOT_DIR / "_cache" / "final_keyframes_v5"
        kf_dir.mkdir(parents=True, exist_ok=True)
        present = sorted(int(p.stem.split("_")[1]) for p in blender_dir.glob("f_*.png"))
        _init_worker(str(blender_dir), meta, beats, str(kf_dir), W, H)
        for bf in present:
            _process_single_frame(bf - 1)
        lbls = [f"S{meta['frames'][str(bf)]['shot_id']:02d} f={bf-1}" for bf in present]
        qa_p = blender_dir / "keytest_composed_v5.jpg"
        build_qa_sheet(kf_dir, present, lbls, qa_p, cols=4, tile_w=480, tile_h=270)
        print(f"Composed {len(present)} keytest frames -> {qa_p}")
        return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SEG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_39S_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_8S_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Compositing {total_frames} frames ({W}x{H}) across {args.workers} workers...")
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(blender_dir), meta, beats, str(FINAL_39S_DIR), W, H),
    ) as ex:
        done = 0
        for _ in ex.map(_process_single_frame, range(total_frames), chunksize=24):
            done += 1
            if done % 240 == 0 or done == total_frames:
                print(f"  Composited {done}/{total_frames} frames ({time.time()-t0:.1f}s)", flush=True)

    if args.mode in ("full39s", "both"):
        master_mp4 = OUT_DIR / "Greenfield_LuBei_Checklist_Full39s_60FPS_Master.mp4"
        encode_mp4(str(FINAL_39S_DIR / "f_%04d.png"), master_mp4, fps=60, audio_path=audio_full, start_num=1)
        sample_gfs = [20, 45, 98, 132, 185, 274, 312, 374, 448, 492, 524, 592, 638, 686, 750, 788, 838, 935, 1042, 1096, 1138, 1208, 1284, 1344, 1378, 1448, 1510, 1564, 1612, 1678, 1875, 2068]
        lbls = [f"f={g:04d} S{meta['frames'][str(g+1)]['shot_id']:02d}" for g in sample_gfs]
        build_qa_sheet(FINAL_39S_DIR, [g + 1 for g in sample_gfs], lbls, OUT_DIR / "Greenfield_Full39s_32Frames_QA_Sheet.png", cols=4, tile_w=480, tile_h=270)
        print("Encoded Master:", master_mp4)

    if args.mode in ("segments", "both"):
        seg_ranges = {}
        for s in meta["shots"]:
            sid = s["seg_id"]
            if sid not in seg_ranges:
                seg_ranges[sid] = [s["f0"], s["f0"] + s["nf"]]
            else:
                seg_ranges[sid][1] = max(seg_ranges[sid][1], s["f0"] + s["nf"])
        for sid in sorted(seg_ranges.keys()):
            f0, f1 = seg_ranges[sid]
            nf = f1 - f0
            seg_mp4 = SEG_OUT_DIR / f"Seg{sid:02d}_60FPS.mp4"
            encode_mp4(str(FINAL_39S_DIR / "f_%04d.png"), seg_mp4, fps=60, audio_path=audio_full, ss_sec=f0 / 60.0, n_frames=nf, start_num=f0 + 1)
            print(f"Encoded Seg {sid:02d}: f={f0}..{f1-1} ({nf}f) -> {seg_mp4.name}")

    if args.mode in ("showreel8s", "both"):
        slices_f0 = [110, 360, 740, 1190, 1425, 1548, 1716, 1940]
        idx_out = 1
        qa_show_nums, qa_show_lbls = [], []
        for s_idx, src_f0 in enumerate(slices_f0, start=1):
            for k in range(60):
                src_p = FINAL_39S_DIR / f"f_{src_f0 + k + 1:04d}.png"
                dst_p = FINAL_8S_DIR / f"f_{idx_out:04d}.png"
                shutil.copy2(src_p, dst_p)
                if k in (8, 22, 38, 52):
                    qa_show_nums.append(idx_out)
                    qa_show_lbls.append(f"SEG{s_idx} f={k:02d}")
                idx_out += 1
        show_mp4 = OUT_DIR / "Greenfield_LuBei_Checklist_True60FPS_Showreel.mp4"
        encode_mp4(str(FINAL_8S_DIR / "f_%04d.png"), show_mp4, fps=60, audio_path=audio_8s, n_frames=480, start_num=1)
        build_qa_sheet(FINAL_8S_DIR, qa_show_nums, qa_show_lbls, OUT_DIR / "Greenfield_8Segments_32Frames_QA_Sheet.png", cols=4, tile_w=480, tile_h=270)
        sf_nums = [40, 88, 148, 210, 265, 326, 385, 455]
        sf_lbls = [f"SEG {i+1}: f={n:03d}" for i, n in enumerate(sf_nums)]
        build_qa_sheet(FINAL_8S_DIR, sf_nums, sf_lbls, OUT_DIR / "Greenfield_LuBei_MotionDesign_60FPS_Styleframes.png", cols=4, tile_w=480, tile_h=270)
        print("Encoded Showreel:", show_mp4)


if __name__ == "__main__":
    main()
