import json
import math
from pathlib import Path

import cv2
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_W, DEFAULT_H = 1280, 720


def ae_rot_matrix(rx_deg, ry_deg, rz_deg):
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rx @ Ry @ Rz


def load_aep_data(rig_dir=None):
    base = Path(rig_dir) if rig_dir else SCRIPT_DIR
    with open(base / "aep_extracted_5_cameras.json", "r", encoding="utf-8") as f:
        cams = json.load(f)
    with open(base / "aep_extracted_3d_text_layers.json", "r", encoding="utf-8") as f:
        text_layers = json.load(f)
    return cams, text_layers


def project_ae_3d_layer(
    canvas_f,
    panel_img,
    layer_dict,
    cam_frame_dict,
    scale_mult=0.65,
    dark_backing=0.60,
    width=DEFAULT_W,
    height=DEFAULT_H,
):
    c_pos = np.array(cam_frame_dict["pos"], dtype=np.float64)
    c_ori = cam_frame_dict["ori"]
    zoom = cam_frame_dict["zoom"] * (width / 1920.0)
    R_cam = ae_rot_matrix(*c_ori)

    l_pos = np.array(layer_dict["pos"], dtype=np.float64)
    l_ori = layer_dict["ori"]
    l_rot = layer_dict.get("rot", [0.0, 0.0, 0.0])
    l_sc = layer_dict.get("scale", [0.025, 0.025])
    R_lay = ae_rot_matrix(*l_ori) @ ae_rot_matrix(*l_rot)

    lh, lw = panel_img.shape[:2]
    sc_x = abs(l_sc[0]) if abs(l_sc[0]) > 1e-4 else 0.025
    sc_y = abs(l_sc[1]) if len(l_sc) > 1 and abs(l_sc[1]) > 1e-4 else sc_x
    hw = (lw * sc_x * 0.45) * scale_mult
    hh = (lh * sc_y * 0.45) * scale_mult

    sign_x = -1.0 if l_sc[0] < 0 else 1.0
    sign_y = -1.0 if (len(l_sc) > 1 and l_sc[1] < 0) else 1.0
    r_vec = R_lay[:, 0] * sign_x
    d_vec = R_lay[:, 1] * sign_y

    corners_3d = np.array([
        l_pos - r_vec * hw - d_vec * hh,
        l_pos + r_vec * hw - d_vec * hh,
        l_pos + r_vec * hw + d_vec * hh,
        l_pos - r_vec * hw + d_vec * hh,
    ], dtype=np.float64)

    rel = (corners_3d - c_pos[None, :]) @ R_cam
    z_c = rel[:, 2]
    if np.any(z_c <= 0.4) or np.mean(z_c) > 65.0:
        return canvas_f

    u = (width * 0.5) + (rel[:, 0] / z_c) * zoom
    v = (height * 0.5) + (rel[:, 1] / z_c) * zoom

    src_pts = np.float32([[0, 0], [lw, 0], [lw, lh], [0, lh]])
    dst_pts = np.float32([[u[0], v[0]], [u[1], v[1]], [u[2], v[2]], [u[3], v[3]]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)

    dist_atten = float(np.clip(1.35 - np.mean(z_c) / 45.0, 0.0, 1.0))
    if dist_atten <= 0.05:
        return canvas_f

    if dark_backing > 0.0:
        bp = np.zeros((lh, lw), dtype=np.float32)
        bp[64:-64, 64:-64] = dark_backing * dist_atten
        wb = cv2.warpPerspective(bp, M, (width, height), flags=cv2.INTER_LINEAR)
        canvas_f = canvas_f * (1.0 - wb[..., None])

    warped = cv2.warpPerspective(panel_img, M, (width, height), flags=cv2.INTER_LINEAR)
    return np.clip(canvas_f + warped * dist_atten, 0.0, 1.0)
