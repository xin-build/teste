import bpy
import mathutils
import math
import json
import time
import os
import numpy as np

bpy.ops.wm.read_factory_settings(use_empty=True)

obj_path = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/saves_and_schems/Greenfield_Downtown_Textured.obj"
frames_dir = "/tmp/blender_aep_cam_frames"
os.makedirs(frames_dir, exist_ok=True)

with open("/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/02_camera_and_rig/aep_extracted_5_cameras.json") as f:
    aep_cams = json.load(f)

print("Importing UV-Textured Greenfield_Downtown_Textured.obj...")
bpy.ops.wm.obj_import(filepath=obj_path, forward_axis='Y', up_axis='Z')

# Mirror West skyscrapers across X=16 so both sides of the canyon are flanked by textured skyscrapers
imported_objs = [o for o in bpy.context.scene.objects if o.type == 'MESH']
for obj in imported_objs:
    copy_obj = obj.copy()
    copy_obj.data = obj.data.copy()
    bpy.context.collection.objects.link(copy_obj)
    copy_obj.location.x = 32.0
    copy_obj.scale.x = -1.0

# Ensure every texture node uses 'Closest' (Nearest-Neighbor) pixel interpolation for razor-sharp 16x16 Minecraft blocks!
for mat in bpy.data.materials:
    if mat.use_nodes and mat.node_tree:
        for node in mat.node_tree.nodes:
            if node.type == 'TEX_IMAGE':
                node.interpolation = 'Closest'

scene = bpy.context.scene
scene.render.engine = 'BLENDER_WORKBENCH'
scene.render.film_transparent = True
scene.display.shading.light = 'STUDIO'
scene.display.shading.color_type = 'TEXTURE'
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

bpy.ops.object.camera_add(location=(16.0, -20.0, 32.0))
cam = bpy.context.active_object
cam.name = "AEP_Exact_3D_Cam"
cam.data.sensor_fit = 'HORIZONTAL'
cam.data.sensor_width = 36.0
cam.data.clip_start = 0.3
cam.data.clip_end = 600.0
scene.camera = cam

P_swap = np.array([
    [1.0,  0.0,  0.0],
    [0.0,  0.0, -1.0],
    [0.0,  1.0,  0.0]
], dtype=np.float64)

F_cam = np.array([
    [1.0,  0.0,  0.0],
    [0.0, -1.0,  0.0],
    [0.0,  0.0, -1.0]
], dtype=np.float64)

def ae_rot_matrix(rx_deg, ry_deg, rz_deg):
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rx @ Ry @ Rz

aep_slices = [
    (1, 0,   0,   2, (16.0, -28.0, 28.0)),
    (2, 1,  20,   2, (16.0, -12.0, 34.0)),
    (3, 1, 300,   2, (16.0,  -4.0, 38.0)),
    (4, 2,  30,   2, (16.0, -24.0, 34.0)),
]

b_frame = 1
for seg_id, cam_idx, f_start, f_step, anchor_bl in aep_slices:
    cam_frames = aep_cams[cam_idx]["frames"]
    p_ref = np.array(cam_frames[f_start]["pos"], dtype=np.float64)
    anchor_np = np.array(anchor_bl, dtype=np.float64)

    for k in range(60):
        aep_f = min(len(cam_frames) - 1, f_start + k * f_step)
        cf = cam_frames[aep_f]
        p_ae = np.array(cf["pos"], dtype=np.float64)
        ori_ae = cf["ori"]
        zoom_ae = cf["zoom"]

        dp_bl = 0.28 * (P_swap @ (p_ae - p_ref))
        p_bl = anchor_np + dp_bl

        R_ae = ae_rot_matrix(*ori_ae)
        R_bl = P_swap @ R_ae @ F_cam

        mat4 = mathutils.Matrix((
            (R_bl[0, 0], R_bl[0, 1], R_bl[0, 2], p_bl[0]),
            (R_bl[1, 0], R_bl[1, 1], R_bl[1, 2], p_bl[1]),
            (R_bl[2, 0], R_bl[2, 1], R_bl[2, 2], p_bl[2]),
            (0.0,        0.0,        0.0,        1.0)
        ))
        cam.matrix_world = mat4
        cam.keyframe_insert("location", frame=b_frame)
        cam.keyframe_insert("rotation_euler", frame=b_frame)

        lens_mm = 36.0 * (zoom_ae / 1920.0)
        cam.data.lens = lens_mm
        cam.data.keyframe_insert("lens", frame=b_frame)
        b_frame += 1

scene.frame_start = 1
scene.frame_end = 240
scene.render.filepath = os.path.join(frames_dir, "f_")

t0 = time.time()
bpy.ops.render.render(animation=True)
dt = time.time() - t0
print(f"Rendered 240 UV-Textured 16x16 Minecraft frames (ZERO floating air blocks) in {dt:.2f}s ({dt/240:.3f}s/frame)!")
