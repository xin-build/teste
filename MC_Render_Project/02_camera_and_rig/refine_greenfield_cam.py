import bpy
import math
import os
import shutil

blend_path = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/04_colab_optix_bundle/Greenfield_Checklist_OptiX_Scene.blend"
preview_dir = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/03_local_vanilla_preview"
output_dir = "/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/output"

bpy.ops.wm.open_mainfile(filepath=blend_path)
scene = bpy.context.scene

# Center over Greenfield Highway (X = +16.0) and stagger Y along the avenue so lyrics never overlap each other
lyric_transforms = {
    "Lyric_123":       ((16.0, -14.0, 35.0), (90, 0, 0), 6.5),
    "Lyric_CHECKLIST": ((16.0, -18.0, 26.5), (85, 0, 0), 4.5),
    "Lyric_DONT_NEED": ((10.0,  22.0, 37.0), (90, 0, 0), 4.0),
    "Lyric_SPECIAL":   ((21.0,  42.0, 41.0), (90, -90, 0), 4.2),
}

# Toggle visibility keyframes so back lyrics only appear after frame 135 (just like AE layer in/out points!)
for name, (loc, rot_deg, sz) in lyric_transforms.items():
    obj = bpy.data.objects.get(name)
    if obj:
        obj.location = loc
        obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        obj.data.size = sz
        if name in {"Lyric_DONT_NEED", "Lyric_SPECIAL"}:
            obj.hide_render = True
            obj.keyframe_insert(data_path="hide_render", frame=1)
            obj.hide_render = False
            obj.keyframe_insert(data_path="hide_render", frame=135)
        else:
            obj.hide_render = False
            obj.keyframe_insert(data_path="hide_render", frame=1)
            obj.hide_render = True
            obj.keyframe_insert(data_path="hide_render", frame=145)

cam = bpy.data.objects.get("Checklist_60FPS_Cam")
if cam and cam.animation_data:
    cam.animation_data_clear()

keyframes = [
    (1,   16.0, -56.0, 26.0,  94.0,   0.0,   0.0),
    (25,  16.0, -44.0, 29.5,  92.0,  -4.0,   0.0),
    (55,  15.5, -40.0, 30.5,  91.0,  -2.0,  -1.0),
    (71,  16.5, -34.0, 31.5,  90.0,   5.0,   1.5),
    (98,  15.5, -30.0, 32.0,  89.5,  -6.0,  -1.0),
    (128, 16.0, -27.5, 32.5,  89.0,   2.0,   0.0),
    (160, 14.0,   2.0, 37.5,  88.0,  35.0,   4.0),
    (210, 17.5,  18.0, 41.0,  89.0,  90.0,  -4.0),
]

for f_no, lx, ly, lz, rx, ry, rz in keyframes:
    cam.location = (lx, ly, lz)
    cam.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
    cam.keyframe_insert(data_path="location", frame=f_no)
    cam.keyframe_insert(data_path="rotation_euler", frame=f_no)

bpy.ops.wm.save_as_mainfile(filepath=blend_path)

for test_f, out_name in [
    (25, "Greenfield_Shot01_Vanilla_Preview.png"),
    (210, "Greenfield_Shot06_DutchRoll_Preview.png"),
]:
    scene.frame_set(test_f)
    p_path = os.path.join(preview_dir, f"greenfield_shot_f{test_f:04d}.png")
    scene.render.filepath = p_path
    bpy.ops.render.render(write_still=True)
    shutil.copy2(p_path, os.path.join(output_dir, out_name))
