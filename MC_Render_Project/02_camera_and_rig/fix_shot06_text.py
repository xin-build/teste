import bpy
import math
import os
import shutil

blend_path = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/04_colab_optix_bundle/Greenfield_Checklist_OptiX_Scene.blend"
preview_dir = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/03_local_vanilla_preview"
output_dir = "/working_dir/c_e3f30c4b92ed7026/artifacts/file_generation/ttl=63d/output"

bpy.ops.wm.open_mainfile(filepath=blend_path)
scene = bpy.context.scene

# Flip Lyric_SPECIAL so that when camera rolls +90 degrees, it reads left-to-right upright!
obj_spec = bpy.data.objects.get("Lyric_SPECIAL")
if obj_spec:
    obj_spec.rotation_euler = (math.radians(90), math.radians(90), 0)
    obj_spec.location = (17.5, 44.0, 41.0)
    obj_spec.data.size = 3.6

# Also hide Lyric_123 at frame 145 so its corner isn't visible at frame 210
obj_123 = bpy.data.objects.get("Lyric_123")
if obj_123:
    obj_123.hide_render = False
    obj_123.keyframe_insert(data_path="hide_render", frame=1)
    obj_123.hide_render = True
    obj_123.keyframe_insert(data_path="hide_render", frame=140)

bpy.ops.wm.save_as_mainfile(filepath=blend_path)

scene.frame_set(210)
p_path = os.path.join(preview_dir, "greenfield_shot_f0210.png")
scene.render.filepath = p_path
bpy.ops.render.render(write_still=True)
shutil.copy2(p_path, os.path.join(output_dir, "Greenfield_Shot06_DutchRoll_Preview.png"))
