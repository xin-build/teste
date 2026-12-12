import bpy
import math
import os
import time

bpy.ops.wm.read_factory_settings(use_empty=True)

obj_path = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/01_inputs/saves_and_schems/Greenfield_Downtown.obj"
blend_out = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/04_colab_optix_bundle/Greenfield_Checklist_OptiX_Scene.blend"
preview_dir = "/working_dir/c_e3f30c4b92ed7026/MC_Render_Project/03_local_vanilla_preview"
os.makedirs(preview_dir, exist_ok=True)

print("Importing Greenfield_Downtown.obj into Blender 3.4...")
bpy.ops.wm.obj_import(filepath=obj_path, forward_axis='Y', up_axis='Z')

mat_configs = {
    "MAT_SKYSCRAPER_WHITE": ((0.88, 0.90, 0.93, 1.0), 0.35, 0.0, 0.0),
    "MAT_DARK_ASPHALT_STEEL": ((0.14, 0.16, 0.19, 1.0), 0.55, 0.0, 0.0),
    "MAT_GLASS_FACADE": ((0.22, 0.48, 0.72, 1.0), 0.05, 0.85, 0.0),
    "MAT_EMISSIVE_LIGHT": ((1.00, 0.90, 0.60, 1.0), 0.20, 0.0, 18.0),
    "MAT_WARM_BRICK": ((0.64, 0.32, 0.24, 1.0), 0.70, 0.0, 0.0),
    "MAT_WOOD_TIMBER": ((0.52, 0.38, 0.22, 1.0), 0.65, 0.0, 0.0),
    "MAT_FOLIAGE": ((0.20, 0.50, 0.20, 1.0), 0.80, 0.0, 0.0),
    "MAT_WATER": ((0.10, 0.34, 0.64, 1.0), 0.02, 0.90, 0.0),
    "MAT_STONE_NEUTRAL": ((0.50, 0.52, 0.55, 1.0), 0.75, 0.0, 0.0),
}

for mat in bpy.data.materials:
    for key, (rgba, rough, trans, emit) in mat_configs.items():
        if key in mat.name:
            mat.diffuse_color = rgba
            mat.use_nodes = True
            nodes = mat.node_tree.nodes
            bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf:
                bsdf.inputs["Base Color"].default_value = rgba
                bsdf.inputs["Roughness"].default_value = rough
                if "Transmission" in bsdf.inputs:
                    bsdf.inputs["Transmission"].default_value = trans
                if emit > 0 and "Emission" in bsdf.inputs:
                    bsdf.inputs["Emission"].default_value = rgba
                    if "Emission Strength" in bsdf.inputs:
                        bsdf.inputs["Emission Strength"].default_value = emit

def add_3d_lyric(text_str, name, loc, rot_deg, size, extrude, color_rgba):
    bpy.ops.object.text_add(location=loc)
    txt_obj = bpy.context.active_object
    txt_obj.name = name
    txt_obj.data.body = text_str
    txt_obj.data.align_x = 'CENTER'
    txt_obj.data.align_y = 'CENTER'
    txt_obj.data.size = size
    txt_obj.data.extrude = extrude
    txt_obj.data.bevel_depth = 0.08
    txt_obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    mat = bpy.data.materials.new(name=f"MAT_{name}")
    mat.diffuse_color = color_rgba
    mat.use_nodes = True
    bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color_rgba
        if "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = color_rgba
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = 25.0
    txt_obj.data.materials.append(mat)
    return txt_obj

# Place 3D Extruded Lyrics inside the Greenfield Downtown skyscraper avenue
add_3d_lyric("1 2 3", "Lyric_123", (0.0, -18.0, 52.0), (90, 0, 0), 11.0, 1.2, (0.30, 0.88, 1.0, 1.0))
add_3d_lyric("CHECKLIST", "Lyric_CHECKLIST", (0.0, -20.0, 41.0), (82, 0, 0), 6.5, 0.8, (0.92, 0.42, 1.0, 1.0))
add_3d_lyric("DON'T NEED NO", "Lyric_DONT_NEED", (-14.0, 10.0, 48.0), (90, 0, -90), 5.5, 0.7, (0.35, 0.92, 1.0, 1.0))
add_3d_lyric("SPECIAL OCCASION", "Lyric_SPECIAL", (12.0, 22.0, 56.0), (90, -90, 0), 5.0, 0.7, (1.0, 0.65, 0.25, 1.0))

world = bpy.data.worlds.new("Greenfield_World")
bpy.context.scene.world = world
world.color = (0.10, 0.15, 0.24)
world.use_nodes = True
wnodes = world.node_tree.nodes
wlinks = world.node_tree.links
bg = next((n for n in wnodes if n.type == 'BACKGROUND'), None)
sky = wnodes.new(type='ShaderNodeTexSky')
sky.sky_type = 'NISHITA'
sky.sun_elevation = math.radians(14.0)
sky.sun_rotation = math.radians(38.0)
sky.air_density = 1.5
sky.dust_density = 2.5
if bg:
    wlinks.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.2

bpy.ops.object.light_add(type='SUN', location=(40.0, -60.0, 120.0))
sun = bpy.context.active_object
sun.data.energy = 4.5
sun.rotation_euler = (math.radians(52), math.radians(15), math.radians(28))

scene = bpy.context.scene
scene.render.fps = 60
scene.frame_start = 1
scene.frame_end = 210
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100

bpy.ops.object.camera_add(location=(0.0, -58.0, 44.0))
cam = bpy.context.active_object
cam.name = "Checklist_60FPS_Cam"
cam.data.lens = 24.0
cam.data.clip_end = 1000.0
scene.camera = cam

keyframes = [
    (1,    0.0, -68.0, 38.0,  96.0,   0.0,   0.0),
    (25,   0.0, -52.0, 43.0,  94.0,  -6.0,   0.0),
    (55,  -2.0, -49.0, 44.0,  93.0,  -4.0,  -2.0),
    (71,   2.0, -38.0, 46.5,  91.0,   8.0,   3.0),
    (98,  -1.5, -31.0, 48.0,  89.0, -12.0,  -2.0),
    (128,  0.0, -25.0, 49.5,  88.0,   4.0,   0.0),
    (160,  5.0, -10.0, 58.0,  75.0,  45.0,  25.0),
    (210, -4.0,  12.0, 52.0,  86.0,  90.0,  88.0),
]

for f_no, lx, ly, lz, rx, ry, rz in keyframes:
    cam.location = (lx, ly, lz)
    cam.rotation_euler = (math.radians(rx), math.radians(ry), math.radians(rz))
    cam.keyframe_insert(data_path="location", frame=f_no)
    cam.keyframe_insert(data_path="rotation_euler", frame=f_no)

if cam.animation_data and cam.animation_data.action:
    for fcurve in cam.animation_data.action.fcurves:
        for kp in fcurve.keyframe_points:
            kp.interpolation = 'BEZIER'
            kp.handle_left_type = 'AUTO_CLAMPED'
            kp.handle_right_type = 'AUTO_CLAMPED'

scene.render.engine = 'BLENDER_WORKBENCH'
scene.display.shading.light = 'STUDIO'
scene.display.shading.color_type = 'MATERIAL'
scene.display.shading.show_shadows = True
scene.display.shading.show_cavity = True
scene.display.shading.cavity_type = 'BOTH'
scene.display.shading.cavity_ridge_factor = 0.7
scene.display.shading.cavity_valley_factor = 0.7

bpy.ops.wm.save_as_mainfile(filepath=blend_out)
print(f"Saved Colab-ready Blender project: {blend_out}")

t0 = time.time()
for test_f in [25, 128, 210]:
    scene.frame_set(test_f)
    out_png = os.path.join(preview_dir, f"greenfield_shot_f{test_f:04d}.png")
    scene.render.filepath = out_png
    bpy.ops.render.render(write_still=True)
    print(f"Rendered frame {test_f} -> {out_png}")
t1 = time.time()
print(f"3 frames rendered in {t1 - t0:.2f}s ({(t1 - t0)/3:.2f}s per frame)")
