"""
Blender 自动化程序化 PBR 光追材质与贝塞尔运镜轨道生成脚本
可在本地生成原版预览，并打包供 Google Colab OptiX GPU 渲染
"""
import bpy
import math

def configure_mc_pixel_textures_and_emissives():
    """将所有 Minecraft 贴图设为像素级锐利插值，并自动赋予发光方块黑体辐射"""
    emissive_keywords = [
        "torch", "lantern", "glowstone", "lava", "fire",
        "shroomlight", "redstone_lamp", "amethyst", "beacon", "portal"
    ]
    water_keywords = ["water", "ice"]

    for mat in bpy.data.materials:
        if not mat.use_nodes or not mat.node_tree:
            continue
        nodes = mat.node_tree.nodes
        bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)

        for node in nodes:
            if node.type == 'TEX_IMAGE' and node.image:
                node.interpolation = 'Closest'

        mat_name_lower = mat.name.lower()
        if bsdf:
            if any(k in mat_name_lower for k in emissive_keywords):
                if "Emission Strength" in bsdf.inputs:
                    bsdf.inputs["Emission Strength"].default_value = 12.0
            elif any(k in mat_name_lower for k in water_keywords):
                bsdf.inputs["Roughness"].default_value = 0.03
                if "Transmission Weight" in bsdf.inputs:
                    bsdf.inputs["Transmission Weight"].default_value = 0.92
                elif "Transmission" in bsdf.inputs:
                    bsdf.inputs["Transmission"].default_value = 0.92

def create_orbit_camera_rig(center=(0.0, 0.0, 15.0), radius=35.0, height_start=12.0, height_end=28.0, frames=150):
    """创建阻尼追踪目标中心点的平滑螺旋环绕相机轨道"""
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = frames

    bpy.ops.object.empty_add(type='PLAIN_AXES', location=center)
    target_empty = bpy.context.active_object
    target_empty.name = "MC_Camera_Target"

    bpy.ops.object.camera_add(location=(center[0] + radius, center[1], center[2] + height_start))
    cam = bpy.context.active_object
    cam.name = "MC_Cinematic_Cam"
    cam.data.lens = 28.0
    bpy.context.scene.camera = cam

    constraint = cam.constraints.new(type='DAMPED_TRACK')
    constraint.target = target_empty
    constraint.track_axis = 'TRACK_NEGATIVE_Z'

    for f in range(1, frames + 1):
        t = (f - 1) / max(1, (frames - 1))
        angle = t * math.pi * 1.25  # 225度平滑环绕
        x = center[0] + radius * math.cos(angle)
        y = center[1] + radius * math.sin(angle)
        z = center[2] + height_start + (height_end - height_start) * (t ** 1.3)
        cam.location = (x, y, z)
        cam.keyframe_insert(data_path="location", frame=f)

if __name__ == "__main__":
    configure_mc_pixel_textures_and_emissives()
    create_orbit_camera_rig()
