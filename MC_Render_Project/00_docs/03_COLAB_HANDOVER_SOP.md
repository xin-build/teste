# 03 本地 ↔ Google Colab 交接与回传质检手册 (SOP)

## 1. 从本地移交至 Google Colab 的文件清单
当本地原版运镜预览（位于 `03_local_vanilla_preview/`）确认通过后，从 `04_colab_optix_bundle/` 获取以下两个文件上传至你的 Google Drive `MC_Colab_Render/` 目录：
1. `scene_optix_ready.blend`（已打包所有方块贴图、相机贝塞尔轨道与程序化光追材质）
2. `MC_Blender_OptiX_Colab_Render.ipynb`（一键渲染笔记本）

## 2. Google Colab 运行步骤
1. 在 Google Drive 中双击打开 `MC_Blender_OptiX_Colab_Render.ipynb`。
2. 顶部菜单选择 **代码执行程序 (Runtime) -> 更改运行时类型 (Change runtime type)**，确认硬件加速器为 **T4 GPU**。
3. 点击 **全部运行 (Run all)**。脚本会自动挂载云盘、安装 Blender CLI、调用 NVIDIA OptiX 光追渲染，并将序列帧实时保存回云盘（支持断点续渲）。

## 3. 渲染完成后回传给本地环境的质检与剪辑交接清单
Colab 运行结束后，会生成 `colab_rendered_frames.zip` 及 `colab_raw_preview.mp4`。请将其回传至当前对话，我将执行以下后期步骤：
- **画质与帧完整性校验**：检查序列帧是否有缺失帧、OptiX 降噪伪影或曝光溢出。
- **原版 vs 光追同帧对齐**：将 `03_local_vanilla_preview/` 与 `05_colab_returns/` 逐帧对齐，制作丝滑分屏/擦除对比转场。
- **音乐卡点与曲线变速**：按照 `01_CAMERA_AND_EDITING_SPEC.md` 的节拍表进行 Speed Ramp 变速、动态模糊合成与音效混流，在 `06_post_production/` 输出最终成片。
