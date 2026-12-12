# Greenfield v0.5.4 ×《Checklist (checklist2023.12.aep)》完整工程交接手册 (Master Handover Guide)

本交接包（`MC_Checklist_Project_Handover_Pack.zip`）为您整理了从前期逆向拆解、地图提取、16×16 像素贴图生成、Blender 3D 摄像机桥接到 60.00 FPS 动态图形合成的全部工程资产、源码与一键导入脚本，方便您在本地电脑（Mineways / Blender 3.4+ / After Effects 2023+）或 Google Colab 云端直接接手并自由扩充更大的 Greenfield 城市建筑区域。

## 1. 交接包目录结构与核心资产清单

- **`00_HANDOVER_README.md`**：本交接总手册。
- **`00_docs/`（全套工程设计与 12 轮质检修改记录）**：
  - `00_PROJECT_MASTER_PLAN.md`：项目总体架构与渲染路由方案。
  - `01_CAMERA_AND_EDITING_SPEC.md`：原片逐帧卡点、运镜速度曲线与分镜拆解表。
  - `02_SHADER_AND_SCENE_ROUTING.md`：PBR 材质、体积云天空与昼夜光照路由规范。
  - `03_COLAB_HANDOVER_SOP.md`：本地与 Google Colab 云端 GPU 协同标准作业程序。
  - `04_DESIGN_PROCESS_LOG.md`：动态设计过程档案（路北路陈《设计史》× `!!HanPresets` 融合规范）。
  - `05_QA_AND_REVISION_LOG.md`：第 1 轮至第 12 轮逐镜拆解质检与修改全记录。
  - `06_AEP_REVERSE_ENGINEERING_REPORT.md`：`checklist2023.12.aep` RIFX 二进制底层逆向报告。
  - `checklist2023.12报告.txt`：原 AE 工程导出报告（含 49 项特效与插件清单）。
- **`01_inputs/`（纹理、网格与原版 48kHz 音频资产）**：
  - `mc_pixel_textures/MAT_*.png`：9 张 16×16 原生像素级 Minecraft 方块贴图（错缝红砖、石砖、深板岩、石英肋板、内嵌青/暖黄亮灯房间与对角高光的玻璃幕墙、海晶灯、橡木板、树叶、水面）。
  - `saves_and_schems/Greenfield_Downtown_Textured.obj` & `.mtl`：已带 1:1 方块 UV 坐标的 Greenfield 市中心摩天大楼 3D 网格（`19.14 MB`）。
  - `saves_and_schems/Greenfield/level.dat` & `warps/*.yml`：Greenfield v0.5.4 地图元数据与全城 35 个地标传送点坐标（`downtown.yml`、`airport.yml`、`financial.yml` 等）。
  - `audio/checklist_original_48k.wav`（全曲 39.403s 48,000 Hz 16-bit 原声母带，位于音频扩充包）与 `checklist_authentic_8seg_8s.wav`（8 分镜高潮切片原声）。
- **`02_camera_and_rig/`（逆向解出的 3D 摄像机 JSON、AE JSX 一键重建脚本与 Blender/Python 全管线源码）**：
  - **`aep_extracted_5_cameras.json`（668 KB）**：从 `checklist2023.12.aep` 底层 `ldat` 二进制块 1:1 提取出的 **5 条 ReplayMod 3D 摄像机逐帧烘焙数据（共 2,982 帧 @ 60.00 FPS）**，包含每一帧的精确三维坐标 `pos [X, Y, Z]`、欧拉旋转角 `ori [Rx, Ry, Rz]` 与动态焦距 `zoom (px)`。
  - **`aep_extracted_3d_text_layers.json`（13 KB）**：从 `checklist2023.12.aep` 底层 `cdat` 二进制块提取出的 **全部 49 个 3D 歌词图层**，包含精确三维世界坐标 `pos`、小端双精度欧拉角 `ori`、旋转 `rot` 与缩放 `scale`。
  - **`rebuild_checklist_aep_in_ae.jsx`（After Effects 一键重建脚本）**：在 After Effects 中点击 `文件 -> 脚本 -> 运行脚本文件...` 选择此 `.jsx`，即可在 2 秒内自动创建 5 个 60.00 FPS 合成、写入全部 2,982 帧 ReplayMod 3D 摄像机关键帧，并在 3D 空间原位生成全部 49 个 3D 歌词图层！
  - **`build_uv_textured_greenfield.py`**：Minecraft `.mca` 区域文件解析与 16×16 UV 纹理贪婪网格（Greedy Mesh）导出器（支持一行参数扩充任意大小的建筑区域）。
  - **`blender_render_full_5cam_8segments.py`**：将 `aep_extracted_5_cameras.json` 的 5 条 AE 3D 摄像机矩阵通过 $\mathbf{R}_{\text{blender}}(f) = \mathbf{P}_{\text{swap}} \cdot \mathbf{R}_{\text{ae}}(f) \cdot \mathbf{F}_{\text{cam}}$ 1:1 注入 Blender 的自动化脚本。
  - **`compose_authentic_aep_60fps.py`**：60.00 FPS 6 层复合 3D 动态歌词投影与镜头内实时昼夜/晴空积云环境擦除（`ADBE Radial / Linear / Gradient Wipe`）合成引擎。
- **`03_blender_and_colab/Greenfield_Checklist_Colab_Pipeline.ipynb`**：Google Colab 云端 Blender 4.0 Cycles OptiX GPU 光追与 Workbench 双引擎一键渲染笔记本。

## 2. 如何一键扩充更大的 Greenfield 城市建筑区域？（解决“建筑区域太少”问题）

此前为了在沙盒 CPU 内实现 0.6 秒/帧的快速迭代，我们在 `build_uv_textured_greenfield.py` 中默认只导出了市中心 `8 × 8` 个区块（`CX_MIN=5, CX_MAX=12, CZ_MIN=0, CZ_MAX=7`，即 `128 × 128` 格摩天楼核心区）。当您在本地电脑或 Colab GPU 上接手后，有两种方式可以将城市建筑区域扩大 **16 倍至 64 倍**：

### 方式 A：直接修改 `build_uv_textured_greenfield.py` 的区块范围参数（纯 Python 零依赖）
打开 `02_camera_and_rig/build_uv_textured_greenfield.py` 第 159–161 行，将区块范围从 `8 × 8` 扩大为跨多个 `.mca` 文件的全城范围（工程目录与配套的 `.mca` 地图区块包已包含 `r.0.-1.mca`、`r.0.0.mca`、`r.-1.-1.mca`、`r.-1.0.mca`、`r.-2.-1.mca`、`r.-2.0.mca`、`r.0.-2.mca`、`r.-1.-2.mca` 共 8 大市中心核心区域文件）：
```python
# 原沙盒快速预览配置（8x8 区块 = 128x128 格）：
CX_MIN, CX_MAX = 5, 12
CZ_MIN, CZ_MAX = 0, 7
Y_MIN, Y_MAX = 63, 195

# 本地/Colab 大范围全城天际线配置（32x32 区块 = 512x512 格完整市中心建筑群）：
CX_MIN, CX_MAX = 0, 31
CZ_MIN, CZ_MAX = 0, 31
Y_MIN, Y_MAX = 60, 255
```
修改后运行 `python3 build_uv_textured_greenfield.py`，即可在 20 秒内生成包含完整天际线、跨海大桥、高架公路与摩天楼群的超大型 16×16 UV 纹理 `.obj` 城市模型。

### 方式 B：使用 Mineways / Blendcraft 直接加载原地图并套用我们解出的 5 条摄像机轨迹
1. 使用 **Mineways** 打开 `Greenfield v0.5.4` 存档，框选任意你想展示的超大建筑区（如 `Downtown` `X: -600..400, Z: -800..200`），选择 `Export for Rendering -> Wavefront OBJ`，勾选 `Export full-color textures (16x16)`。
2. 打开 **Blender**，导入导出的超大城市 `.obj`，直接运行交接包中的 `02_camera_and_rig/blender_render_full_5cam_8segments.py`（只需将第 11 行 `obj_path` 指向你新导出的 `.obj`），即可将《checklist2023.12.aep》原片的 5 条 ReplayMod 3D 摄像机轨迹 1:1 绑定到你的超大城市模型上！
3. 如果你习惯直接在 **After Effects** 中合成，只需将 Blender 渲染出的背景序列帧拖入 AE，然后运行交接包里的 **`02_camera_and_rig/rebuild_checklist_aep_in_ae.jsx`**，所有 5 条 3D 摄像机轨迹与 49 个 3D 歌词图层就会严丝合缝地自动对齐在你的 AE 时间轴上。
