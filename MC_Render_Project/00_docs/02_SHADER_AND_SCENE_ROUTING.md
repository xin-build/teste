# 02 程序化光追材质与分场景最优路由规范

## 1. Blender Cycles 程序化材质节点配置标准
无需外部 `.zip` 游戏光影包，由 `02_camera_and_rig/setup_mc_pbr_materials.py` 自动对导入的 Minecraft `.obj` 模型执行以下材质升级：
1. **像素锐化过滤（Closest Interpolation）**：将所有方块漫反射贴图的纹理插值由 `Linear` 改为 `Closest`，杜绝像素贴图模糊。
2. **黑体辐射发光材质（Auto-Emissive）**：自动匹配名称包含 `lantern`, `torch`, `glowstone`, `sea_lantern`, `lava`, `redstone_lamp`, `shroomlight`, `campfire` 的材质，挂载 `Emission` 节点（强度 8.0 - 25.0）。
3. **水体与冰面透射着色器**：匹配 `water`, `ice`, `glass`，配置 `Transmission = 1.0`, `Roughness = 0.03`, `IOR = 1.333`，并叠加双层 `Noise Texture -> Bump` 模拟水面微澜。
4. **Nishita 物理天空与丁达尔体积雾**：世界环境挂载 `Sky Texture (Nishita)`，并在整个场景包围盒建立 `Principled Volume (Density = 0.003, Anisotropy = 0.6)`，产生真实的丁达尔光束。

## 2. 分场景最优渲染路由判定表

| 场景类别 | 输入资产格式 | 本地预览方式 | 云端/主渲染引擎 | 优势说明 |
| :--- | :--- | :--- | :--- | :--- |
| **建筑/地形/展示** | 世界存档 / `.schem` / `.litematic` | Blender Workbench 原版贴图直出 | Colab Blender Cycles OptiX | 真实光线追踪、体积云雾、无帧率卡顿 |
| **生存基地演进** | 多阶段存档快照 | 本地多轨同机位对齐预览 | Colab 分阶段渲染 + 遮罩生长动画 | 展现基地从零到一的光影延时对比 |
| **PvP 特写/慢动作** | Flashback 轨迹数据 + 地图区块 | 本地骨骼动画线框/贴图预览 | Colab Blender 角色 Rig + 刀光合成 | 支持电影级浅景深、360° 子弹时间环绕 |
| **PvP 原生操作混剪** | Flashback 原生录屏 + 地图空镜 | 本地 FFmpeg 粗剪对轨 | 原生实机片段 + Colab 光追空镜混剪 | 兼顾原生第一视角打击感与光追大片质感 |
