# 16DOG-URDF-2 四腿向后屈 + 髋外扩通过 80 cm × 80 cm × 22 cm 限高框运控

本目录存放新版 `16DOG-URDF-2`（标准站姿零点 `0° / +40° / −62°`）以**四腿统一向后屈、髋关节外扩**方式穿过物理限高框架的 50 Hz 闭环运控脚本、场景模型与全物理验收资料。

> **尺寸与路径说明**：目录名沿用团队约定的“22mm”，实际物理限高框架按与机器人尺度匹配的参数建模：**长 `80 cm`（`x ∈ [1.00, 1.80] m`）× 内宽 `80 cm`（`y ∈ [-0.40, +0.40] m`）× 内高 `22 cm`（`z = 0.220 m`）**。网格文件直接复用仓库内 [站立行走转弯/老狗后曲0°／+40°／−62°/meshes/](../../../站立行走转弯/老狗后曲0°／+40°／−62°/meshes/)，无重复 STL；`controller_22cm.py` 通过 `MjSpec.from_string` 内存加载，完全兼容 Windows 中文路径。

![过框多视角](under_80x80x22_views.png)

## 快速使用（MuJoCo）

进入本目录后运行（需本机已有 MuJoCo / imageio / pillow 环境）：

```powershell
# 1) 静默校验场景与回放文件能否正常编译加载
python -B play_22cm.py --check

# 2) 回放已验收轨迹（含红色 22 cm 顶板 + 左右 80 cm 侧墙）
python -B play_22cm.py

# 3) 实时运行 50 Hz 闭环运控（--live）
python -B play_22cm.py --live

# 4) 重新跑全物理验收、生成 metrics.json 与渲染视频/截图
python -B run_pass_22cm.py
```

## 核心设计摘要

| 阶段 / 参数 | 配置 |
| --- | --- |
| 初始 / 恢复标准站姿 (`stand_40_62`) | 四腿统一 `0° / +40° / −62°`（`z0 = 0.396100 m`） |
| 过框低姿 (`LOW22_POSE_DEG`) | 前腿 `FR/FL: (∓33°, +72°, −141°)`，后腿 `RR/RL: (∓31°, +71°, −137°)`，**四腿全向后屈** |
| 轮腿滚转协调 | 下蹲 / 起身按 `d(dx)/dt` 协同驱动四轮，避免原地搓地 |
| 框内居中防碰墙 | `0.70 m/s` 巡航，叠加横向积分 + 航向纠偏 `yaw_des = clip(-1.2 * y - 0.3 * ∫y dt, ±0.35)` |
| 起立回正 | 起身叠加 `0.45 * sin(πs)` 前滚释放侧向摩擦 + 防饱和衰减（anti-windup）髋 PI 收回 `0°` |

## 实测验收指标（`passed: true`）

- **碰框 / 触地 / 自碰**：全流程 **0 次** 碰顶板/侧墙、**0 次** 非轮部件触地、**0 次** 非相邻自碰，6100 个 `2 ms` 子步实际关节越限 **`0.000000 rad`**。
- **三维净空**：框内最高点 **`20.46 cm`**（顶部净空 **`+1.54 cm`**）；最大侧向包络 **`|y| = 38.38 cm`**（单侧净空 **`+1.62 cm`**，整机最大外宽 `0.712 m`）；非轮最低离地 **`+0.41 cm`**。
- **通过与恢复**：完整穿出 `x = 1.80 m`（到达 `3.488 m`），起立后稳态高度 **`0.39304 m`**，最大腿角恢复误差 **`1.94°`**。

## 文件清单

- [controller_22cm.py](./controller_22cm.py)：50 Hz 闭环运控器 `Frame22cmController`、场景构建 `build_frame_scene_xml` 与中文路径兼容加载器 `load_frame_model`
- [run_pass_22cm.py](./run_pass_22cm.py)：6100 步全物理验收 + 录屏与截图生成入口
- [play_22cm.py](./play_22cm.py)：MuJoCo 交互查看 / 实时运行入口
- [scene_80x80x22.xml](./scene_80x80x22.xml)：含物理可碰撞 80×80×22 cm 限高框的 MJCF 场景
- [pass_80x80x22.mp4](./pass_80x80x22.mp4) · [pass_80x80x22_replay.npz](./pass_80x80x22_replay.npz) · [under_80x80x22_views.png](./under_80x80x22_views.png)：演示视频、轨迹回放与四视角截图
- [REPORT.md](./REPORT.md) · [metrics.json](./metrics.json) · [contract.json](./contract.json)：详细验收报告、实测指标与控制契约
