# 16DOG-URDF-2 四腿向后屈 0° / +40° / −62° 标准站立模型

新版机械结构（大腿 `0.20 m`、小腿 `0.25 m`、轮半径 `0.08394 m`、整机 `24.50 kg`）的标准站立零点。四条腿统一**向后屈**，供团队在 MuJoCo 与 mjlab 中做站立、平地行走/转向以及 30 cm 高墙翻越训练使用。

![站姿多视角](stand_views.png)

## 站姿零点（Keyframe `stand_40_62`）

| 腿 | 髋 (`hip`) | 大腿 (`thigh`) | 小腿 (`calf`) | 轮 (`wheel`) |
| --- | ---: | ---: | ---: | ---: |
| 右前 `FR`、左前 `FL`、右后 `RR`、左后 `RL` | `0°` (`0.0 rad`) | `+40°` (`+0.698132 rad`) | `−62°` (`−1.082104 rad`) | `0 rad/s` |

- **初始基座高度 `z0`**：**`0.396100 m`**（四轮碰撞网格最低点精确对齐地面 `z = 0`）；4 s 稳态机腹离地 **`0.393186 m`**（相对 30 cm 高墙净空 `+9.32 cm`）。
- **静力学特性**：质心相对轴距中点偏心仅 `-0.03 cm`，前后轮荷分配 **`49.9% / 50.1%`**，4 s 静站稳态 Pitch `-0.032°`，全程峰值腿力矩仅 `5.66 N·m`。
- **关键次序提醒**：模型内置 `qpos` 关节顺序为 **`FR → FL → RL → RR`**（`RL` 在 `RR` 之前），而执行器与策略动作顺序为 **`FR → FL → RR → RL`**（先 12 路腿位置、再 4 路轮速度）。请务必按关节名映射，不要硬编码下标。
- **执行器配置**：髋/大腿 `Kp = 80`，小腿 `Kp = 150`，腿 `Kd = 3.5`，力矩限幅 `±60 N·m`；车轮速度控制 `Kv = 1.0`，速度目标 `±30 rad/s`，力矩限幅 `±19 N·m`。髋动作缩放 `0.125 rad`，大腿和小腿 `0.25 rad`，轮速 `5.0 rad/s`。

## 在 MuJoCo 中查看

在已有 MuJoCo 的 Python 环境中进入本目录运行（`stand_model.py` 会通过内存虚拟文件系统加载 `meshes/`，兼容中文路径）：

```powershell
python -B stand_model.py --check
python -B stand_model.py
```

- [16DOG-URDF-2_stand_40_62.xml](./16DOG-URDF-2_stand_40_62.xml)：可直接用于仿真的自包含 MJCF（含 `base_collision` 及各连杆碰撞/视觉分离、`contact/exclude` 与 `stand_40_62` keyframe）。
- [urdf/16DOG-URDF-2.urdf](./urdf/16DOG-URDF-2.urdf) 与 [urdf/16DOG-URDF-2.mujoco.urdf](./urdf/16DOG-URDF-2.mujoco.urdf)：配套 URDF 源文件。
- 详细参数对比与 4 s 仿真验证见 [REPORT.md](./REPORT.md)、[contract.json](./contract.json) 与 [state.json](./state.json)。

## 在 mjlab 中接入训练

将本目录加入训练入口的 `sys.path`，即可沿用与此前一致的接口加载机器人资产、动作与物理配置：

```python
from mjlab.envs import mdp
from mjlab.managers import EventTermCfg
from mjlab.terrains import TerrainEntityCfg
from robot_cfg import make_action_cfg, make_physics_cfg, make_robot_cfg

cfg.scene.entities["robot"] = make_robot_cfg()
cfg.scene.terrain = TerrainEntityCfg(terrain_type="plane")
cfg.sim.mujoco = make_physics_cfg()
cfg.decimation = 10  # 2 ms 物理步长，50 Hz 控制
cfg.actions = make_action_cfg()
cfg.events = {"reset_scene": EventTermCfg(func=mdp.reset_scene_to_default, mode="reset")}
```
