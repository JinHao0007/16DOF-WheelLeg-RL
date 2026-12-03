# 新模型内屈 45°／90° 初始站姿

给 URDF-DOG 的站立、行走和转弯训练使用。每回合从下表姿态开始，策略输出全零时，腿保持这组角度，轮速目标为零。

| 腿 | 髋 | 大腿 | 小腿 |
| --- | ---: | ---: | ---: |
| 右前 FR、左前 FL | 0° | +45° | −90° |
| 右后 RR、左后 RL | 0° | −45° | +90° |

- 平地机身根部初始高度为 **0.292228 m**，初始线速度、角速度和关节速度为零。
- 腿使用位置控制，仿真输出力矩限制为 **±60 N·m**。车轮使用速度控制，仿真输出力矩限制为 **±19 N·m**，轮速目标限制为 **±30 rad/s**。
- 动作共 **16 维**。先按 FR、FL、RR、RL 排列 12 路腿，每条腿依次为髋、大腿、小腿，再按相同腿序排列 4 路轮速。髋动作缩放为 0.125 rad，大腿和小腿为 0.25 rad，轮速为 5 rad/s。

## 在 MuJoCo 查看

在已有 MuJoCo 的 Python 环境中进入本目录运行。入口会从 `stand_45_90` 关键帧设置初始状态和执行器目标。

```powershell
python -B stand_model.py
```

`URDF-DOG_stand_45_90.xml` 是用于仿真的 MJCF，使用 `meshes_visual` 中的网格。`URDF-DOG_simplified.urdf` 供其他软件导入结构，使用同一套网格。通过 URDF 导入时，需要在训练环境中另外设置表里的站姿和机身高度。

## 在 mjlab 中接入训练

将本目录加入训练入口的 Python 导入路径。在新环境配置中使用下面的资产、动作和重置配置。场景需要一块由 mjlab 管理的平地。这里的重置配置用于精确验证站姿；后续若需要随机起步，可在同一参考姿态上加小扰动。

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

关节角度观测若采用相对角度，使用实际角度减去默认角度。环境中的腿关节动作已经按默认角度加偏置，训练入口可直接提交策略输出。这些文件用于搭建仿真初始状态，真机的编码器零点、方向和限流以各自的校准为准。
