# 共用策略接口：U-346-v1 / A-16-v1

GitHub独立发布包的便携安装、中文路径CUDA处理和启动命令以[包内README](../README.md)为准。
下文F盘路径与原项目命令记录本次实现环境；历史日志已归档到本包`results/`。

本模块为“最终一个策略完成八项障碍”提供输入、输出和物理模型的公共基础。它不是已经训练好的八项策略。
本轮实现接口和可运行示例，没有开展八项联合训练、迁移旧模型或上传GitHub。

## 运行与复核

在 `F:\RC2027\16DOF-WheelLeg-RL` 运行：

```powershell
# 平地、高墙、低杠：维度、采样、物理、射线几何及checkpoint回环
.\run_unified.ps1 --steps 100 --checkpoint-check
# 训练模式接口检查，开启噪声及0～2步延迟；不会训练网络
.\run_unified.ps1 --training --task flat --num-envs 4 --steps 100 --output logs/unified/training_mode.json
# 256环境短测，不承诺2048环境的容量
.\run_unified.ps1 --task flat --num-envs 256 --steps 100 --output logs/unified/performance_256.json
# 原生MuJoCo接口展示；零动作维持参考姿态，不是越墙策略
.\run_unified.ps1 --viewer --task wall --steps 0
# 独立回归检查
.\run_project_python.ps1 -B tests/test_unified_contract.py
```

默认报告位于 `logs/unified/validation.json`。检查生成的 `validation_random_network.pt` 是随机网络的保存/加载样品，**不是训练成果，不应用于实机或评价运动能力**。
所有输出、临时文件和CUDA缓存留在本项目F盘。验证脚本不调用PPO学习循环。

## 队友如何接入

```python
from wheelleg_unified import apply_unified_actions, apply_unified_obs
from wheelleg_unified.checkpoints import UnifiedRunner
from wheelleg_unified.observations import validate_observation_contract
from mjlab.tasks.registry import register_mjlab_task

# cfg 是专项的环境配置。training 必须明确设置，两个入口都会重复应用而不叠加配置。
cfg.unified_training = True
apply_unified_actions(cfg)  # 应用共享MXZ装配、零点、增益、力矩、16维动作
apply_unified_obs(cfg)      # 应用346/349维观测和感知/接触传感器
# 注册时通过 runner_cls 显式绑定；只改 agent.class_name 不会选择mjlab的Runner。
register_mjlab_task(task_id, cfg, play_cfg, agent_cfg, runner_cls=UnifiedRunner)

# 创建环境/reset后检查。agent_cfg.clip_actions 必须为None，不能另加±1限制。
validate_observation_contract(env)
```

注册示例时使用 `import wheelleg_unified.tasks`。它显式注册：

- `Robot-16DOF-Unified-Flat-v1`
- `Robot-16DOF-Unified-Wall-v1`
- `Robot-16DOF-Unified-Lowbar-v1`

示例任务的奖励沿用MXZ基础运动配置，仅用于接口验证，**不是已经设计完成的墙/低杠训练任务**。
正式专项只能修改地形、奖励、终止、指令范围和课程，不能自行重排观测或改变动作缩放、锁轮。
新统一任务不能调用旧 `robot.config.task_16dof.apply_training_zero`，该函数会替换成不同的30/20/5物理模型；
`apply_unified_actions` 内部调用统一命名空间的 `apply_training_zero`，读取同一份45°/90°零点JSON且保持MXZ装配。
公共模块不依赖 `robot` 这个容易与各队友冲突的包名。

## 固定观测语义

机器可读清单位于 `docs/contracts/U-346-v1.json`；调用 `get_obs_spec()` 得到相同内容及SHA256。

| 名称 | actor切片 | 处理 |
| --- | --- | --- |
| base_ang_vel | `[0:3]` | 机身坐标角速度，rad/s ×0.25 |
| projected_gravity | `[3:6]` | 机身坐标单位重力，水平时[0,0,-1] |
| command | `[6:9]` | vx、vy、wz，m/s、m/s、rad/s |
| joint_pos | `[9:21]` | 按模型原始角减软件参考角，rad |
| joint_vel | `[21:33]` | 腿角速度，rad/s ×0.05 |
| wheel_vel | `[33:37]` | 轮角速度，rad/s ×0.05 |
| actions | `[37:53]` | 上一控制步提交的16维策略动作，滤波和限幅之前；reset为0 |
| height_scan | `[53:326]` | 273维高度图 |
| wheel_contact | `[326:330]` | 作用在轮子上的向上合力>10N时为1 |
| wheel_obstacle_geom | `[330:342]` | 各轮dx/dy/dh，FR、FL、RL、RR |
| overhead_clearance | `[342:346]` | 各轮顶部上方净空，FR、FL、RL、RR |

腿顺序为FR、FL、RL、RR，每腿hip/thigh/calf；轮顺序相同。显式按名称解析，不能依赖XML内存顺序。
critic前346项保持同样字段顺序，在`[346:349]`加机身坐标线速度×2；critic本体噪声关闭，actor不读取线速度/任务编号/障碍物参数真值。
训练actor本体噪声在缩放前均匀采样：角速度±0.2、重力±0.05、腿角±0.01、腿速±1.5、轮速±1.0；同一控制步只采样一次。
命令在控制步之间变化时，调用方应在计算该步观测之前写好；同一步重复读取使用已冻结快照，不用于中途修改命令。

### 高度图、几何、净空

高度图复用现有 `perception/frame.py` 和 `encode.py` 的布局及数值规则，并用测试逐项核对；GPU实现避免循环逐环境搬到CPU。
网格13行(y)×21列(x)，x连续；x从−0.80到+0.80m，y从−0.50到+0.46m，格距0.08m。
射线按机身yaw对齐，不跟随俯仰/横滚。`h=base_z-hit_z`，障碍变高时h变小，裁剪[-1,1]；无命中编码为1，内部有效掩码单独保存。

10Hz实际发射射线，不仅是把50Hz射线结果丢帧；控制50Hz期间保持上一采集帧。训练在有效h加±3cm均匀噪声，再统一编码并计算障碍几何。
高度图噪声模拟传感器误差，actor/critic共用同一感知帧；critic只关闭本体噪声。首帧/reset立即采样，局部reset不改变其他环境缓存。
内部四轮位置也使用同一采集时刻，避免旧地图与当前轮位置混算。

每轮在前方0～0.8m、横向±0.12m范围搜索x相邻有效网格的高度突变，绝对高差≥0.08m。
边缘位置为相邻网格中心的中点；dx最小优先，再选abs(dy)最小，最后按行索引。输出dx/0.8、dy/0.5、dh/0.5，分别裁剪至[0,1]、[-1,1]、[-1,1]。
dh为左格h减右格h，因此台阶上升为正、坑下降为负。没有候选输出[1,0,0]。缺失格不伪造为障碍。

上方射线从轮中心沿世界z上移轮半径0.0839m再加0.02m处起射，方向世界+z，最远1m；输出距离/1m，未命中为1。
扫描只看环境group0，机器人视觉/碰撞位于group2/3；启动时拒绝含group0机器人几何的配置，避免只排除父body导致其他腿仍挡射线。
接触按世界坐标净合力计算。MuJoCo原生主轮/次地面传感器的符号朝主→次，适配层取相反号，转换成作用在轮子上的力。

10N、8cm突变、搜索窗口等细节是本轮冻结的默认实现，原团队文字没有逐项指定。它们已写入契约哈希，不能被专项悄悄修改。
目前缺少团队旧330维参考实现，不宣称旧330维权重与此实现逐项兼容。

## 统一动作和物理模型

机器可读清单位于 `docs/contracts/A-16-v1.json` 和 `MXZ-robot-v1.json`。
前12维是腿位置动作，后4维是轮速度动作。`q_target=q_reference+scale*filtered_action`，hip缩放0.125rad，thigh/calf缩放0.25rad；`wheel_target=10*filtered_action` rad/s。
不使用旧直行残差包络，也不强制转向轮速为0。零动作对应45°/90°目标和零轮速；受重力后实际角度可以有PD稳态偏差。

处理顺序：形状/有限值检查 → 对应物理范围的原始动作限幅 → 延迟 → 两抽头FIR → 缩放/参考角 → 最终目标限幅 → 伺服。
腿原始动作上下界逐关节由`(关节限位−参考角)/scale`计算，不统一裁剪±1。轮速最终范围±20rad/s。
腿5Hz、轮15Hz平滑使用`α*a_delayed+(1−α)*previous_delayed_action`，`α=1−exp(−2πfc/50)`；这是两抽头FIR，不是递归IIR。
训练reset时腿、轮两组分别为每环境采样0/1/2控制步延迟；确定性示例为0。reset清空原动作、延迟和滤波缓存。
`ActionProcessor` 可独立在CPU/GPU执行，提供最终腿角/轮速目标，但不负责硬件驱动。

MXZ来源为`7f97d153240c22f796c80421e77bf0a86dc0e6f2`，机器人总质量25.1kg，16个受控执行器，无源XML重复PD执行器。
hip/thigh力矩40N·m、kp80/kd3.5；calf力矩60N·m、kp150/kd3.5；轮力矩15N·m、速度增益1。
物理dt0.005s，decimation4。前腿参考0/+π4/−π2，后腿0/−π4/+π2。小腿FR/FL[-2.7,-1.21]、RL/RR[1.21,2.7]rad。
物理关节、位置动作目标及重建位置执行器同时限幅；其他关节物理范围来自MXZ XML。实际仿真软约束穿透量另行记录。
`validate_observation_contract` 同时检查编译后的质量、增益、力矩、关节范围、执行器数量和动作处理器，不能只写一个元数据标签冒充兼容。

## 外部感知与权重身份

`wheelleg_unified.encoding` 不importROS或mjlab，使用numpy及现有相同编码语义。
`encode_proprio_numpy(...)` 将IMU/编码器/指令的物理单位转换成统一前53项。
`ExternalPerception.submit(...)` 接收10Hz实测高度图、有效掩码、采集时轮位置、上方距离和时间戳；`update_wheel_loads(...)` 可在50Hz独立更新轮接触估计。
`build_observation(proprio, now_s)` 在给策略计算动作前检查采集时间。无数据、全无效、未来时间戳或超过0.3秒均抛出`PerceptionUnavailable`，`status`为旁路原因。
运行程序必须捕获并暂停策略推进/调用自己的停车逻辑；本轮没有实现ODIN1驱动、硬件安全控制器或ROS节点。

`UnifiedRunner` 的保存和加载显式处理checkpoint的`extras`，包括OBS_SPEC_ID、ACTION_SPEC_ID、346/349/16维度、观测哈希、动作哈希、机器人配置哈希。
机器人哈希包括当前资产字节及装配配置源码身份。加载前同时检查实际网络输入/输出宽度，拒绝旧53维、缺元数据、错版本或错哈希的权重。
严格保存加载以当前512/256/128网络做了随机网络回环验证，不等于已产生可用策略。

现有53维MH模型、原回放脚本和GitHub已发布包均保留。接口统一之后的下一步才是平地蒸馏、低墙课程和八项多任务训练。
