# 12×RS03 腿 + 4×RS02 轮 + U-346-Load-v3 (346维) + Livox Mid-360 部署与实测指南

本目录已全面升级为 **12×RS03 腿 + 4×RS02 轮** 底层混装驱动，并完整对齐团队仓库 `beifen` 分支的 **`U-346-Load-v3`（346 维观测）+ `A-16-v2`（16 维动作滤波与 `FR/FL/RL/RR` 自动映射）**，传感器默认适配 **Livox Mid-360 / Mid-360S**（独立点云转 273 维高度图节点 + 无雷达平地兜底）。

---

## 零、U-346-Load-v3 (346 维) 与 Livox Mid-360 接入速览

1. **346 维观测切片（`src/sim2real_common/include/sim2real_common/u346_policy_contract.hpp`）**：
   - `[0, 53)`：本体感知（`base_ang_vel*0.25`、`projected_gravity`、`cmd`、`joint_pos - ref`、`joint_vel*0.05`、`wheel_vel*0.05`、`last_actions`，自动完成硬件 `FL/FR/RL/RR` ↔ 策略 `FR/FL/RL/RR` 映射，**无需改电机 CAN ID**）
   - `[53, 326)`：`height_scan` 273 维地形高度图（`13×21 @ 8cm`，`x∈[-0.80,0.80]`、`y∈[-0.50,0.46]`，x 连续展开，`height = clamp(z_base - z_ground, -1, 1)`）
   - `[326, 342)`：`motor_torque` 16 维（8Hz 一阶低通滤波后除以 `motor_torque_normalizers`，钳位 `[-1, 1]`）
   - `[342, 346)`：`wheel_speed_target` 4 维（上一拍经 `A-16-v2` FIR 与限幅后的轮速目标 ÷ `20.0`）
2. **Livox Mid-360 / Mid-360S 接线与配置**：
   - **供电**：DC `9V~27V`（推荐 `12V`，**严禁接 48V 腿电**，RJ-45 严禁接 PoE）。
   - **网络**：Mid-360 出厂默认 IP `192.168.1.1XX`，Jetson Nano 对应网口设静态 IP `192.168.1.50/24`。
   - **驱动与话题**：启动官方 `livox_ros_driver2` 发布 `/livox/imu`（200Hz）与 `/livox/lidar`（`PointCloud2`）。
   - **外参与平地兜底**：在 `src/sim2real_bringup/config/runtime.yaml` 中按实际安装填写 `imu_extrinsic_rpy_deg`、`lidar_extrinsic_xyz`、`lidar_extrinsic_rpy_deg`；若未接雷达（架空/平地测试），保持 `height_scan_fallback_flat: true` 即可自动填充平地高度。
3. **两套机身参数切换（`runtime.yaml` 一键改，不用重编译）**：
   - **默认 `MXZ-16DOF`**：`motor_torque_normalizers: [60×12, 19×4]`、`height_scan_flat_ground_m: 0.3362`、`rough_default_dof_pos` 为 `0/±45°/∓90°`。
   - **切换 `16DOG-URDF-2-1206`**：按 `runtime.yaml` 内注释修改 `motor_torque_normalizers: [45,45,65×4, 15×4]`、`height_scan_flat_ground_m: 0.3293` 及对应站姿与 `leg_kp/leg_kd`。

---

## 一、改了哪些文件

| 文件 | 改动说明 |
| --- | --- |
| `src/sim2real_common/include/sim2real_common/robstride_protocol.hpp` | **新增**单一事实源协议头文件（纯 C++17，无 ROS2 依赖）：RS03/RS02 五量程与 `Kt`、29 位扩展帧编解码（`Bit15~8` 电机 ID、`0xFD` 主机 ID）、NaN/Inf 保护、`0x701C` / `0x3007` 双 VBUS 寄存器常量。 |
| `src/sim2real_common/include/sim2real_common/deployment_contract.hpp` | 新增 `kMotorModelMap`（索引 `0..11` = `RS03`，`12..15` = `RS02`）；总线与 ID 映射保持 `can1: FL=1..4, FR=5..8`、`can2: RL=1..4, RR=5..8`。 |
| `src/sim2real_hw/include/sim2real_hw/hardware_bridge_node.hpp` | `MotorConfig` 新增 `model` 字段；`writeOperationFrame` 按型号编码；`estimateCurrentArms` 按 `index` 取 `Kt`；拆分腿/轮限幅、增益（`leg_kp`/`leg_kd`/`wheel_kd`）和诊断阈值参数。 |
| `src/sim2real_hw/src/hardware_bridge_node.cpp` | 全部编解码统一调用 `robstride_protocol.hpp`；RS03/RS02 分别下发 `0x7017`/`0x700B` 限幅；轮询 VBUS 自动匹配 RS03=`0x701C`、RS02=`0x3007` 且解析兼容两者；启动打印 16 电机映射表。 |
| `src/sim2real_bringup/config/runtime.yaml` | 增加 `leg_*` / `wheel_*` 混装增益、限幅及诊断阈值配置项。 |
| `src/sim2real_bringup/config/deployment_contract.yaml` | 补充 `motor_model_map` 参考记录。 |
| `src/sim2real_hw/test/test_robstride_protocol.cpp` | **新增**纯 C++17 协议单元测试（验证黄金向量 `Kp=50 -> RS03:655 vs RS02:6554`、`Kd=1.5 -> RS03:983 vs RS02:19661`、`Bit15~8` 解包、NaN 钳位等）。 |
| `src/sim2real_hw/src/motor_bench_tester.cpp` | **新增**独立 C++ SocketCAN 裸电机台架实测工具（直接 `#include` 同一份 `robstride_protocol.hpp`，自动识别 `gs_usb`，支持只读扫表、单电机驱动、逐个交互全测、`Ctrl+C` 急停失能×3）。 |
| `scripts/test_hw_node_ros2.py` | **新增** ROS2 节点级实测脚本（通过 `/runtime/state` 与 `/runtime/target` 实测真正跑起来的 `sim2real_hw_node`）。 |
| `scripts/build_and_test.sh` | **新增** Nano 一键编译测试脚本（自动编译并运行协议单测、台架实测程序，可选 `--bringup-can` 和 `--ros2`）。 |
| `scripts/verify_offline.py` | **新增**离线静态自检脚本（Windows/Linux 通用，零依赖）。 |

---

## 二、16 电机映射表

| 索引 | 关节名 | 逻辑总线 | CAN ID | 型号 | MIT 五量程 (`P / V / T / Kp / Kd`) |
| :---: | --- | :---: | :---: | :---: | --- |
| 0~2 | `fl_hip_abduction / fl_hip_pitch / fl_knee` | `1` (前) | `1, 2, 3` | **RS03** | `±12.57 / ±20 / ±60 / 5000 / 100` |
| 3~5 | `fr_hip_abduction / fr_hip_pitch / fr_knee` | `1` (前) | `5, 6, 7` | **RS03** | `±12.57 / ±20 / ±60 / 5000 / 100` |
| 6~8 | `rl_hip_abduction / rl_hip_pitch / rl_knee` | `2` (后) | `1, 2, 3` | **RS03** | `±12.57 / ±20 / ±60 / 5000 / 100` |
| 9~11 | `rr_hip_abduction / rr_hip_pitch / rr_knee` | `2` (后) | `5, 6, 7` | **RS03** | `±12.57 / ±20 / ±60 / 5000 / 100` |
| 12 | `fl_wheel` | `1` (前) | `4` | **RS02** | `±4π / ±44 / ±17 / 500 / 5` |
| 13 | `fr_wheel` | `1` (前) | `8` | **RS02** | `±4π / ±44 / ±17 / 500 / 5` |
| 14 | `rl_wheel` | `2` (后) | `4` | **RS02** | `±4π / ±44 / ±17 / 500 / 5` |
| 15 | `rr_wheel` | `2` (后) | `8` | **RS02** | `±4π / ±44 / ±17 / 500 / 5` |

---

## 三、上传到 Jetson Nano 后的分步实测流程

> ⚠️ **供电安全提醒**
> - **桌面裸电机空载测试**：当前共用 24V / 6S（~22–25V）可正常通电与轻载微动，测试工具对 RS03 在 18~24V 之间会打印 `[WARN]` 但允许测试；对 **RS02 超过 28V 会直接拒绝使能保护**。
> - **未来整机带载运行**：RS03 说明书额定 **48V（24~60V）**，RS02 额定 **24V**。整机务必**分两路供电（腿 48V、轮 24V，共 GND）**，切勿把 48V 接到 RS02 轮子上！

### 第 0 步：上传目录到 Nano
在 Windows PowerShell 执行（示例路径，按需调整）：
```powershell
scp -r f:\RC2027\RC_WheelLeg-main\sim2real_ros2_v3_rs03_mixed jetson-nano:~/RC_WheelLeg/
```

### 第 1 步：编译并运行 C++ 协议单测 + 编译裸电机实测工具
在 Nano 终端执行：
```bash
cd ~/RC_WheelLeg/sim2real_ros2_v3_rs03_mixed
chmod +x scripts/build_and_test.sh scripts/test_hw_node_ros2.py
bash scripts/build_and_test.sh --bringup-can
```
看到 `ALL ROBSTRIDE PROTOCOL TESTS PASSED!` 即说明 `robstride_protocol.hpp` 编解码与 RS03/RS02 映射在 ARM64 实机编译器上全部通过。

### 第 2 步：只读扫描在线电机（不上力）
```bash
# 双总线自动识别
./build_bench/sim2real_motor_tester --scan

# 若桌面一次只接一路 USB-CAN（如 can0）测单颗裸电机
./build_bench/sim2real_motor_tester --can-if can0 --scan

# 若有还没改 ID 的出厂 127 号电机
./build_bench/sim2real_motor_tester --can-if can0 --scan-all
```

### 第 3 步：C++ 裸电机逐个驱动验证（共享同一份 `robstride_protocol.hpp`）
台架默认软限幅：**RS03 力矩 3.0 N·m / RS02 力矩 2.0 N·m / 速度 4.0 rad/s / 电机侧看门狗 `500 ms`**，退出或 `Ctrl+C` 连发 3 次 `DISABLE`。

```bash
# 1) 先 dry-run 只读预检（不加 --yes 不上力）
./build_bench/sim2real_motor_tester --can-if can0 --test-joint fl_hip_abduction

# 2) 确认裸电机已放稳、轴无遮挡后加 --yes 轻柔往返驱动（RS03: ±0.50 rad 余弦摆动；RS02: +2.0 rad/s 缓升缓降）
./build_bench/sim2real_motor_tester --can-if can0 --test-joint fl_hip_abduction --yes

# 测试 RS02 轮子示例
./build_bench/sim2real_motor_tester --can-if can0 --test-joint fl_wheel --yes

# 一键交互式逐个过完 16 颗（每颗前按 Enter，可 's' 跳过、'q' 退出）
./build_bench/sim2real_motor_tester --test-all --yes

# 紧急全失能
./build_bench/sim2real_motor_tester --disable-all
```
每颗看到 `[PASS]`（且 `max|tau|` 正常、无故障码、温度正常）即证明通信与驱动参数完全正确。

### 第 4 步：ROS2 `sim2real_hw_node` 整节点实测
```bash
# 编译 ROS2 包
bash scripts/build_and_test.sh --ros2
source install/setup.bash
```

开 **终端 A** 启动真实 `sim2real_hw_node`（**桌面裸电机务必覆盖为低刚度/低力矩**，否则默认 `leg_kp=50` 在空载裸电机上会非常猛！）：
```bash
ros2 run sim2real_hw sim2real_hw_node --ros-args \
  -p dry_run:=false -p can0_name:=can0 -p can1_name:=can1 \
  -p leg_kp:=5.0 -p leg_kd:=0.8 -p leg_torque_limit_nm:=3.0 \
  -p wheel_kd:=0.5 -p wheel_torque_limit_nm:=2.0 -p safety_enabled:=false
```
*(若重启后 `gs_usb` 接口编号不是 `can0`/`can1`，用 `ip -br link` 确认并相应修改 `can0_name`/`can1_name`。)*

开 **终端 B** 运行 ROS2 校验脚本：
```bash
source ~/RC_WheelLeg/sim2real_ros2_v3_rs03_mixed/install/setup.bash

# 只读查看 16 电机实时状态
python3 scripts/test_hw_node_ros2.py --status

# 单关节干跑检查反馈
python3 scripts/test_hw_node_ros2.py --test-joint fl_hip_abduction

# 单关节实际下发 /runtime/target 轻柔验证
python3 scripts/test_hw_node_ros2.py --test-joint fl_hip_abduction --yes
python3 scripts/test_hw_node_ros2.py --test-joint fl_wheel --yes
```
