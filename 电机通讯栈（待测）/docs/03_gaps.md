# 03 未补齐项：临时数、占位数据和空洞

> 结论先说：**代码链路是通的，但所有"真机数值"都没有填**。`verified` 门禁就是为这件事设计的——没填完，`run_demo` 不会让你在真机上使能。
> 本文件列出的每一项，在对应测试完成前都应视为"不可信"。

## 1. 门禁总开关

整机标定表头部有 `verified: false` 总开关；另有 10 类子门禁（`calibration.py` 汇总，`run_demo` 检查）：

| # | 字段 | 位置 | 当前 | 含义 |
|---|---|---|---|---|
| 1 | `motors[].verified` | 04 表每台电机 | 全 false | 该电机的 ID/方向/零位/限位已实测 |
| 2 | `motors_verified` | 04 表 meta | false | 16 台全部完成 |
| 3 | `limits.encoding_verified` | 04 表 | false | MIT 五量程与编码已对过 |
| 4 | `limits.protection_verified` | 04 表 | false | 电机侧限幅（0x700B/0x7017/0x7028）已确认 |
| 5 | `robot.stand_pose_verified` | 04 表 | false | 站高/默认姿态在真机确认 |
| 6 | `can.expected_bus_load_verified` | 04 表 | false | 总线负载实测 |
| 7 | `imu.verified` | 04 表 | false | IMU 型号/轴符号/方向 |
| 8 | `obs.default_dof_pos_verified` | 04 表 | false | 默认姿态按关节系填好 |
| 9 | `safety.min_bus_voltage_verified` | 04 表 | false | 低压停机阈值确认 |
| 10 | `safety.imu_age_warn_verified` | 04 表 | **true（占位，未验证）** | IMU 超时告警阈值 |

第 10 项是唯一的 `true`，但它是模板占位，**不是验证过的值**；上线前按测试清单实测或改成 `false`。

## 2. 占位/临时值清单

| 项 | 当前值 | 位置 | 风险 | 怎么补 |
|---|---|---|---|---|
| 关节方向 | 全部 `dir: +1` | 04 表 `motors[]` | **最危险**：方向错 = 第一次使能就打腿/反关节 | `probe_direction.py` 逐台 +0.1 rad 目测 |
| 零位 | 全部 `zero_offset: 0.0` | 04 表 `motors[]` | 零位错 = 所有姿态整体偏一个角度 | `probe_zero.py`，确认后写 Type 6，再回填 |
| IMU 型号/端口 | `port/dev/serial` 均为占位 | 04 表 `imu:` | 读不到 IMU → 使能被拒或倾倒保护失效 | 读 IMU 手册/标签，填 `port`、`dev`、波特率 |
| IMU 标定 | `gyro_scale: 0.25` 照抄旧狗 | 04 表 + 契约 | 角速度幅值/符号错，策略输入失真 | 两点法（静止 + 已知转速）标定，确认三轴符号 |
| IMU 刷新率 | 未知 | — | 500 ms 超时与 50 Hz 控制环的相位关系未验证 | 测时间戳抖动，必要时降采样/加缓冲 |
| 关节限位 | 旧狗经验值 | 04 表 `joint_limits` | 与 RS03 实际几何/干涉不符 → 撞限位或过约束 | 吊架慢速扫极限，记录机械止点 |
| 站高 | `robot.stand_height: 0.458`，另一处 `0.3961` | 04 表 `robot:` | 两处不一致，默认姿态落地高度可能不是 0.458 | 用实测 leg 几何重算，统一后置 `stand_pose_verified` |
| 母线低压阈值 | `safety.min_bus_voltage: 17.0` | 契约 + 04 表 | 6S 锂电放到 ~19.6 V 已该停；17.0 V（≈2.83 V/芯）偏危险 | 放电测试记录电压-时间曲线，取拐点上方 |
| 总线负载估计 | `expected_bus_load: 0.42` | 04 表 | 200 Hz 双总线估算值，未实测；串口 921600 下达妙实测 73.6 kB/s ≈80% | `watch_bus_bw.py` 跑 10 min，记录丢帧率 |
| 总线超时 | `can.can_timeout_ms: 0`（禁用） | 04 表 | 靠 `motor_timeout_steps: 25`（≈500 ms）兜底，真实丢帧行为未验证 | 拔线注入测试，确认 500 ms 内停机 |
| USB 端口 | `dm:/dev/rc_can_front` 等示例 | 04 表 `devices:` | 只是模板；Windows 是 COM 口，Linux 要 udev | `check_ports.py` / `list_usb_ports.py` 按 VID/PID/序列号填 |
| 高度图 | `height_scan` 全 0（`perception_fill: 0.0`） | 契约 | 策略以为"脚下永远是平地"；坡/台阶上会踩空 | 接 ODIN/深度相机；或训练时用同样的 fill 覆盖 |
| 策略模型 | `dummy_346.onnx` | `rl_deploy/` | 手搓占位（输出 = 动作×0.1），只验证链路，**不是策略** | 用训练侧导出的 U-346-Load-v3 模型替换 |
| RS02 力矩常数/减速比 | 按 19 N·m 量程反推 | `rs03_frame.py`/`hardware.py` | 力矩估计（观测里的 motor_torque）幅值可能偏 | 台架用测功/砝码标定，或按电流-力矩线性拟合 |
| 电机温度 | 直接读上报值 | 驱动 | 单位/刷新率/是否定子温度未确认 | 加热/负载测试对表 |

## 3. 已知不一致 / 技术债

1. **04 表电机顺序是 fl, fr, rl, rr，契约是 FR, FL, RR, RL**：`joint_maps()` 按名字重排，这是设计内的；但改表时不要删关节名或改名，否则重排失败。
2. **`obs` 段改 04 表不生效**：唯一真值在 `policy_contract.json`；04 表只做记录对账。改布局必须两边一起改。
3. **`control.motor_hz: 200` 未被消费**：控制环按 `policy_hz: 50`；驱动层按 8 ms 轮询。配置项是给未来用的。
4. **`safety.imu_age_warn_verified: true` 是占位**（见上表）。
5. **单侧失效联动未实现**：一条总线掉线只会让该总线电机超时停止，另一条不会自动联动急停；目前靠操作员/上层。
6. **两路 VBUS 上电检查未实现**：没有校验两块电池电压差。
7. **`zero_offset` 与 udev/端口无联动**：换 USB 口后 `check_ports` 能发现漂移，但不会自动改标定。

## 4. 未实现/未验证功能

| 项 | 状态 | 说明 |
|---|---|---|
| 灵足 AT 传输层 | 代码 + 自测（68 项）通过，**未上过真机** | 无重连、无流控、无超时重传；线序/波特率需现场确认 |
| C++ 桥接节点 | 改造版能编译、49 项自测通过 | 未接入真机 ROS2 链路 |
| SLAM/导航 | 无 | 只有遥操作/策略闭环，无建图定位 |
| 断线重连 | 无 | 拔插 USB-CAN 需重启进程 |
| 单腿→整机自动标定 | 无 | 标定值需手工回填 |
| 策略训练侧 | 不在本仓库 | 只提供部署契约与 dummy 模型 |

## 5. 文档口径说明

原始工作区还有 01–26 号过程文档（基线锁定、审计、象限分析等），**不在本交付包内**：它们记录的是开发过程，不是使用说明。需要追溯某次决策时，去原工作区 `rc_mjlab/` 下按编号找。
