# rc_mjlab — RS03 16-DOF 轮足狗部署栈

![version](https://img.shields.io/badge/version-v0.9.2-blue)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![tests](https://img.shields.io/badge/tests-68%20%2F%2068%20%2F%2015%20%2F%2049-brightgreen)
![status](https://img.shields.io/badge/真机-未验证-orange)

一套面向 **12×RS03 腿关节 + 4×RS02 轮毂** 的 16-DOF 轮足狗 Python 部署栈：私有 CAN 协议编解码、标定链路、观测/动作契约、控制闭环、安全层、多总线驱动、单腿台架与整机 CLI。

最初基于开源仓库 [zeitvex/RC_WheelLeg](https://github.com/zeitvex/RC_WheelLeg) 的通讯层改造，现已按自研硬件的协议、ID 表、关节顺序与观测布局重写。

---

## 特性

- **协议**：29 位扩展帧 / 8 字节 / 小端；位置、速度、力矩、kp、kd 五量程量化；参数读写（0x7010/0x701C/0x7028）、零位写入（Type 6）、f32 参数（Type 17）。
- **传输层**：Linux SocketCAN、达妙 USB-CAN（`dm:`）、灵足 USB-CAN（`at:`，AT 协议）、假电机（`loopback`）。
- **多总线**：can1（前腿 1–8）/ can2（后腿 1–8）独立收发、独立统计。
- **契约单一真值**：`rl_deploy/policy_contract.json` 管关节顺序、缩放、默认姿态、增益、安全阈值、观测布局。
- **标定门禁**：10 类 `verified` 字段，未标定/未实测时拒绝真机使能（`--force-unverified --i-know-risk` 双重确认才可绕过）。
- **安全**：软起动（BOOT/RAMP）、目标偏移/轮速/倾角/IMU 新鲜度/电机超时/母线电压/温度/无力矩监控、有序急停。
- **单腿台架**：`leg_bench.py` 覆盖扫描、读帧、保持、阶跃、正弦、轮速、零位、限位。
- **可回归**：无硬件即可跑完整控制闭环（假电机），四套自测 68 / 68 / 15 / 49。

## 硬件

| 项 | 参数 |
|---|---|
| 腿关节 | RS03 ×12，峰值 60 N·m、额定 21 N·m、48 V、减速比 9:1 |
| 轮 | RS02 ×4，峰值 17 N·m，轮毂直驱 |
| 整机 | 24.5 kg，内屈后曲（thigh +0.698 rad、calf −1.082 rad），轮半径 0.08394 m |
| 供电 | 6S 22.4 V，两组 8+8 分供（GND 必须连通） |
| 总线 | 2× 独立 CAN，1 Mbps，29 位扩展帧，8 字节 |
| 轮速上限 | ≈9.0 rad/s（22.4 V 下 RS03 约为 48 V 额定的 47%） |
| CAN ID | can1 前腿 1–8（轮 4）、can2 后腿 1–8（轮 8），同构 |

> 实测 ID 表是唯一权威：`can1 = FL 1–4 + FR 5–8`，`can2 = RL 1–4 + RR 5–8`。

## 仓库结构

```
.
├── rl_deploy/                    # 部署栈
│   ├── policy_contract.json      # 契约单一真值（U-346-Load-v3）
│   ├── calibration.py            # 标定表解析 / 门禁汇总
│   ├── obs_builder.py            # 观测拼装（346 / 349）
│   ├── control_loop.py           # 50 Hz 控制环：动作→目标→安全→下发
│   ├── safety.py                 # 限幅、监控、软起动、急停
│   ├── hardware.py               # MotorBus：多总线、映射、参数读写
│   ├── run_demo.py               # 整机 CLI（loopback / 真机）
│   ├── check_onnx.py             # ONNX 维度与输出对拍
│   ├── replay_log.py             # CSV 日志回放
│   └── selftest.py               # 68 项部署自测
├── can_io/python/                # 帧编解码 / 驱动 / 传输层 / 假电机
│   └── transport/                # socketcan, dm_serial, lingzu_at, loopback
├── can_io/cpp/                   # C++ 编解码、桥接节点、49 项自测
├── can_io/udev/                  # USB-CAN 固定命名
├── tools/                        # probe_id / direction / zero / protection、
│                                 # leg_bench、check_ports、watch_bus_bw…
├── 04_calibration_template.yaml  # 整机标定表（16 电机）
├── 04_calibration_leg.yaml       # 单腿标定表（3×RS03 + 1×RS02）
└── docs/                         # 版本改动 / 用法 / 缺口 / 测试清单
```

## 快速开始

```bash
python -m pip install -r requirements.txt

# 四套自测（先全绿）
python rl_deploy/selftest.py              # 68
python can_io/python/selftest.py          # 68
python can_io/python/selftest_driver.py   # 15
cmake -S can_io/cpp -B can_io/cpp/build && cmake --build can_io/cpp/build -j
./can_io/cpp/build/can_selftest           # 49

# 无硬件跑完整闭环（假电机 + 占位策略）
python rl_deploy/run_demo.py --bus loopback \
  --calib 04_calibration_template.yaml \
  --policy onnx:rl_deploy/dummy_346.onnx \
  --steps 300 --force-unverified --i-know-risk
```

交互键：`s` 开始、`x` 急停、`r` 重新使能、`q` 退出。

单腿台架：

```bash
python tools/leg_bench.py hold --bus loopback --calib 04_calibration_leg.yaml
python tools/leg_bench.py step --bus loopback --seconds 5 --speed 0.3
python tools/leg_bench.py sine --bus loopback --amp 0.1 --freq 0.2 --seconds 8
python tools/leg_bench.py wheel --bus loopback --vel 3.0
```

真机（吊架、门禁全绿后）：

```bash
python tools/check_ports.py --devices 04_calibration_template.yaml
python tools/probe_id.py --bus dm:COM5 --ids 1-8
python rl_deploy/run_demo.py --bus can1=dm:COM5,can2=dm:COM6 \
  --calib 04_calibration_template.yaml \
  --policy onnx:<model>.onnx --imu serial:COM7 --realtime
```

完整流程、参数与排错见 **[docs/02_usage.md](docs/02_usage.md)**。

## 观测契约（U-346-Load-v3）

Actor 输入 346 维、critic 349 维；顺序**不可改**（改了等于换模型）：

| 段 | 维度 | 缩放 | 说明 |
|---|---|---|---|
| base_ang_vel | 3 | 0.25 | 机体系角速度 |
| projected_gravity | 3 | 1.0 | 重力方向 |
| command | 3 | 1.0 | vx, vy, yaw |
| joint_pos_rel | 12 | 1.0 | 相对默认姿态 |
| joint_vel | 12 | 0.05 | 关节速度 |
| wheel_vel | 4 | 0.05 | 轮速 |
| last_action | 16 | 1.0 | 上一拍动作 |
| height_scan | 273 | 1.0 | 13×21 @ 8 cm，`base_z - hit_z`，缺失默认 0.0 |
| motor_torque_leg | 12 | 1/60 | 腿力矩，±1，8 Hz 低通 |
| motor_torque_wheel | 4 | 1/19 | 轮力矩，±1 |
| wheel_speed_target | 4 | 1/20 | 上一拍实际下发轮速目标，±1 |

- 动作 16 维，逐腿交错 `[hip, thigh, calf, wheel] × FR, FL, RR, RL`；关节缩放 0.125 / 0.25 / 0.25 rad，轮 10 rad/s。
- 旧 53 维策略不能直接加载 346 维模型；兼容旧观测需把契约 `tail` 置空。
- `dummy_346.onnx` 只是链路占位（输出 = 动作×0.1），**不是策略**。

## 标定流程（5 步）

1. **扫描**：`probe_id.py` 确认 `(bus, id)` 与实测 ID 表一致。
2. **方向**：`probe_direction.py` 逐台 +0.1 rad 目测，反了改标定表 `dir: -1`。
3. **零位**：`probe_zero.py` 确认机械姿态后写 Type 6（掉电保持加 `--save`）。
4. **保护/电压**：`probe_protection.py` 写 0x700B/0x7017/0x7028；万用表核对母线电压。
5. **回填门禁**：标定表填 `verified: true`，`run_demo` 去掉 `--force-unverified` 能直接启动 = 门禁全绿。

逐步测试与通过判据见 **[docs/04_tests_to_fill.md](docs/04_tests_to_fill.md)**。

## ⚠️ 安全须知

- 第一次上电必须**吊架**，人离关节运动平面，手放急停。
- 标定未完成时（`verified: false`）**不要落地跑**；`--force-unverified` 只能在吊架/台架用。
- 方向/零位错误会导致关节反打或整体姿态偏移，务必逐台确认后再上整机。
- 两块 6S 电池的 GND 必须连通，否则 CAN 共模参考不同，会丢帧甚至烧收发器。
- 22.4 V 供电高于 RS03 允许下限、低于额定；轮速按 9.0 rad/s 封顶，不要改大。

## 已知限制

- 真机数值（方向、零位、IMU、电压阈值、总线负载）全部待实测，见 **[docs/03_gaps.md](docs/03_gaps.md)**。
- 灵足 AT 传输层仅自测通过，未上过真机；C++ 桥接节点未接真机链路。
- 无 SLAM/导航、无断线重连、无单侧失效联动。
- 高度图缺 ODIN 时填 0，策略会认为脚下是平地；坡/台阶前必须接感知。

## 文档

| 文档 | 内容 |
|---|---|
| [docs/01_version_changes.md](docs/01_version_changes.md) | 每个版本改了什么、为什么 |
| [docs/02_usage.md](docs/02_usage.md) | 安装、自测、loopback、真机、单腿、总线语法、排错 |
| [docs/03_gaps.md](docs/03_gaps.md) | 临时数、占位值、门禁清单、技术债 |
| [docs/04_tests_to_fill.md](docs/04_tests_to_fill.md) | 用测试补齐空缺的 14 项清单与判据 |

## 版本

当前 `v0.9.2`（2026-12-13）：观测 U-346-Load-v3、轮 action 10 rad/s、文档对账；自测 68 / 68 / 15 / 49。

## License

内部项目，许可证待定（TBD）。如需开源请先与作者确认。
