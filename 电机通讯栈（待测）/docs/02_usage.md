# 02 使用方法

> 所有命令都在交付包根目录（含 `rl_deploy/`、`can_io/`、`tools/` 的那一层）执行。
> 真机操作先看《03 未补齐项》和《04 测试清单》，未验证项不要直接落地跑。

## 1. 环境

- Python 3.10+（Windows 10/11 或 Linux 均可）。
- 依赖：`python -m pip install -r requirements.txt`（PyYAML、numpy、onnxruntime；`onnx` 只在导出/对拍时需要）。
- C++ 可选：CMake 3.16+，MSVC（Windows）或 g++（Linux）——只跑 C++ 自测/桥接节点时才需要。

## 2. 目录

```
.
├── README.md                     # 项目首页（GitHub）
├── requirements.txt
├── 04_calibration_template.yaml  # 整机标定表（16 电机）
├── 04_calibration_leg.yaml       # 单腿标定表（3×RS03 + 1×RS02）
├── docs/                         # 本目录：版本改动 / 用法 / 缺口 / 测试清单
├── rl_deploy/                    # 部署栈：契约、标定、观测、控制、安全、硬件、CLI
├── can_io/python/                # 帧编解码、驱动、传输层（socketcan/dm/at/loopback）、假电机
├── can_io/cpp/                   # 帧编解码 + 桥接节点 + C++ 自测
├── can_io/udev/                  # Linux 下 USB-CAN 固定命名规则
└── tools/                        # 探针与台架：probe_id/direction/zero/protection、leg_bench 等
```

## 3. 四套自测（先跑这个）

```bash
python rl_deploy/selftest.py              # 68 tests OK
python can_io/python/selftest.py          # 68 tests OK
python can_io/python/selftest_driver.py   # 15 tests OK
# C++（Linux）
cmake -S can_io/cpp -B can_io/cpp/build && cmake --build can_io/cpp/build -j
./can_io/cpp/build/can_selftest           # 49 tests OK
# C++（Windows）
can_io\cpp\build.bat && can_io\cpp\build\can_selftest.exe
```

全绿再往下。任何一套失败先修环境/依赖，不要带病上真机。

## 4. Loopback 快速验证（无硬件）

```bash
python rl_deploy/run_demo.py --bus loopback \
  --calib 04_calibration_template.yaml \
  --policy onnx:rl_deploy/dummy_346.onnx \
  --steps 300 --force-unverified --i-know-risk
```

预期：打印两条总线、16 电机使能、`16/16 停止`、退出码 0。交互键：`s` 开始、`x` 急停、`r` 重新使能、`q` 退出。

只跑单腿（默认 can1 的 1–4）：

```bash
python tools/leg_bench.py hold --bus loopback --calib 04_calibration_leg.yaml --pose stance
python tools/leg_bench.py step --bus loopback --seconds 5 --speed 0.3
python tools/leg_bench.py sine --bus loopback --amp 0.1 --freq 0.2 --seconds 8
python tools/leg_bench.py wheel --bus loopback --vel 3.0 --wheel-tol 0.5
```

> `loopback` 是假电机：它能验证编码、限幅、超时、日志、门禁，**验证不了**真实的机械方向、零位、齿隙和电流环。假模型的阶跃响应比真机慢（回路里 `FakeBus` 的回复被传输层限速），别拿它的超调量当真。

## 5. 真机整机流程（吊架）

### 5.1 接线与端口

1. 两路 USB-CAN 分别插 can1（前腿 1–8）、can2（后腿 1–8）；轮是 4 和 8 号。
2. Linux 装 udev 规则（`can_io/udev/99-rc-usb.rules`）后固定成 `/dev/rc_can_front`、`/dev/rc_can_rear`。
3. 检查端口映射：

```bash
python tools/check_ports.py --devices 04_calibration_template.yaml
# 0=全部就绪；3=有设备缺失（逐条列出，常见于串号漂移/没插）；2=04 表没有 devices 段
```

### 5.2 扫描与标定

```bash
python tools/probe_id.py        --bus dm:COM5 --ids 1-8
python tools/probe_direction.py --bus dm:COM5 --ids 1-8 --step 0.1 --kp 5
python tools/probe_zero.py      --bus dm:COM5 --ids 1-8        # 交互式，确认后写零位
python tools/probe_protection.py --bus dm:COM5 --id 1 --torque 20 --speed 12
```

- 扫描结果与实测 ID 表对不上，**先停下来改线/改表**，不要将就。
- 方向：命令 +0.1 rad，肉眼看关节往"正方向"转；反了就改标定表 `dir: -1`。
- 零位：保持住当前姿态，确认角度读数与机械姿态一致再写；写完把 `verified` 置 true。

### 5.3 回填标定表与门禁

把 `(bus,id)`、`dir`、`zero_offset`、`verified: true` 填进 `04_calibration_template.yaml`；同时把 `can.expected_bus_load`、`safety.min_bus_voltage`、`imu.*` 等实测值补齐。然后跑：

```bash
python rl_deploy/run_demo.py --bus can1=dm:COM5,can2=dm:COM6 \
  --calib 04_calibration_template.yaml \
  --policy onnx:<你的模型>.onnx \
  --imu serial:COM7 --realtime --log log_run.csv
```

- 没给 `--force-unverified` 时，任意一项 `verified` 为 false 或 `check_ports` 失败都会拒绝使能。
- 真机 + 未验证项必须同时加 `--force-unverified --i-know-risk`，这是刻意设计的"双重确认"。
- `--imu`：真机必须给 `serial:<port>`；没有可用 IMU 时加 `--i-know-tilt-disabled` 显式接受"倾倒保护不可用"。

### 5.4 监控

- 控制台每 `--every` 拍打印一次（默认 50）。
- CSV 日志列含 target/measured/obs sat/电压/温度/门禁状态，可 `python rl_deploy/replay_log.py log_run.csv` 回放。
- 策略输出对拍：`python rl_deploy/check_onnx.py <model>.onnx`（期望 `U-346-Load-v3 | 346→346 OK`、`16→16 OK`）。

## 6. 总线语法

| 写法 | 含义 |
|---|---|
| `loopback` | 假电机（默认） |
| `socketcan:can0` | Linux SocketCAN |
| `dm:COM5` | 达妙 USB-CAN（默认 921600 波特率） |
| `at:COM5` 或 `at:COM5@115200` | 灵足 USB-CAN（AT 协议） |
| `can1=dm:COM5,can2=dm:COM6` | 多条总线，命名必须与标定表的 `bus` 字段一致 |

`run_demo` 的 `--bus` 不命名时，按标定表里 `bus` 字段出现顺序一一对应；数量必须一致，否则报错退出（退出码 2）。

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| `run_demo` 报 `--bus` 给的条数与标定表不一致 | 用 `can1=...,can2=...` 显式命名，或只跑单条总线的标定表 |
| `check_ports` 返回 3 | 有设备缺失/未插/串号漂移；先 `python tools/list_usb_ports.py` 看 VID/PID/序列号，再改 `devices:` 或装 udev |
| 灵足 AT 无响应 | 先确认线序/波特率（921600 或 115200），用 `rs03_cli.py` 或 `probe_id` 单发；AT 传输层目前未上过真机 |
| 使能后立即停 | 看门禁打印：通常是 IMU 未接（`--imu` 缺失）、电压低于阈值或标定 `verified=false` |
| 关节方向反 | 改 `dir: -1`，不要改 `default_dof_pos` 的符号 |
| ONNX 输入维度不符 | `check_onnx.py` 报 346/349；确认模型是 v3（346）而不是旧 53 维 |
