# 04 测试清单：用测试把空缺补上

> 用途：把《03 未补齐项》里的每个临时值变成实测值，并让 `verified` 门禁真正变绿。
> 建议顺序：T0 → T1–T7（台架/单机）→ T8（单腿）→ T9（整机吊架）→ T10（落地低速）→ T11–T14（验收/注入）。
> 每项做完，把结果写回 `04_calibration_template.yaml` 对应字段，并把对应 `verified` 置 `true`；**不要只改 true 不记录数值**。

## T0 环境自检

- 前置：无。
- 步骤：跑四套自测（见 `docs/02_usage.md` 第 3 节）；`python tools/check_ports.py --devices 04_calibration_template.yaml`。
- 通过判据：68/68/15/49 全绿；check_ports 返回 0。
- 记录：命令输出截图/文本。

## T1 单台电机通信与反馈（can1 前腿 1–8）

- 前置：总线接好、终端电阻 120 Ω、1 Mbps。
- 步骤：`probe_id.py --bus <bus> --ids 1-8`，逐台读位置/速度/温度/电压；再 `rs03_cli.py` 读 0x7010 参数。
- 通过判据：8 台全部应答；ID 与实测表一致（can1 前腿 1–8，轮 4）；电压读数与万用表差 < 0.5 V；温度在室温附近。
- 记录：`motors[].verified`（逐台）。

## T2 方向矩阵（最危险，逐台）

- 前置：T1 通过；电机已上电、机器人吊起/悬空。
- 步骤：`probe_direction.py --bus <bus> --ids <一台> --step 0.1 --kp 5`；一台一台来，人眼确认关节转向；反了改 04 表 `dir: -1`。
- 通过判据：命令正角度 → 关节按预期方向（hip 外展、thigh 前摆、calf 伸膝、轮前进）转 ±0.1 rad；16 台全对。
- 记录：04 表 `dir`；`motors[].verified`。

## T3 零位写入与回读

- 前置：T2 通过；机器人摆在标定姿态（内屈后曲，`default_dof_pos`）。
- 步骤：`probe_zero.py --bus <bus> --ids <一台>`，先 `--dry-run` 看读数，确认角度与机械姿态一致后写 Type 6；再回读确认；需要掉电保持时加 `--save`（Type 22 写 Flash）。
- 通过判据：写零位后位置读数 ≈ 0；断电重启后零位保持（若写 Flash）；16 台全做。
- 记录：`zero_offset`；`motors[].verified`。

## T4 IMU 标定

- 前置：IMU 装好、串口/驱动可读。
- 步骤：①静止 10 s 记录原始三轴，算零偏；②水平放置，确认 projected_gravity ≈ (0,0,-1)；③绕各轴手动转已知角度，确认符号与量程；④记录刷新率与时间戳抖动。
- 通过判据：零偏 < 0.5°/s 量级；重力方向误差 < 2°；符号与训练侧一致；刷新率 ≥ 100 Hz（50 Hz 控制环余量）。
- 记录：04 表 `imu:`（型号/port/dev/serial/gyro_scale）；`imu.verified: true`；`safety.imu_age_warn_verified: true`（实测后）。

## T5 电压与低压阈值

- 前置：满电 6S（25.2 V）双电池；可调电源或放电负载。
- 步骤：记录满电、50%、20% 时电机读到的母线电压与万用表值；缓慢降压到保护点，观察策略/安全层是否停；确定 `min_bus_voltage`。
- 通过判据：读数误差 < 0.5 V；阈值取"不会误停、又能在电芯 3.0 V 前停"的值（建议 ≥ 19.0 V，按实测曲线定）。
- 记录：`safety.min_bus_voltage`；`safety.min_bus_voltage_verified: true`。

## T6 总线带宽与负载

- 前置：整机 16 台，控制环 50 Hz，总线 1 Mbps / USB-CAN 921600。
- 步骤：`watch_bus_bw.py --bus <bus>` 同时跑 `run_demo` 10 min（50/50、100/100、200/200 各一轮）；记录丢帧/超时计数。
- 通过判据：200 Hz 下丢帧率 < 0.1%/min；`can.expected_bus_load` 与实测相符（±10%）。
- 记录：`can.expected_bus_load`；`can.expected_bus_load_verified: true`。

## T7 电机保护参数

- 前置：T1/T3 通过。
- 步骤：`probe_protection.py --id <n> --torque 20 --speed 12 --timeout-ms 500` 写 0x700B/0x7017/0x7028；回读；撤掉一条指令帧，看电机是否在超时后停。
- 通过判据：参数回读一致；超时后 500 ms 内力矩归零；16 台全做（轮力矩 15）。
- 记录：`limits.protection_verified: true`；`can.can_timeout_ms` 如需启用则填。

## T8 单腿台架（3×RS03 + 1×RS02）

- 前置：T1–T3 对 can1 的 1–4 完成；`04_calibration_leg.yaml` 回填。
- 步骤：`leg_bench.py scan` → `hold --pose stance` → `step --speed 0.3` → `sine --amp 0.1 --freq 0.2` → `wheel --vel 3.0` → `zero` → `limits`。
- 通过判据：scan 4/4；hold 静止误差 < 0.06 rad；阶跃/正弦跟踪误差 < 0.06 rad；轮速稳态误差 < 0.5 rad/s；限位动作不撞机械止点。
- 记录：`04_calibration_leg.yaml` 全部 `verified: true`；误差数据贴进报告。

## T9 整机吊架（第一次全 16 台）

- 前置：T1–T8 通过；整机吊架、急停手边。
- 步骤：scan can1/can2 各 8 台 → 方向复核 → zero → `run_demo --force-unverified --i-know-risk --imu serial:<port>` 小步慢跑（`--steps` 小、`--every 10`）；观察 BOOT/RAMP、电压、温度、力矩。
- 通过判据：16/16 使能；软起动无冲击；急停 < 0.5 s 停机；无过温/过流/丢帧告警。
- 记录：04 表 `motors_verified`、`robot.stand_pose_verified`、`obs.default_dof_pos_verified`。

## T10 落地低速（受控环境）

- 前置：T9 通过；空旷平地、保护垫、急停。
- 步骤：站立 30 s → 0.1 m/s 前进/后退 → 0.2 m/s → 原地转 0.3 rad/s；每档 60 s。
- 通过判据：不摔、无异常电流、轮速跟踪误差 < 0.5 rad/s、姿态恢复 < 1 s。
- 记录：CSV 日志 + 视频；`run_demo` 去 `--force-unverified` 后能直接启动（证明门禁全绿）。

## T11 ONNX 验收

- 前置：训练侧交付真实 346/349 模型。
- 步骤：`check_onnx.py <model>.onnx`；用同一输入分别跑 PyTorch 和 onnxruntime 对拍 100 组；`run_demo --policy onnx:<model>` 对比 dummy 行为。
- 通过判据：`346→346 OK`、`16→16 OK`；逐元素误差 < 1e-4；动作输出范围正常。
- 记录：对拍误差表；模型 hash。

## T12 故障注入

- 前置：T9 通过。
- 步骤：运行中依次：拔一条 CAN → 拔 USB-CAN → 断 IMU → 电压降到阈值 → 单电机堵转。
- 通过判据：每种故障都在 500 ms 内进入安全停止；日志有明确原因；不出现"带着目标继续输出"。
- 记录：故障-响应表；需要时补"单侧失效联动"。

## T13 RS02 轮参数标定

- 前置：台架可固定轮子。
- 步骤：已知电流 → 测轮毂力矩（砝码/测功机）；已知转速 → 测反电动势/减速比；拟合力矩常数。
- 通过判据：力矩估计误差 < 10%；`motor_torque_wheel` 观测幅值合理。
- 记录：常数写回代码/配置；契约不变。

## T14 多总线与传输层

- 前置：两路 USB-CAN + 灵足 AT 适配器。
- 步骤：`run_demo --bus can1=dm:COM5,can2=dm:COM6` 跑 10 min；`--bus at:COM5@921600` 单总线；one bus 拔掉，看另一条是否继续 + 是否该联动停。
- 通过判据：两条独立计数正确；AT 无丢帧/粘包；故障时行为符合设计（当前：各自停，不联动）。
- 记录：总线统计；AT 现场结论。

## 记录模板

| 测试 | 日期 | 结果 | 关键数值 | 回填字段 |
|---|---|---|---|---|
| T1 | | | | motors[].verified |
| T2 | | | | dir |
| T3 | | | | zero_offset |
| T4 | | | | imu.* / gyro_scale |
| T5 | | | | min_bus_voltage |
| T6 | | | | expected_bus_load |
| T7 | | | | protection_verified |
| T8 | | | | 04_calibration_leg.yaml |
| T9 | | | | motors_verified 等 |
| T10 | | | | — |
| T11 | | | | — |
| T12 | | | | — |
| T13 | | | | 力矩常数 |
| T14 | | | | — |
