"""RL 部署闭环演示：一条命令跑通「状态 → 观测 → 策略 → 动作 → CAN → 电机」。

不接硬件（loopback + 假电机）也能跑，用来验证：
  * 契约维度（53 / 346）对不对
  * 观测字段顺序与缩放有没有漏
  * 动作 → 关节目标 → MIT 帧 → 反馈 的闭环是否连通
  * 安全门（倾倒/过热/无反馈）会不会正常触发

用法：
    python run_demo.py                                  # 零动作，300 步
    python run_demo.py --policy random --steps 500      # 随机动作，看方向与限幅
    python run_demo.py --policy onnx:model_6800.onnx    # 真模型（会校验输入维度）
    python run_demo.py --realtime --steps 500           # 按 50 Hz 真实节拍跑

接标定表（真机前的正确姿势）：
    python run_demo.py --calib ..\\04_calibration_template.yaml --force-unverified
    # 未加 --force-unverified 时，任何 verified=false 的必测项都会拒绝使能并列出清单。

整机两条总线（v0.9.0，can1=前腿 / can2=后腿）：
    python run_demo.py --bus can1=dm:COM3,can2=dm:COM5 --calib ..\\04_calibration_template.yaml --realtime
    python run_demo.py --bus socketcan:can1,socketcan:can2 --calib ..\\04_calibration_template.yaml --realtime
    # 只写一条 --bus loopback 时，会按标定表的 bus 字段自动展开成多条仿真总线。
"""

from __future__ import annotations

import argparse
import os
import signal
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:  # Windows 控制台统一 UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

from contract import Contract, default_contract_path  # noqa: E402
from control_loop import ControlLoop  # noqa: E402
from hardware import MotorBus, StaticImu  # noqa: E402
from logger import CsvLogger  # noqa: E402
from policy import load_policy  # noqa: E402


def parse_ids(text: str):
    ids = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            ids.extend(range(int(lo), int(hi) + 1))
        else:
            ids.append(int(part))
    return ids


def parse_buses(text: str):
    """--bus → [(总线名, spec)]。支持逗号分隔多条：
        "loopback"                                  → [("loopback", "loopback")]
        "socketcan:can1,socketcan:can2"             → 名字自动取冒号后（can1/can2）
        "can1=dm:COM3,can2=dm:COM5"                 → 显式命名（与标定表 bus 字段对齐）
    v0.9.0 多总线：整机 16 关节分布在两条线上时按顺序给两条。
    """
    out = []
    for part in [p.strip() for p in text.split(",") if p.strip()]:
        if "=" in part:
            name, spec = part.split("=", 1)
            name, spec = name.strip(), spec.strip()
        else:
            spec = part
            name = spec.split(":", 1)[1] if ":" in spec else spec
        if not spec:
            raise ValueError("空的总线 spec：%r" % part)
        out.append((name, spec))
    if not out:
        raise ValueError("--bus 不能为空")
    return out


def _install_signal_handlers() -> None:
    """Ctrl+C / SIGTERM 都走 finally：先 stop_all 再关总线（象限 III-5）。"""

    def _raise(signum, frame):  # noqa: ARG001
        raise KeyboardInterrupt("收到信号 %d" % signum)

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, _raise)
            except (ValueError, OSError):
                pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="RL 部署闭环演示")
    ap.add_argument("--contract", default=default_contract_path())
    ap.add_argument("--calib", default="", help="标定表 yaml；给了就以它为准（ID/姿态/增益/缩放）")
    ap.add_argument("--force-unverified", action="store_true", help="允许在 verified=false 时使能（危险）")
    ap.add_argument("--policy", default="zero", help="zero | random | onnx:<path>")
    ap.add_argument("--bus", default="loopback",
                    help="单条：loopback | socketcan:can0 | dm:COM3 | at:COM5；"
                         "多条用逗号，可命名：can1=socketcan:can1,can2=socketcan:can2")
    ap.add_argument("--ids", default="1-16", help="仅在没给 --calib 时使用")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--realtime", action="store_true")
    ap.add_argument("--every", type=int, default=50)
    ap.add_argument("--command", default="0,0,0", help="vx,vy,yaw")
    ap.add_argument("--log", default="", help="CSV 日志路径（留空=不记录）")
    ap.add_argument("--no-soft-start", action="store_true", help="跳过 BOOT/RAMP，直接接策略")
    ap.add_argument("--imu", default="static", help="static | serial:<port>（真机必须给真实 IMU）")
    ap.add_argument("--i-know-risk", action="store_true",
                    help="真机 + --force-unverified 时必须显式加：接受未验证标定/未测项的风险")
    ap.add_argument("--i-know-tilt-disabled", action="store_true",
                    help="真机没有可用 IMU 时显式接受「倾倒保护不可用」")
    args = ap.parse_args(argv)

    _install_signal_handlers()

    try:
        bus_specs = parse_buses(args.bus)
    except ValueError as exc:
        print("[总线] --bus 解析失败：%s" % exc)
        return 2
    bus_names = [n for n, _ in bus_specs]
    loopback_only = all(s.startswith("loopback") for _, s in bus_specs)

    try:
        contract = Contract.load(args.contract)
    except (ValueError, OSError, KeyError) as exc:  # noqa: BLE001
        print("[契约] 加载/自检失败：%s" % exc)
        return 2
    try:
        vx, vy, yaw = (float(x) for x in args.command.split(","))
    except ValueError:
        print("[命令] 格式错误：--command 需要 vx,vy,yaw（例如 0,0,0）")
        return 2
    calib = None
    models = None
    bus_of = None
    ids = parse_ids(args.ids)

    # A 报告 P0-1：真机上不带 --calib 时 MotorBus 默认整机 RS03，
    # 4 台 RS02 轮会按 RS03 五量程编解码（速度 20 vs 44、转矩 60 vs 17）——直接错。
    if not loopback_only and not args.calib:
        print("[标定] 真总线必须给 --calib（混装/RS02 轮全靠它选量程）；")
        print("[标定] 想裸测单电机请用 tools/probe_*.py，不要用 run_demo。")
        return 2

    # B2-04：真机必须墙钟节拍。否则 95 帧 BOOT+RAMP 在 0.1~0.3 s 内跑完，
    # kp 从 6.25 直接阶跃到 50——软起动形同虚设。
    if not loopback_only and not args.realtime:
        print("[启动] 真机必须 --realtime（否则软起动按帧计数，几十毫秒就满 kp）")
        return 2

    # B2-01：StaticImu 永远水平，姿态保护恒不触发；真机必须显式接受这个风险。
    if args.imu.startswith("serial:"):
        from hardware import SerialImu

        imu = SerialImu(args.imu.split(":", 1)[1])
    else:
        from hardware import StaticImu

        # 第 7 轮 P0：available 必须是"这台机器真有 IMU"才算；真机 static 一律不可用。
        imu = StaticImu(available=loopback_only)
    if args.imu.startswith("serial:") and not imu.available:
        print("[IMU] SerialImu 还是占位实现（05 §5 IMU 型号未定）：拒绝使能，避免使能后首帧崩溃。")
        print("[IMU] 台架用 --imu static --i-know-tilt-disabled --i-know-risk；真机先接入真实 IMU 实现。")
        return 2
    if not loopback_only and not imu.available \
            and not args.i_know_tilt_disabled:
        print("[IMU] 真机没有可用 IMU：倾倒保护不可用（StaticImu 永远返回水平）。")
        print("[IMU] 确认接受风险后加 --i-know-tilt-disabled；或实现真实 ImuSource。")
        return 2

    if args.calib:
        from calibration import Calibration, apply_to_contract

        try:
            calib = Calibration.load(args.calib)
        except Exception as exc:  # noqa: BLE001
            print("[标定] 加载失败：%s" % exc)
            return 2
        print("[标定] " + calib.summary())
        try:
            contract = apply_to_contract(contract, calib)
            ids = calib.ids(contract.joint_order, contract.leg_joint_names)
            models = calib.motor_models(contract.joint_order, contract.leg_joint_names)
        except Exception as exc:  # noqa: BLE001
            print("[标定] 与契约对不上：%s" % exc)
            return 2

        calib_buses = calib.buses()
        if loopback_only:
            if len(bus_specs) == 1 and len(calib_buses) > 1:
                # 一条 "loopback" 自动展开成每条标定总线一个仿真总线
                bus_specs = [(b, "loopback:" + b) for b in calib_buses]
                bus_names = list(calib_buses)
                print("[总线] 标定表含 %s：展开为 %d 条 loopback 仿真总线"
                      % (calib_buses, len(bus_specs)))
            elif len(bus_specs) != len(calib_buses):
                print("[总线] --bus 给了 %d 条、标定表有 %d 条（%s）：数量必须一致"
                      % (len(bus_specs), len(calib_buses), calib_buses))
                return 2
        else:
            if len(bus_specs) != len(calib_buses):
                print("[总线] --bus 给了 %d 条、标定表有 %d 条（%s）：整机必须一条总线对应一条"
                      % (len(bus_specs), len(calib_buses), calib_buses))
                return 2
            if set(bus_names) == set(calib_buses):
                print("[总线] 按名字对应：%s"
                      % ", ".join("%s=%s" % (n, s) for n, s in bus_specs))
            else:
                print("[总线] 名字与标定表 %s 不同，按顺序对应：%s"
                      % (calib_buses, " < ".join(s for _, s in bus_specs)))
        # 每个关节挂第几条总线（契约顺序）
        bus_of_names = calib.bus_map(contract.joint_order, contract.leg_joint_names)
        if set(bus_names) == set(calib_buses):
            name_to_idx = {n: k for k, n in enumerate(bus_names)}
        else:
            name_to_idx = {n: k for k, n in enumerate(sorted(calib_buses))}
        try:
            bus_of = [name_to_idx[bn] for bn in bus_of_names]
        except KeyError as exc:
            print("[总线] 标定表总线名 %s 找不到对应的 --bus 名（%s）" % (exc, bus_names))
            return 2
        for k, n in enumerate(bus_names):
            cnt = sum(1 for b in bus_of if b == k)
            print("[总线] %s ← %d 个关节" % (n, cnt))

        blockers = calib.blockers(contract.joint_order, contract.leg_joint_names, models=models)
        if blockers:
            print("[门禁] 以下必测项尚未验证（%d 项）：" % len(blockers))
            for b in blockers:
                print("        ✗ " + b)
            if not args.force_unverified:
                print("[门禁] 已拒绝使能。确认风险后加 --force-unverified 继续（仅台架/仿真）。")
                return 3
            if not loopback_only and not args.i_know_risk:
                print("[门禁] 真机 + --force-unverified 还必须加 --i-know-risk（显式承担风险）。")
                return 3
            print("[门禁] --force-unverified：忽略以上 %d 项继续（仅台架/仿真）" % len(blockers))
        else:
            print("[门禁] 全部必测项已验证 ✓")

    print("[契约] " + contract.summary())
    print("[关节顺序] " + " ".join("%s.%s" % p for p in contract.joint_pairs()))
    if contract.action_scale_inside_graph:
        print("[缩放] 图内已乘 action_scale —— 部署端不再乘")
    if contract.normalized_inside_graph:
        print("[归一化] 图内已归一化 —— 部署端不再做")

    policy = load_policy(args.policy, contract)
    print("[策略] " + policy.describe())

    direction = zero_offset = None
    limits = None
    if calib is not None:
        direction, zero_offset = calib.joint_maps(contract.joint_order, contract.leg_joint_names)
        from rs03_frame import MODELS, Limits

        # 逐台量程：混装（12×RS03 腿 + 4×RS02 轮）时每台按型号取表；
        # 全部同型时也按型号表取（全 RS02 不能套 RS03 表），仅当 04 的 encoding 显式核对过才用它微调。
        if len(set(models)) == 1:
            if (calib.limits or {}).get("encoding_verified"):
                limits = Limits(**calib.encoding_limits())
                print("[量程] 同型 %s：用 04 limits.encoding（已核对）" % models[0])
            else:
                limits = MODELS[models[0]]
                print("[量程] 同型 %s：用型号表（04 encoding 未核对）" % models[0])
        else:
            limits = [MODELS[m] for m in models]
            print("[量程] 混装：%s" % " ".join(
                "%d:%s" % (i, models[i]) for i in range(16)))
            print("[量程] ⚠ 混装模式不使用 04 的 limits.encoding（按型号表取值）；"
                  "encoding_verified 对本机不适用")
    if contract.imu_required and not loopback_only and not imu.available:
        if not args.i_know_tilt_disabled:
            print("[IMU] 契约 imu_required=true：真机必须给 --imu serial:<port>。")
            print("[IMU] 无 IMU 台架请把 policy_contract.json 的 safety.imu_required 设 false")
            print("      （04 标定表里没有这个键，只有 imu.verified，不参与该门禁）")
            return 2
        if not args.i_know_risk:
            print("[IMU] 契约要求 IMU 却用 --i-know-tilt-disabled 覆盖：必须同时加 --i-know-risk。")
            return 2

    if len(bus_specs) > 1 and calib is None:
        print("[总线] 多条总线必须给 --calib（用它的 bus 字段决定每个关节挂哪条线）")
        return 2
    bus = MotorBus(
        [spec for _, spec in bus_specs], ids=ids, direction=direction,
        zero_offset=zero_offset, bus_of=bus_of,
        **({"limits": limits} if limits is not None else {}),
    )
    bus.open()
    if calib is not None:
        from protection import build_protection

        prot = (calib.limits or {}).get("protection", {}) or {}
        models = calib.motor_models(contract.joint_order, contract.leg_joint_names)
        try:
            torque_nm, speed_rads, timeout_ms, need = build_protection(
                prot, contract.joint_pairs(), calib.can.get("can_timeout_ms"),
                models=models,
            )
        except ValueError as exc:
            print("[电机限幅] 配置矛盾：%s" % exc)
            bus.close()
            return 4
        if not loopback_only and not timeout_ms:
            print("[电机限幅] 真机必须 can_timeout_ms>0（0x7028=0 表示电机永不自动停机）")
            bus.close()
            return 4
        n = bus.apply_protection(
            torque_nm=torque_nm,
            speed_rads=speed_rads,
            can_timeout_ms=timeout_ms,
        )
        if need and n != need:
            print("[电机限幅] ⚠ 应下发 %d 帧、实际成功 %d 帧，拒绝继续（检查总线/ID）" % (need, n))
            bus.close()
            return 4
        if n:
            print("[电机限幅] 已下发 %d 帧：力矩 %s N·m / 速度 %s rad/s / 超时 %s（掉电丢失）"
                  % (n, torque_nm, speed_rads,
                     ("%d ms" % timeout_ms) if timeout_ms else "未下发(0x7028=0)"))

    # B2-03：使能前先确认母线电压，读不到就不许上电动作
    min_v = float(contract.safety.get("min_bus_voltage", 0.0))
    if not loopback_only:
        v = bus.read_bus_voltage(timeout=0.05)
        print("[电源] 母线电压 %.1f V（停机阈值 %.1f V）" % (v, min_v))
        if v <= 0:
            print("[电源] 读不到 0x701C（检查固件/ID/参数读权限），拒绝使能")
            bus.close()
            return 6
        if min_v > 0 and v < min_v:
            print("[电源] 欠压，拒绝使能")
            bus.close()
            return 6
    logger = None
    try:
        enabled = bus.enable_all()
        print("[总线] %s | 使能 %d/16" % (", ".join(s for _, s in bus_specs), enabled))
        if enabled != 16:
            print("[总线] ⚠ 只有 %d/16 台使能（ID/接线/上电），拒绝继续" % enabled)
            return 3
        if not loopback_only:
            # 使能成功只说明 16 帧指令发出去了。没有反馈就进控制等于盲开。
            import time as _time
            deadline = _time.monotonic() + 0.5
            got = 0
            while _time.monotonic() < deadline and got < 16:
                got = sum(1 for f in bus.read().fresh if f)
                if got < 16:
                    _time.sleep(0.01)
            print("[总线] 使能后反馈 %d/16 台" % got)
            if got < 16:
                print("[总线] ⚠ 反馈不足（ID 冲突/未上电/终端电阻/波特率），拒绝继续")
                return 5

        kp_cap = contract.leg_kp * 0.2 if args.force_unverified else None
        loop = ControlLoop(
            contract, policy, bus, imu,
            soft_start=not args.no_soft_start, kp_cap=kp_cap,
        )
        if kp_cap is not None:
            print("[降刚度] --force-unverified：腿关节 kp 上限 %.1f（契约 %.1f 的 20%%）"
                  % (kp_cap, contract.leg_kp))
        loop.set_command(vx, vy, yaw)
        print("[命令] vx=%.2f vy=%.2f yaw=%.2f" % (vx, vy, yaw))
        startup = "关闭" if args.no_soft_start else "hold %.1fs + ramp %.1fs %g→1.0" % (
            loop.hold_s, loop.ramp_s, loop.kp_scale_start)
        print("[启动] 软起动 %s" % startup)

        logger = CsvLogger(args.log) if args.log else None
        guard_state = {"n": 0}

        def _voltage_guard():
            if loopback_only:
                return ""
            guard_state["n"] += 1
            if guard_state["n"] % 25:  # 每 0.5 s 一次（比安全阈值 1.5 s 快 3 倍）
                return ""
            v = bus.read_bus_voltage(sample=1, timeout=0.02)  # 母线电压是总线级量；guard 不能占满控制周期
            r = loop.last_reading
            if r is not None and v > 0:
                r.bus_voltage = v
                r.bus_voltage_steps = 0
            if v <= 0:
                return "母线电压读取失败（0x701C）"
            if min_v > 0 and v < min_v:
                return "母线欠压 %.1fV < %.1fV" % (v, min_v)
            return ""

        loop.run(args.steps, realtime=args.realtime, every=args.every, logger=logger,
                 guard=_voltage_guard)

        reading = bus.read()
        print(
            "[结束] 共 %d 步 | 腿位置样例=%s | 轮速样例=%s"
            % (
                loop.step_index,
                " ".join("%+.2f" % reading.pos[i] for i in (0, 3, 4, 7, 8, 11, 12, 15)),
                " ".join("%+.2f" % reading.vel[i] for i in (12, 13, 14, 15)),
            )
        )
        print("[状态] " + bus.stats())
        if logger is not None:
            print("[日志] " + logger.summary())
    except KeyboardInterrupt:
        print("\n[中断] 正在停止电机...")
        return 130
    finally:
        # B6-P2：finally 里再按 Ctrl+C 会让信号处理器抛 KeyboardInterrupt，
        # stop_all 可能只停一半、bus.close 被跳过 → 先屏蔽信号再停。
        for _name in ("SIGINT", "SIGTERM", "SIGBREAK"):
            _sig = getattr(signal, _name, None)
            if _sig is not None:
                try:
                    signal.signal(_sig, signal.SIG_IGN)
                except (ValueError, OSError):  # 非主线程/平台不支持
                    pass
        if logger is not None:
            logger.close()
        stopped = bus.stop_all()
        print("[停止] 已下发停止帧 %d/16" % stopped)
        bus.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
