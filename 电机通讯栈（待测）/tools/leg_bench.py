"""单腿台架：3×RS03（hip/thigh/knee）+ 1×RS02 轮。

用途：只有一条腿时，在没有整机 16 关节契约的前提下，验证
  scan   —— CAN ID、型号、上电、反馈；
  read   —— 一次快照（位置/速度/力矩/温度）；
  watch  —— 被动观察（只发零力矩，电机不出力）；
  hold   —— 摆到站姿并保持（kp 斜坡 + 目标斜坡，带限幅保护）；
  step   —— 单关节阶跃，量方向/跟随/稳态误差；
  sine   —— 单关节正弦，量跟踪误差；
  wheel  —— RS02 轮空载转速跟踪；
  limits —— 打印本腿的量程表，不碰总线；
  zero   —— 写机械零位（危险，需 --yes + 手动确认）。

安全约定（与 tools/_probe_common.py 一致）：
  * kp ≤ 10、kd ≤ 5；目标以 ≤ --speed rad/s 斜坡移动；
  * 任何动作结束都先发 STOP 再关总线；Ctrl+C 也走 STOP；
  * 非 loopback 总线上的动作命令必须显式加 --i-know-risk。

回环自测（不需要真机）：
  python tools/leg_bench.py --bus loopback scan
  python tools/leg_bench.py --bus loopback hold --seconds 3
  python tools/leg_bench.py --bus loopback sine --seconds 3
  python tools/leg_bench.py --bus loopback wheel --seconds 2

真机（Windows 达妙，一条腿接 can1）：
  python tools/leg_bench.py --bus dm:COM5 --calib 04_calibration_leg.yaml scan
  python tools/leg_bench.py --bus dm:COM5 --calib 04_calibration_leg.yaml hold --seconds 5 --i-know-risk

Nano（SocketCAN HAT）：
  python3 tools/leg_bench.py --bus socketcan:can1 --calib 04_calibration_leg.yaml scan
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from typing import Dict, List, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _probe_common import (  # noqa: E402
    MAX_KP,
    MAX_KD,
    Bench,
    fmt_fb,
    install_stop_handler,
    open_bench,
)
from rs03_frame import RS02, RS03, Limits  # noqa: E402

try:  # Windows 控制台统一 UTF-8
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

DEFAULT_JOINTS = ["fl_hip_abduction", "fl_hip_pitch", "fl_knee", "fl_wheel"]
DEFAULT_IDS = [1, 2, 3, 4]
DEFAULT_MODELS = ["rs-03", "rs-03", "rs-03", "rs-02"]
STANCE = {"hip": 0.0, "thigh": 0.698132, "calf": -1.082104, "wheel": 0.0}
LEG_CMD = {"scan", "read", "watch", "hold", "step", "sine", "wheel", "zero"}


class LegMotor:
    def __init__(
        self,
        joint: str,
        motor_id: int,
        model: str,
        direction: int,
        zero_offset: float,
        is_wheel: bool,
    ) -> None:
        self.joint = joint
        self.id = motor_id
        self.model = model
        self.dir = 1 if direction >= 0 else -1
        self.zero = zero_offset
        self.is_wheel = is_wheel
        self.limits: Limits = RS02 if "02" in model.lower() else RS03

    # 约定：joint = dir * (raw - zero)  →  raw = zero + dir * joint
    def raw_from_joint(self, joint: float) -> float:
        return self.zero + self.dir * joint

    def joint_from_raw(self, raw: float) -> float:
        return self.dir * (raw - self.zero)

    def kind(self) -> str:
        name = self.joint.lower()
        if "wheel" in name:
            return "wheel"
        if "knee" in name or "calf" in name:
            return "calf"
        if "pitch" in name or "thigh" in name:
            return "thigh"
        return "hip"

    def stance(self) -> float:
        base = STANCE[self.kind()]
        # 后腿镜像（RL/RR 的 thigh/calf 符号相反）
        if self.joint.startswith(("rl_", "rr_")) and self.kind() in ("thigh", "calf"):
            base = -base
        return base


def split(text: str) -> List[str]:
    return [p.strip() for p in text.replace(" ", "").split(",") if p.strip()]


def parse_dirs(text: str) -> List[int]:
    return [int(p) for p in split(text)]


def parse_floats(text: str) -> List[float]:
    return [float(p) for p in split(text)]


def load_calib(path: str) -> List[LegMotor]:
    import yaml  # 局部 import：limits 命令不需要它

    with open(path, "r", encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    rows = (doc or {}).get("motors") or []
    if not rows:
        raise SystemExit("标定表里没有 motors: 段：%s" % path)
    motors: List[LegMotor] = []
    for r in rows:
        motors.append(
            LegMotor(
                joint=str(r["joint"]),
                motor_id=int(r["id"]),
                model=str(r.get("model", "rs-03")),
                direction=int(r.get("dir", 1)),
                zero_offset=float(r.get("zero_offset") or 0.0),
                is_wheel=bool(r.get("is_wheel", False)),
            )
        )
    return motors


def build_motors(args: argparse.Namespace) -> List[LegMotor]:
    if args.calib:
        motors = load_calib(args.calib)
        if len(motors) != 4:
            print("[警告] 标定表有 %d 台电机，单腿台架按 4 台设计" % len(motors))
        return motors
    ids = split(args.ids)
    joints = split(args.joints)
    models = split(args.models)
    dirs = parse_dirs(args.dirs)
    zeros = parse_floats(args.zeros)
    if not (len(ids) == len(joints) == len(models) == len(dirs) == len(zeros)):
        raise SystemExit("--ids/--joints/--models/--dirs/--zeros 长度必须一致")
    return [
        LegMotor(
            joint=joints[i],
            motor_id=int(ids[i]),
            model=models[i],
            direction=dirs[i],
            zero_offset=zeros[i],
            is_wheel="wheel" in joints[i].lower(),
        )
        for i in range(len(ids))
    ]


# ----------------------------------------------------------------- 打印
def header(title: str) -> None:
    print("")
    print("=" * 72)
    print(title)
    print("=" * 72)


def print_table(motors: List[LegMotor], bench: Bench) -> None:
    print("%-3s %-20s %-6s %-6s %-9s %s" % ("ID", "关节", "型号", "方向", "零位", "反馈"))
    for m in motors:
        fb = bench.last(m.id)
        print(
            "%-3d %-20s %-6s %+d    %8.4f  %s"
            % (m.id, m.joint, m.model, m.dir, m.zero, fmt_fb(fb))
        )


def ensure_feedback(motors: List[LegMotor], bench: Bench, timeout_ms: int = 300) -> bool:
    ok = True
    for m in motors:
        if bench.last(m.id) is None:
            bench.wait_feedback(m.id, timeout_ms=timeout_ms, kp=0.0, kd=0.0)
        if bench.last(m.id) is None:
            print("[✗] id=%d %s 无反馈" % (m.id, m.joint))
            ok = False
    return ok


def current_joints(motors: List[LegMotor], bench: Bench) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for m in motors:
        fb = bench.last(m.id)
        out[m.id] = m.joint_from_raw(fb.pos) if fb is not None else 0.0
    return out


# ----------------------------------------------------------------- 控制
def tick(
    bench: Bench,
    motors: List[LegMotor],
    targets_raw: Dict[int, float],
    kp: Dict[int, float],
    kd: Dict[int, float],
    seconds: float,
    on_tick=None,
) -> float:
    """100 Hz 发 MIT，返回实际持续时间。"""
    dt = 0.01
    end = time.monotonic() + max(0.0, seconds)
    t0 = time.monotonic()
    while time.monotonic() < end:
        for m in motors:
            bench.mit(m.id, targets_raw[m.id], kp=kp[m.id], kd=kd[m.id])
        if on_tick is not None:
            on_tick(time.monotonic() - t0)
        bench.pump(dt)
        time.sleep(max(0.0, dt - 0.002))
    return time.monotonic() - t0


def ramp_to(
    bench: Bench,
    motors: List[LegMotor],
    final_raw: Dict[int, float],
    kp_final: Dict[int, float],
    kd: Dict[int, float],
    speed: float,
    ramp_s: float,
) -> None:
    """kp 从 0 升到目标，同时目标位置以 speed rad/s 从当前位置走到 final。"""
    start_raw: Dict[int, float] = {}
    for m in motors:
        fb = bench.last(m.id)
        start_raw[m.id] = fb.pos if fb is not None else final_raw[m.id]
    dist = max((abs(final_raw[m.id] - start_raw[m.id]) for m in motors), default=0.0)
    move_s = dist / max(speed, 0.01)
    total = max(ramp_s, move_s, 0.05)
    print(
        "[..] 移动：最大 %.3f rad，速度 %.2f rad/s，预计 %.1f s，kp 上限 %.1f"
        % (dist, speed, total, max(kp_final.values()) if kp_final else 0.0)
    )
    t0 = time.monotonic()
    while True:
        alpha = min(1.0, (time.monotonic() - t0) / total)
        targets: Dict[int, float] = {}
        for m in motors:
            # 缓动：前半段更慢，避免机械冲击
            blend = alpha * alpha * (3.0 - 2.0 * alpha)
            targets[m.id] = start_raw[m.id] + (final_raw[m.id] - start_raw[m.id]) * blend
        kp = {m.id: kp_final[m.id] * alpha for m in motors}
        for m in motors:
            bench.mit(m.id, targets[m.id], kp=kp[m.id], kd=kd[m.id])
        bench.pump(0.01)
        time.sleep(0.008)
        if alpha >= 1.0:
            break


def stop_all(bench: Bench, motors: List[LegMotor]) -> None:
    for m in motors:
        bench.stop(m.id)
    bench.pump(0.15)


# ----------------------------------------------------------------- 命令
def cmd_scan(bench: Bench, motors: List[LegMotor]) -> int:
    header("scan：逐台确认 ID / 反馈")
    print("总线：%s" % bench.bus)
    alive = 0
    for m in motors:
        bench.mit(m.id, 0.0, kp=0.0, kd=0.0)
        fb = bench.wait_feedback(m.id, timeout_ms=250, kp=0.0, kd=0.0)
        if fb is None:
            print("[✗] id=%d %-20s 无应答" % (m.id, m.joint))
        else:
            alive += 1
            print(
                "[✓] id=%d %-20s pos=%+.4f rad vel=%+.3f tau=%+.2f T=%.0f°C"
                % (m.id, m.joint, fb.pos, fb.vel, fb.torque, fb.temperature)
            )
    print("")
    print("结果：%d/%d 台有应答" % (alive, len(motors)))
    if alive and alive < len(motors):
        print("提示：缺的那台检查 daisy-chain 供电/ID/终端电阻；同一总线 ID 不能重复。")
    return 0 if alive == len(motors) else 4


def cmd_read(bench: Bench, motors: List[LegMotor]) -> int:
    header("read：一次快照")
    ok = ensure_feedback(motors, bench)
    print_table(motors, bench)
    return 0 if ok else 4


def cmd_watch(bench: Bench, motors: List[LegMotor], seconds: float) -> int:
    header("watch：%.1f s 被动观察（零力矩，不会出力）" % seconds)
    if not ensure_feedback(motors, bench):
        return 4
    end = time.monotonic() + seconds
    t0 = time.monotonic()
    while time.monotonic() < end:
        for m in motors:
            bench.mit(m.id, 0.0, kp=0.0, kd=0.0)
        bench.pump(0.1)
        print(
            "t=%4.1fs  "
            % (time.monotonic() - t0)
            + "  ".join(
                "id%d pos%+.3f tau%+5.1f" % (m.id, bench.last(m.id).pos if bench.last(m.id) else 0.0,
                                             bench.last(m.id).torque if bench.last(m.id) else 0.0)
                for m in motors
            )
        )
    return 0


def cmd_hold(bench: Bench, motors: List[LegMotor], args: argparse.Namespace) -> int:
    header("hold：摆到站姿并保持")
    if not ensure_feedback(motors, bench):
        return 4
    if args.pose == "current":
        targets = current_joints(motors, bench)
        print("[..] pose=current：保持当前关节角")
    else:
        targets = {m.id: m.stance() for m in motors}
    for m in motors:
        print("    %-20s target %+.4f rad (raw %+.4f)" % (m.joint, targets[m.id], m.raw_from_joint(targets[m.id])))

    for m in motors:
        bench.enable(m.id)
    time.sleep(0.05)
    final_raw = {m.id: m.raw_from_joint(targets[m.id]) for m in motors}
    kp_final = {m.id: (0.0 if m.is_wheel else args.kp) for m in motors}
    kd = {m.id: (args.wheel_kd if m.is_wheel else args.kd) for m in motors}
    try:
        ramp_to(bench, motors, final_raw, kp_final, kd, args.speed, args.ramp)
        t0 = time.monotonic()
        max_err = {m.id: 0.0 for m in motors}
        while time.monotonic() - t0 < args.seconds:
            for m in motors:
                bench.mit(m.id, final_raw[m.id], kp=kp_final[m.id], kd=kd[m.id])
            bench.pump(0.01)
            if time.monotonic() - t0 > args.ramp:
                for m in motors:
                    fb = bench.last(m.id)
                    if fb is not None:
                        max_err[m.id] = max(max_err[m.id], abs(m.joint_from_raw(fb.pos) - targets[m.id]))
            time.sleep(0.008)
    finally:
        stop_all(bench, motors)

    print("")
    print("%-3s %-20s %+9s %+9s %9s %8s" % ("ID", "关节", "目标", "实际", "最大瞬态", "温度"))
    bad = 0
    for m in motors:
        fb = bench.last(m.id)
        actual = m.joint_from_raw(fb.pos) if fb else float("nan")
        err = actual - targets[m.id]
        if abs(err) > args.tol:
            bad += 1
        print(
            "%-3d %-20s %+9.3f %+9.3f %9.3f %7.0f°C"
            % (m.id, m.joint, targets[m.id], actual, max_err[m.id], fb.temperature if fb else 0.0)
        )
    print("")
    print("判据：终值误差 |实际-目标| ≤ %.3f rad（最大瞬态只记录、不判）；超差 %d 台" % (args.tol, bad))
    return 0 if bad == 0 else 5


def cmd_step(bench: Bench, motors: List[LegMotor], args: argparse.Namespace) -> int:
    header("step：单关节阶跃 %+.3f rad" % args.amp)
    if not ensure_feedback(motors, bench):
        return 4
    selected = [m for m in motors if not m.is_wheel and (not args.joints or m.joint in split(args.joints))]
    if not selected:
        print("[!] 没有可选的腿关节")
        return 2
    base = current_joints(motors, bench)
    for m in motors:
        bench.enable(m.id)
    time.sleep(0.05)
    try:
        hold_raw = {m.id: m.raw_from_joint(base[m.id]) for m in motors}
        kp = {m.id: (0.0 if m.is_wheel else args.kp) for m in motors}
        kd = {m.id: (args.wheel_kd if m.is_wheel else args.kd) for m in motors}
        ramp_to(bench, motors, hold_raw, kp, kd, args.speed, args.ramp)
        tick(bench, motors, hold_raw, kp, kd, 0.3)
        # 阶跃：目标一次给到位，记录 0.6 s 内的响应
        steps = {m.id: base[m.id] + args.amp for m in selected}
        target_raw = {m.id: m.raw_from_joint(steps.get(m.id, base[m.id])) for m in motors}
        t0 = time.monotonic()
        peak = {m.id: base[m.id] for m in selected}
        while time.monotonic() - t0 < 0.8:
            for m in motors:
                bench.mit(m.id, target_raw[m.id], kp=kp[m.id], kd=kd[m.id])
            bench.pump(0.01)
            for m in selected:
                fb = bench.last(m.id)
                if fb is not None:
                    peak[m.id] = max(peak[m.id], m.joint_from_raw(fb.pos))
            time.sleep(0.008)
    finally:
        stop_all(bench, motors)

    print("")
    print("%-3s %-20s %+8s %+8s %+8s %9s" % ("ID", "关节", "起点", "目标", "终点", "稳态误差"))
    bad = 0
    for m in selected:
        fb = bench.last(m.id)
        end = m.joint_from_raw(fb.pos) if fb else float("nan")
        err = end - steps[m.id]
        if abs(err) > args.tol:
            bad += 1
        print(
            "%-3d %-20s %+8.3f %+8.3f %+8.3f %9.3f"
            % (m.id, m.joint, base[m.id], steps[m.id], end, err)
        )
    print("")
    print("判据：方向一致（终点朝目标走）、|稳态误差| ≤ %.3f rad；超差 %d 台" % (args.tol, bad))
    return 0 if bad == 0 else 5


def cmd_sine(bench: Bench, motors: List[LegMotor], args: argparse.Namespace) -> int:
    header("sine：单关节正弦 amp=%.3f rad freq=%.2f Hz" % (args.amp, args.freq))
    if not ensure_feedback(motors, bench):
        return 4
    selected = [m for m in motors if not m.is_wheel and (not args.joints or m.joint in split(args.joints))]
    if not selected:
        print("[!] 没有可选的腿关节")
        return 2
    base = current_joints(motors, bench)
    for m in motors:
        bench.enable(m.id)
    time.sleep(0.05)
    kp = {m.id: (0.0 if m.is_wheel else args.kp) for m in motors}
    kd = {m.id: (args.wheel_kd if m.is_wheel else args.kd) for m in motors}
    hold_raw = {m.id: m.raw_from_joint(base[m.id]) for m in motors}
    try:
        ramp_to(bench, motors, hold_raw, kp, kd, args.speed, args.ramp)
        errs: Dict[int, List[float]] = {m.id: [] for m in selected}
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.seconds:
            t = time.monotonic() - t0
            targets: Dict[int, float] = {}
            for m in selected:
                targets[m.id] = base[m.id] + args.amp * math.sin(2.0 * math.pi * args.freq * t)
            for m in motors:
                bench.mit(m.id, m.raw_from_joint(targets.get(m.id, base[m.id])), kp=kp[m.id], kd=kd[m.id])
            bench.pump(0.01)
            for m in selected:
                fb = bench.last(m.id)
                if fb is not None:
                    errs[m.id].append(m.joint_from_raw(fb.pos) - targets[m.id])
            time.sleep(0.008)
    finally:
        stop_all(bench, motors)

    print("")
    print("%-3s %-20s %10s %10s %8s" % ("ID", "关节", "RMS误差", "最大误差", "样本数"))
    bad = 0
    for m in selected:
        e = errs[m.id]
        if not e:
            continue
        rms = math.sqrt(sum(x * x for x in e) / len(e))
        peak = max(abs(x) for x in e)
        if rms > args.tol:
            bad += 1
        print("%-3d %-20s %10.4f %10.4f %8d" % (m.id, m.joint, rms, peak, len(e)))
    print("")
    print("判据：RMS 跟踪误差 ≤ %.3f rad；超差 %d 台" % (args.tol, bad))
    return 0 if bad == 0 else 5


def cmd_wheel(bench: Bench, motors: List[LegMotor], args: argparse.Namespace) -> int:
    wheel = [m for m in motors if m.is_wheel]
    if not wheel:
        print("[!] 标定表里没有 is_wheel: true 的电机")
        return 2
    m = wheel[0]
    header("wheel：id=%d RS02 空载转速 %.2f rad/s，%.1f s" % (m.id, args.vel, args.seconds))
    if not ensure_feedback([m], bench):
        return 4
    for mm in motors:
        bench.enable(mm.id)
    time.sleep(0.05)
    try:
        # 其余关节零力矩，轮子用 kd 速度闭环
        t0 = time.monotonic()
        errs: List[float] = []
        next_print = 0.0
        while time.monotonic() - t0 < args.seconds:
            for mm in motors:
                if mm.id == m.id:
                    bench.mit(m.id, 0.0, kp=0.0, kd=args.wheel_kd, vel=args.vel)
                else:
                    bench.mit(mm.id, 0.0, kp=0.0, kd=0.0)
            bench.pump(0.01)
            fb = bench.last(m.id)
            if fb is not None:
                errs.append(fb.vel - args.vel)
                t = time.monotonic() - t0
                if t >= next_print:
                    print("t=%4.2fs  vel=%+.2f rad/s  tau=%+.2f  T=%.0f°C" % (
                        t, fb.vel, fb.torque, fb.temperature))
                    next_print = t + 0.25
            time.sleep(0.02)
    finally:
        stop_all(bench, motors)
    # 稳态取后 1/3
    tail = errs[len(errs) * 2 // 3:] or [float("nan")]
    mean = sum(tail) / len(tail)
    print("")
    print("平均速度误差（后 1/3）：%+.2f rad/s；判据 |误差| ≤ %.2f rad/s（空载、kd=%.1f）"
          % (mean, args.wheel_tol, args.wheel_kd))
    print("提示：kd 速度闭环有静差（摩擦/阻尼越大差越多）；要更准就加 kd 或改用真实速度环。")
    return 0 if abs(mean) <= args.wheel_tol else 5


def cmd_limits(motors: List[LegMotor]) -> int:
    header("limits：本腿 MIT 五量程（只读，不碰总线）")
    print("%-3s %-20s %-6s %8s %8s %8s %8s %8s" % ("ID", "关节", "型号", "pos", "vel", "tau", "kp", "kd"))
    for m in motors:
        L = m.limits
        print("%-3d %-20s %-6s %8.2f %8.2f %8.2f %8.0f %8.1f" % (
            m.id, m.joint, m.model, L.pos, L.vel, L.torque, L.kp, L.kd))
    print("")
    print("提示：编码量程错一项整台电机行为就错；RS02 轮的 torque 编码是 17 N·m，")
    print("      保护值在 04 的 limits.protection（轮 15 N·m、腿 20 N·m），两者不是一回事。")
    return 0


def cmd_zero(bench: Bench, motors: List[LegMotor], args: argparse.Namespace) -> int:
    header("zero：写机械零位（不可逆，当前位置将变成 0）")
    targets = [m for m in motors if not args.joints or m.joint in split(args.joints)]
    if not targets:
        print("[!] --joints 没匹配到任何电机")
        return 2
    for m in targets:
        print("    id=%d %s  当前 raw=%s" % (m.id, m.joint, fmt_fb(bench.last(m.id))))
    if not args.yes:
        print("[!] 需要 --yes 才会写零位；建议先 read 确认位置，再把腿摆到机械零位姿态。")
        return 2
    answer = input("确认把这 %d 台的当前位置写为机械零位？输入 ZERO 继续：" % len(targets))
    if answer.strip() != "ZERO":
        print("已取消。")
        return 2
    for m in targets:
        bench.set_zero(m.id)
        print("[✓] id=%d %s 已写零位（重新上电后生效）" % (m.id, m.joint))
        time.sleep(0.1)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="单腿台架：3×RS03 + 1×RS02")
    ap.add_argument("--bus", default="loopback",
                    help="总线：loopback / dm:COM5 / at:COM5@921600 / socketcan:can1")
    ap.add_argument("--calib", default=None,
                    help="单腿标定表，默认 04_calibration_leg.yaml（存在时）")
    ap.add_argument("--ids", default=",".join(str(i) for i in DEFAULT_IDS))
    ap.add_argument("--joints", default=",".join(DEFAULT_JOINTS),
                    help="不读标定表时的关节名；step/sine/zero 也用它选子集")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--dirs", default="+1,+1,+1,+1")
    ap.add_argument("--zeros", default="0,0,0,0")
    ap.add_argument("--pose", default="stance", choices=["stance", "current"])
    ap.add_argument("--kp", type=float, default=8.0)
    ap.add_argument("--kd", type=float, default=1.5)
    ap.add_argument("--wheel-kd", type=float, default=2.0)
    ap.add_argument("--ramp", type=float, default=1.0)
    ap.add_argument("--speed", type=float, default=0.3, help="目标移动速度 rad/s")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--amp", type=float, default=0.1)
    ap.add_argument("--freq", type=float, default=0.2, help="正弦频率 Hz；先 0.2，稳定后再加")
    ap.add_argument("--vel", type=float, default=3.0, help="wheel 目标速度 rad/s")
    ap.add_argument("--tol", type=float, default=0.06, help="保持/阶跃/正弦误差判据 rad")
    ap.add_argument("--wheel-tol", type=float, default=0.5, help="轮子稳态速度误差判据 rad/s")
    ap.add_argument("--i-know-risk", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("command", choices=["scan", "read", "watch", "hold", "step", "sine", "wheel", "zero", "limits"])
    args = ap.parse_args(argv)

    if args.kp > MAX_KP:
        print("[!] --kp %.1f 超过台架保护上限 %.1f，按 %.1f 执行" % (args.kp, MAX_KP, MAX_KP))
        args.kp = MAX_KP
    if args.kd > MAX_KD:
        print("[!] --kd %.1f 超过台架保护上限 %.1f，按 %.1f 执行" % (args.kd, MAX_KD, MAX_KD))
        args.kd = MAX_KD

    if not args.calib:
        default = os.path.join(ROOT, "04_calibration_leg.yaml")
        if os.path.exists(default):
            args.calib = default

    motors = build_motors(args)
    limits_by_id = {m.id: m.limits for m in motors}

    if args.command == "limits":
        return cmd_limits(motors)

    is_loopback = args.bus.startswith("loopback")
    if args.command in LEG_CMD and not is_loopback and not args.i_know_risk:
        print(
            "[拒绝] 非 loopback 总线上的动作命令会驱动真机：\n"
            "       先 scan/read/watch 确认，再显式加 --i-know-risk。\n"
            "       例：python tools/leg_bench.py --bus %s --calib %s scan"
            % (args.bus, args.calib or "04_calibration_leg.yaml")
        )
        return 2

    print("总线：%s" % args.bus)
    print("电机：%s" % ", ".join("%s(id%d,%s,dir%+d)" % (m.joint, m.id, m.model, m.dir) for m in motors))
    fake_ids = [m.id for m in motors] if is_loopback else None
    bench = open_bench(
        args.bus,
        fake_ids=fake_ids,
        limits_by_id=limits_by_id,
        start_pump=False,       # 本脚本自己按 100 Hz pump
    )
    install_stop_handler(bench, [m.id for m in motors])

    try:
        if args.command == "scan":
            return cmd_scan(bench, motors)
        if args.command == "read":
            return cmd_read(bench, motors)
        if args.command == "watch":
            return cmd_watch(bench, motors, args.seconds)
        if args.command == "hold":
            return cmd_hold(bench, motors, args)
        if args.command == "step":
            return cmd_step(bench, motors, args)
        if args.command == "sine":
            return cmd_sine(bench, motors, args)
        if args.command == "wheel":
            return cmd_wheel(bench, motors, args)
        if args.command == "zero":
            return cmd_zero(bench, motors, args)
        return 2
    except KeyboardInterrupt:
        print("\n[!] Ctrl+C：已发 STOP，退出。")
        return 130
    finally:
        stop_all(bench, motors)
        bench.close()


if __name__ == "__main__":
    raise SystemExit(main())
