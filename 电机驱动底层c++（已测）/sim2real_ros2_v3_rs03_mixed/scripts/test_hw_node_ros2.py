#!/usr/bin/env python3
"""ROS2 live verification script for sim2real_hw_node (12x RS03 legs + 4x RS02 wheels).

Verifies the REAL ROS2 node end-to-end via /runtime/state and /runtime/target.

Modes:
  --status                 Read-only one-shot snapshot of all 16 motors
  --watch                  Read-only live monitor (1 Hz)
  --test-joint <name>      Gently test one joint via /runtime/target (dry-run unless --yes)

Recommended safe node startup for loose bare motors on a desk (24V/6S):
  ros2 run sim2real_hw sim2real_hw_node --ros-args \
    -p dry_run:=false -p can0_name:=can0 -p can1_name:=can1 \
    -p leg_kp:=5.0 -p leg_kd:=0.8 -p leg_torque_limit_nm:=3.0 \
    -p wheel_kd:=0.5 -p wheel_torque_limit_nm:=2.0 -p safety_enabled:=false
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import List, Optional

JOINT_LABELS = [
    "fl_hip_abduction", "fl_hip_pitch", "fl_knee",
    "fr_hip_abduction", "fr_hip_pitch", "fr_knee",
    "rl_hip_abduction", "rl_hip_pitch", "rl_knee",
    "rr_hip_abduction", "rr_hip_pitch", "rr_knee",
    "fl_wheel", "fr_wheel", "rl_wheel", "rr_wheel",
]
CAN_BUS_MAP = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2]
CAN_ID_MAP = [1, 2, 3, 5, 6, 7, 1, 2, 3, 5, 6, 7, 4, 8, 4, 8]
MODEL_MAP = ["RS03"] * 12 + ["RS02"] * 4


def format_state_table(msg) -> str:
    lines = [
        f"source={msg.source} seq={msg.sequence} fresh={msg.fresh_count}/16 holdover={msg.holdover_count} stale_max={msg.stale_max}",
        f"{'Idx':>3} {'Joint':<18} {'Bus:ID':<7} {'Model':<5} {'Pos(rad)':>9} {'Vel':>8} {'Tau(Nm)':>8} {'Cnt':>7}",
        "-" * 74,
    ]
    for i in range(16):
        lines.append(
            f"{i:>3} {JOINT_LABELS[i]:<18} {CAN_BUS_MAP[i]}:{CAN_ID_MAP[i]:<5} {MODEL_MAP[i]:<5} "
            f"{msg.joint_pos[i]:>+9.4f} {msg.joint_vel[i]:>+8.3f} {msg.joint_torque[i]:>+8.3f} {msg.update_counts[i]:>7}"
        )
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify sim2real_hw_node via ROS2 topics")
    ap.add_argument("--status", action="store_true", help="Print one-shot /runtime/state snapshot")
    ap.add_argument("--watch", action="store_true", help="Continuously print /runtime/state")
    ap.add_argument("--test-joint", default="", help="Joint name to test (e.g. fl_hip_abduction, fl_wheel)")
    ap.add_argument("--yes", action="store_true", help="Actually publish moving /runtime/target")
    ap.add_argument("--amp", type=float, default=0.50, help="Leg swing amplitude rad (default 0.50, <= 1.0)")
    ap.add_argument("--vel", type=float, default=2.0, help="Wheel speed rad/s (default 2.0, <= 5.0)")
    ap.add_argument("--duration", type=float, default=3.0, help="Test duration seconds")
    ap.add_argument("--rate", type=float, default=50.0, help="Publish rate Hz")
    args = ap.parse_args()

    if not args.status and not args.watch and not args.test_joint:
        ap.print_help()
        return 2

    try:
        import rclpy
        from rclpy.node import Node
        from sim2real_interfaces.msg import RuntimeState, RuntimeTarget
    except ImportError as exc:
        print(f"[ERROR] ROS2 Python environment not sourced or sim2real_interfaces missing: {exc}", file=sys.stderr)
        return 1

    class HwTester(Node):
        def __init__(self) -> None:
            super().__init__("rs03_mixed_hw_tester")
            self.latest: Optional[RuntimeState] = None
            self.sub = self.create_subscription(RuntimeState, "runtime/state", self._on_state, 10)
            self.pub = self.create_publisher(RuntimeTarget, "runtime/target", 10)
            self.seq = 0

        def _on_state(self, msg: RuntimeState) -> None:
            self.latest = msg

        def wait_state(self, timeout_s: float = 3.0) -> Optional[RuntimeState]:
            end = time.monotonic() + timeout_s
            while time.monotonic() < end and rclpy.ok():
                rclpy.spin_once(self, timeout_sec=0.05)
                if self.latest is not None:
                    return self.latest
            return None

        def publish_target(self, target_vec: List[float], source: str = "rs03_bench_test") -> None:
            msg = RuntimeTarget()
            msg.stamp = self.get_clock().now().to_msg()
            msg.sequence = self.seq
            self.seq += 1
            msg.target = [float(x) for x in target_vec]
            msg.raw_action = [0.0] * 16
            msg.scaled_action = [0.0] * 16
            msg.command = [0.0, 0.0, 0.0]
            msg.raw_command = [0.0, 0.0, 0.0]
            msg.zero_command = False
            msg.runtime_released = True
            msg.release_alpha = 1.0
            msg.target_age_ms = 0.0
            msg.target_source = source
            self.pub.publish(msg)

    rclpy.init()
    node = HwTester()
    exit_code = 0
    try:
        st = node.wait_state(3.0)
        if st is None:
            print("[FAIL] No /runtime/state received within 3s. Is sim2real_hw_node running?")
            return 1

        if args.status:
            print(format_state_table(st))
            return 0

        if args.watch:
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=0.1)
                if node.latest is not None:
                    print("\x1b[2J\x1b[H" + format_state_table(node.latest), flush=True)
                time.sleep(0.5)
            return 0

        if args.test_joint not in JOINT_LABELS:
            print(f"[ERROR] Unknown joint '{args.test_joint}'. Valid: {', '.join(JOINT_LABELS)}")
            return 2

        idx = JOINT_LABELS.index(args.test_joint)
        is_wheel = idx >= 12
        amp = max(0.1, min(1.0, args.amp))
        vel_cmd = max(0.5, min(5.0, args.vel))
        duration = max(1.0, min(8.0, args.duration))

        start_counts = st.update_counts[idx]
        time.sleep(0.15)
        rclpy.spin_once(node, timeout_sec=0.05)
        st = node.latest
        if st is None or st.update_counts[idx] <= start_counts:
            print(
                f"[FAIL] Joint [{idx}] {args.test_joint} ({MODEL_MAP[idx]} bus={CAN_BUS_MAP[idx]} id={CAN_ID_MAP[idx]}) "
                f"is NOT receiving live feedback on /runtime/state (update_counts stuck at {start_counts})."
            )
            return 1

        hold_pos = [float(st.joint_pos[i]) for i in range(12)] + [0.0, 0.0, 0.0, 0.0]
        print(
            f"Target [{idx}] {args.test_joint} | model={MODEL_MAP[idx]} | bus={CAN_BUS_MAP[idx]} id={CAN_ID_MAP[idx]} "
            f"| start_pos={st.joint_pos[idx]:+.4f} rad | count={st.update_counts[idx]}"
        )
        if not args.yes:
            print("[DRY-RUN] Live feedback verified! Re-run with --yes to send gentle /runtime/target motion.")
            return 0

        print(
            f"Sending gentle {'wheel vel' if is_wheel else 'leg cosine swing'} for {duration:.1f}s "
            f"(other joints held at current pose)..."
        )
        start_pos = float(st.joint_pos[idx])
        c0 = int(st.update_counts[idx])
        max_dpos = 0.0
        max_vel = 0.0
        max_tau = 0.0
        period = 1.0 / max(10.0, args.rate)
        t0 = time.monotonic()
        while rclpy.ok():
            t = time.monotonic() - t0
            if t >= duration:
                break
            cmd_vec = list(hold_pos)
            if is_wheel:
                scale = 1.0
                if t < 0.5:
                    scale = t / 0.5
                elif t > duration - 0.5:
                    scale = max(0.0, (duration - t) / 0.5)
                cmd_vec[idx] = vel_cmd * scale
            else:
                s = 0.5 * (1.0 - math.cos(2.0 * math.pi * (t / duration)))
                cmd_vec[idx] = start_pos + amp * s

            node.publish_target(cmd_vec)
            rclpy.spin_once(node, timeout_sec=0.005)
            cur = node.latest
            if cur is not None:
                max_dpos = max(max_dpos, abs(float(cur.joint_pos[idx]) - start_pos))
                max_vel = max(max_vel, abs(float(cur.joint_vel[idx])))
                max_tau = max(max_tau, abs(float(cur.joint_torque[idx])))
            time.sleep(period)

        # Return to hold pose briefly
        for _ in range(10):
            node.publish_target(hold_pos, source="rs03_bench_hold")
            rclpy.spin_once(node, timeout_sec=0.005)
            time.sleep(0.02)

        final_cnt = int(node.latest.update_counts[idx]) if node.latest is not None else c0
        delta_cnt = final_cnt - c0
        ok = delta_cnt >= 10 and (max_vel >= 0.5 if is_wheel else max_dpos >= 0.15)
        print(
            f"Result: delta_frames={delta_cnt} | max|dpos|={max_dpos:.3f} rad | "
            f"max|vel|={max_vel:.2f} rad/s | max|tau|={max_tau:.2f} Nm"
        )
        print("[PASS]" if ok else "[FAIL]", f"[{idx}] {args.test_joint} ({MODEL_MAP[idx]})")
        exit_code = 0 if ok else 1
    except KeyboardInterrupt:
        print("\n[ABORT] Interrupted by Ctrl+C.")
        exit_code = 130
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
