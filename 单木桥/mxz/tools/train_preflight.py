"""训练前门禁：一键跑完所有静态/动态检查，日志落盘。

    python tools/train_preflight.py            # 全量（含 1 次 PPO smoke）
    python tools/train_preflight.py --quick    # 跳过 PPO smoke（最快）

每项检查都直接在子进程里跑；任何一项非 0 退出则整体失败。
日志：logs/preflight/preflight_<timestamp>.log
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Windows 控制台默认 GBK，子进程/本进程统一 UTF-8，避免中文日志把门禁自己搞崩。
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="跳过 1 次 PPO smoke")
    args = ap.parse_args()

    checks = [
        ("观测维度", "tools/check_obs_dims.py"),
        ("地形规则(3 m x 0.4 m x 2~10 cm)", "tools/check_beam_terrain.py"),
        ("参考站姿站上桥面", "tools/check_stand_on_beam.py"),
        ("执行器标定", "tools/check_actuators.py"),
        ("训练配置", "tools/check_training_config.py"),
        ("env 构建 smoke", "tools/smoke_build_env.py"),
    ]
    if not args.quick:
        checks.append(("PPO 1 迭代 smoke", "tools/smoke_train_ppo.py"))

    log_dir = ROOT / "logs" / "preflight"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"preflight_{stamp}.log"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    # 注意：不要给子进程设 PYTHONUTF8=1。实测它会让 mujoco_warp 在
    # smoke_build_env 里以 0xC0000005 访问冲突崩溃；PYTHONIOENCODING 足够。
    env.pop("PYTHONUTF8", None)
    env.setdefault("BEAM_STAGE", "flat")

    lines: list[str] = []
    failed: list[str] = []

    def emit(text: str) -> None:
        print(text, flush=True)
        lines.append(text)

    emit(f"preflight {stamp}  cwd={ROOT}  python={sys.executable}")
    emit(f"BEAM_STAGE={env.get('BEAM_STAGE')}")
    emit("")

    for idx, (title, script) in enumerate(checks, start=1):
        emit(f"===== {title}: {script} =====")
        # 子进程输出直接落文件，不走 PIPE：mujoco_warp 的 CPU 清理在 PIPE 下
        # 偶发 0xC0000005 访问冲突（重定向到文件则稳定）。
        out_path = log_dir / f"{stamp}_{idx:02d}_{Path(script).stem}.out"
        try:
            with out_path.open("w", encoding="utf-8", errors="replace") as fh:
                proc = subprocess.run(
                    [sys.executable, script],
                    cwd=ROOT,
                    env=env,
                    stdout=fh,
                    stderr=subprocess.STDOUT,
                    timeout=1800,
                )
            out = out_path.read_text(encoding="utf-8", errors="replace")
            emit(out.rstrip())
            ok = proc.returncode == 0
            emit(f"----- exit={proc.returncode} {'PASS' if ok else 'FAIL'} -----\n")
            if not ok:
                failed.append(f"{title} ({script}) exit={proc.returncode} (see {out_path.name})")
        except subprocess.TimeoutExpired as exc:
            emit(f"TIMEOUT after {exc.timeout}s\n")
            failed.append(f"{title} ({script}) timeout")

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nlog: {log_path}")
    if failed:
        print("PREFLIGHT FAILED:")
        for item in failed:
            print(f"  - {item}")
        raise SystemExit(1)
    print("PREFLIGHT PASS: 训练前准备全部通过")


if __name__ == "__main__":
    main()