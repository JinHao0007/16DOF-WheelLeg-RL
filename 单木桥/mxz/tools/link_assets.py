"""把机器人模型接到本项目（仓库版没有重复保存 59 MB 的 URDF）。

本工程运行时要求存在 ``assets/unified_mxz/16DOF-URDF/mujoco/
16DOF-URDF-training.xml``（共用策略接口的 ``spec.py`` 就是这么找模型的）。
仓库里模型只存了一份，在 ``站立行走转弯/mxz/16DOF-URDF``，这里用目录联接
（junction）把它接过来，不复制任何一个字节。

用法::

    python tools/link_assets.py           # 建立联接（已存在则跳到检查）
    python tools/link_assets.py --force   # 先删除再重建

成功后 ``16DOF-URDF/mujoco/16DOF-URDF-training.xml`` 可读，训练/回放都能跑。
如果找不到仓库里的模型（例如在原始开发机上），脚本会退回复制本地
``共用策略接口/assets/unified_mxz/16DOF-URDF`` 的整包。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LINK_PATH = PROJECT_ROOT / "assets" / "unified_mxz" / "16DOF-URDF"
TEST_FILE = LINK_PATH / "mujoco" / "16DOF-URDF-training.xml"


def _repo_model() -> Path | None:
    """仓库里的模型副本（本文件在 <仓库>/<障碍>/mxz/tools 下）。"""
    repo_root = PROJECT_ROOT.parents[1]
    for candidate in (
        repo_root / "站立行走转弯" / "mxz" / "16DOF-URDF",
        repo_root / "16DOF-URDF",
    ):
        if (candidate / "mujoco" / "16DOF-URDF-training.xml").is_file():
            return candidate
    return None


def _shared_model() -> Path | None:
    """原始开发机上的共用模型（不复制进仓库）。"""
    candidate = PROJECT_ROOT.parent / "共用策略接口" / "assets" / "unified_mxz" / "16DOF-URDF"
    if (candidate / "mujoco" / "16DOF-URDF-training.xml").is_file():
        return candidate
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="把 16DOF-URDF 模型接到本项目")
    parser.add_argument("--force", action="store_true", help="已存在时先删除再重建")
    args = parser.parse_args()

    if TEST_FILE.is_file() and not args.force:
        print(f"[OK] 模型已就绪: {TEST_FILE}")
        return 0

    if args.force and (LINK_PATH.is_symlink() or LINK_PATH.exists()):
        if LINK_PATH.is_symlink():
            LINK_PATH.unlink()
        else:
            shutil.rmtree(LINK_PATH)
        print(f"[--] 已删除 {LINK_PATH}")

    LINK_PATH.parent.mkdir(parents=True, exist_ok=True)

    repo_model = _repo_model()
    if repo_model is not None:
        # Windows 目录联接不需要管理员权限，也不占空间。
        result = subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(LINK_PATH), str(repo_model)],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            print(f"[!!] mklink 失败: {result.stderr.strip() or result.stdout.strip()}")
            return 1
        print(f"[OK] 已建立联接: {LINK_PATH} -> {repo_model}")
    else:
        shared = _shared_model()
        if shared is None:
            print("[!!] 找不到模型：仓库里没有 站立行走转弯/mxz/16DOF-URDF，"
                  "本机也没有 共用策略接口/assets/unified_mxz/16DOF-URDF")
            return 1
        shutil.copytree(shared, LINK_PATH)
        print(f"[OK] 已复制模型: {shared} -> {LINK_PATH}")

    if not TEST_FILE.is_file():
        print(f"[!!] 联接后仍读不到 {TEST_FILE}")
        return 1
    print(f"[OK] 模型可用: {TEST_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())