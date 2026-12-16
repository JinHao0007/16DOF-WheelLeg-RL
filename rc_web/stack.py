"""定位「电机通讯栈（待测）」目录，并把它的模块路径加进来（只读调用，不改它）。

网页端（rc_web）和电机通讯栈是两个并列的文件夹：

    仓库根/
      ├── 电机通讯栈（待测）/    ← 仓库一的电机通讯代码 + 标定表 + 契约
      └── rc_web/               ← 网页端（本目录），只调用上面，不改上面的代码

查找顺序（先找到含 rl_deploy 和 can_io/python 的目录为准）：
  1. 调用方显式给的路径（config.yaml 的 robot.stack_dir）
  2. 环境变量 RC_MOTOR_STACK
  3. 和 rc_web 并列的「电机通讯栈（待测）」（仓库里的原始目录名）
  4. 和 rc_web 并列的 rc_motor_stack（nano 上的部署名）
  5. rc_web 的上一级（兼容把网页端放进栈里的旧布局）
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)

STACK_DIR_CANDIDATES = (
    "电机通讯栈（待测）",
    "rc_motor_stack",
)


def find_stack_dir(explicit: str = "") -> str:
    """返回电机通讯栈目录的绝对路径；找不到就抛 RuntimeError（带试过的路径）。"""
    cands = []
    if explicit:
        cands.append(str(explicit))
    env = os.environ.get("RC_MOTOR_STACK", "").strip()
    if env:
        cands.append(env)
    for name in STACK_DIR_CANDIDATES:
        cands.append(os.path.join(_PARENT, name))
    cands.append(_PARENT)

    tried = []
    for c in cands:
        p = os.path.abspath(os.path.expanduser(os.path.expandvars(c)))
        if p in tried:
            continue
        tried.append(p)
        if (os.path.isdir(os.path.join(p, "rl_deploy"))
                and os.path.isdir(os.path.join(p, "can_io", "python"))):
            return p
    raise RuntimeError(
        "找不到电机通讯栈目录（里面要有 rl_deploy 和 can_io/python）。"
        "试过：%s。请在 config.yaml 的 robot.stack_dir 里写栈目录路径，"
        "或设置环境变量 RC_MOTOR_STACK。" % "；".join(tried)
    )


def add_to_syspath(stack_dir: str) -> None:
    """把栈里的 rl_deploy 和 can_io/python 加到 sys.path（只读引用模块）。"""
    for rel in (("rl_deploy",), ("can_io", "python")):
        p = os.path.join(stack_dir, *rel)
        if p not in sys.path:
            sys.path.insert(0, p)


def resolve_path(stack_dir: str, path: str) -> str:
    """把 config 里的相对路径按栈目录解析；绝对路径原样返回。"""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(stack_dir, path))