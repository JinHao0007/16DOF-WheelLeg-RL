"""训练实体配置。

本项目直接复用公共接口的 MXZ 机型定义；公共接口的 ``apply_unified_actions``
内部也会再调 ``apply_training_zero`` 把实体换成同一份配置，这里转发是为了让
冒烟脚本 / 老工具读到的一致。
"""

from __future__ import annotations

from wheelleg_unified.mxz.robot_cfg import get_robot_cfg  # noqa: F401