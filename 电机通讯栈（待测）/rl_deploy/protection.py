"""电机侧限幅参数的归一化（可单测的纯函数）。

混装时：腿用 `torque_nm`、轮用 `wheel_torque_nm`；轮边界按契约关节名判定，
不依赖动作顺序里的 "12" 魔数。任何配置矛盾都在这里抛错，不让它半途生效。

B2-07/08：所有数值必须有限且 > 0；逐台列表也要按型号核对额定值
（RS02 轮 17 N·m，RS03 腿 60 N·m）——"逐台微调"不能成为绕过量程的后门。
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple, Union

Number = Union[int, float]
NumberList = Union[Number, Sequence[Number], None]

# 型号额定峰值力矩（N·m），与 can_io/python/rs03_frame.py 的 MODELS 一致
_MODEL_TORQUE_CAP = {"rs-03": 60.0, "rs-02": 17.0}


def _positive(v, what: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ValueError("%s=%r 不是数字" % (what, v))
    if not math.isfinite(x) or x <= 0.0:
        raise ValueError("%s=%r 非法：必须有限且 > 0（0/负值会让电机软脚）" % (what, v))
    return x


def build_protection(
    protection: dict,
    joint_pairs: Iterable[Tuple[str, str]],
    can_timeout_ms: Optional[Number],
    models: Optional[Sequence[str]] = None,
) -> Tuple[Optional[Union[Number, List[Number]]], Optional[Number], Optional[Number], int]:
    """返回 (torque, speed, timeout, need_frames)。

    protection 里允许三种形态：
      - torque_nm 标量 + wheel_torque_nm → 自动组 16 元素列表；
      - torque_nm 已是 16 元素列表 → 原样返回（忽略 wheel_torque_nm）；
      - 都没有 → 不下发力矩限幅。
    出错抛 ValueError（由调用方转成"拒绝继续"）。
    """
    protection = protection or {}
    torque = protection.get("torque_nm")
    wheel = protection.get("wheel_torque_nm")
    speed = protection.get("speed_rads")

    wheel_flags = [jn == "wheel" for _, jn in joint_pairs]
    if len(wheel_flags) != 16:
        raise ValueError("joint_pairs 必须 16 个，收到 %d" % len(wheel_flags))

    if wheel is not None:
        wheel = _positive(wheel, "wheel_torque_nm")
        if isinstance(torque, (list, tuple)):
            # 已逐台给出，不能再叠 wheel 规则
            torque = list(torque)
        elif torque is None:
            raise ValueError("只填了 wheel_torque_nm、没有 torque_nm；请两个都填")
        else:
            torque = [
                float(wheel) if wheel_flags[i] else _positive(torque, "torque_nm")
                for i in range(16)
            ]
    elif isinstance(torque, (list, tuple)):
        torque = list(torque)

    if isinstance(torque, (list, tuple)):
        if len(torque) != 16:
            raise ValueError("逐台力矩列表必须 16 个值，收到 %d 个" % len(torque))
        if any(v is None for v in torque):
            raise ValueError("逐台力矩列表里有 None；要么全部给值，要么整机用标量")
        torque = [_positive(v, "torque_nm[%d]" % i) for i, v in enumerate(torque)]
        if models is not None:
            if len(models) != 16:
                raise ValueError("models 必须 16 个，收到 %d 个" % len(models))
            for i, m in enumerate(models):
                cap = _MODEL_TORQUE_CAP.get(str(m))
                if cap is None:
                    raise ValueError("第 %d 台型号 %r 未知" % (i, m))
                if torque[i] > cap:
                    raise ValueError(
                        "第 %d 台 %s 力矩 %.1f 超过额定 %.0f N·m"
                        % (i, m, torque[i], cap)
                    )

    if speed is not None:
        speed = _positive(speed, "speed_rads")
    if can_timeout_ms is not None:
        # 0x7028 = 0 表示"禁用超时"：台架/loopback 合法，真机由 run_demo 单独拦截。
        try:
            tv = float(can_timeout_ms)
        except (TypeError, ValueError):
            raise ValueError("can_timeout_ms=%r 不是数字" % (can_timeout_ms,))
        if not math.isfinite(tv) or tv < 0:
            raise ValueError("can_timeout_ms=%r 非法：必须 >= 0（0=禁用）" % (can_timeout_ms,))
        can_timeout_ms = None if tv == 0 else tv

    need = 16 * sum(1 for v in (torque, speed, can_timeout_ms) if v is not None)
    return torque, speed, can_timeout_ms, need
