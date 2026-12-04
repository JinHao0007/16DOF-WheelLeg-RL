"""打印当前机器人在标称站姿下的几何/接触事实，用来核对常量和地形宽度。

用法（在项目根目录）：
    set PYTHONPATH=<项目>\src
    <venv>\python.exe tools\\inspect_model.py

它回答三个问题：
1. 标称 45° 站姿下 base 原点离地多高？四个轮子的接地点在哪（x/y）？
2. 轮子横向间距是多少？跟 0.40 m 的桥面比，轮子落在桥面内还是压边？
3. 站姿下自碰撞有几对、穿透多少？（检查 _slim_self_collision 是否生效）
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import mujoco  # noqa: E402

from robot import naming, robot_cfg  # noqa: E402


def _qpos_from_stand(model: mujoco.MjModel) -> np.ndarray:
    qpos = np.zeros(model.nq)
    qpos[3] = 1.0  # 单位四元数
    qpos[2] = naming.STAND_BASE_HEIGHT
    for joint_name, value in naming.STAND_JOINT_POS_BY_NAME.items():
        joint = model.joint(joint_name)
        qpos[joint.qposadr[0]] = value
    return qpos


def main() -> None:
    spec = robot_cfg.get_spec()
    model = spec.compile()
    data = mujoco.MjData(model)
    data.qpos[:] = _qpos_from_stand(model)
    mujoco.mj_forward(model, data)

    print(f"nq={model.nq} nu={model.nu} nbody={model.nbody} ngeom={model.ngeom}")
    base_z = float(data.xpos[model.body(naming.BASE_BODY).id][2])
    print(f"base 原点 z = {base_z:.4f} m（常量 STAND_BASE_HEIGHT={naming.STAND_BASE_HEIGHT}）")

    print("\n[轮子]")
    wheel_ys = []
    lowest = 1e9
    for leg in naming.LEG_ORDER:
        body_name = f"{leg}_wheel_Link"
        pos = data.xpos[model.body(body_name).id]
        wheel_ys.append(pos[1])
        # 轮子碰撞 geom：圆柱，轴沿 y，size=(半径, 半宽)
        gid = model.geom(f"{body_name}_collision").id
        radius = model.geom_size[gid][0]
        half_w = model.geom_size[gid][1]
        bottom = data.geom_xpos[gid][2] - radius
        lowest = min(lowest, bottom)
        print(
            f"  {body_name}: 中心 x={pos[0]:+.4f} y={pos[1]:+.4f} z={pos[2]:.4f} "
            f"半径={radius:.4f} 半宽={half_w:.4f} 最低点 z={bottom:+.4f} "
            f"y 覆盖 [{pos[1] - half_w:+.4f}, {pos[1] + half_w:+.4f}]"
        )
    ys = np.array(wheel_ys)
    print(f"  轮心 |y| 平均 = {np.abs(ys).mean():.4f} m → 轮距(中心) {np.abs(ys).mean() * 2:.4f} m")
    print(f"  全部轮子最低点 z = {lowest:+.4f} m（应≈0，否则初始高度要改）")
    print(f"  最低点 → base 高度 = {base_z - lowest:.4f} m")

    print("\n[桥面对照] 桥宽 0.40 m（半宽 0.20 m）")
    for leg, y in zip(naming.LEG_ORDER, ys, strict=True):
        inner, outer = sorted((y - 0.027, y + 0.027))
        overlap = min(outer, 0.20) - max(inner, -0.20)
        print(
            f"  {leg}: 轮宽区间 [{inner:+.4f}, {outer:+.4f}]，"
            f"与桥面重叠 {overlap:+.4f} m"
        )

    print(f"\n[接触] ncon={data.ncon}")
    pairs = {}
    for i in range(data.ncon):
        con = data.contact[i]
        g1 = model.geom(con.geom1).name
        g2 = model.geom(con.geom2).name
        key = tuple(sorted((g1, g2)))
        pairs[key] = min(pairs.get(key, 0.0), con.dist)
    self_pairs = {k: v for k, v in pairs.items() if "floor" not in k[0] and "floor" not in k[1]}
    for (g1, g2), dist in sorted(self_pairs.items()):
        print(f"  {g1} <-> {g2}: dist={dist:+.4f}")
    if not self_pairs:
        print("  站姿无自碰撞（自碰撞收缩生效）")


if __name__ == "__main__":
    main()