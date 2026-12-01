# 60/19Nm v2接口验收

本包交付U-370-Load-v2 / A-16-v2 / MXZ-60-19-v1，actor370、critic373、动作16。
已完成34项单元/旧接口回归（含CPU/GPU一致性）、平地及3cm墙各4环境40步+2次PPO更新、严格保存恢复和错误契约/形状拒绝。
编译后的16个执行器逐一核对60/19Nm、关节限位、增益、控制周期。smoke实际最大关节限位穿透分别为[0.0, 0.0]rad。

4环境各8秒固定轮速短测（计数单位为“轮×控制步”，不是独立回合成功率）：
[
  {
    "scene": "flat",
    "height_m": 0.0,
    "blocked_frames": 0,
    "near_wall_contact_proxy_frames": 0,
    "overlap_frames": 0,
    "max_penetration_rad": 0.0,
    "terminals": [],
    "steps_executed": 400
  },
  {
    "scene": "wall12cm",
    "height_m": 0.12,
    "blocked_frames": 3875,
    "near_wall_contact_proxy_frames": 2007,
    "overlap_frames": 1979,
    "max_penetration_rad": 0.0,
    "terminals": [],
    "steps_executed": 400
  }
]

接触代理定义为接近墙面且轮-地形水平合力>10N，仅用于离线对照，不能当作墙面真值分类准确率。
受阻信号不是独立触觉，可能在坡面/制动时触发，也可能在轮子空转碰墙时漏报；整机被挡住时后轮也可触发。
本短测没有覆盖摩擦/坡度/载荷变化，不代表实机可靠性。力矩上限是用户确认的关节输出端最大值，连续额定值未核对。

results中的pt只经2次接口更新，明确interface_smoke_only、trained_lift_policy=false，不能作为已训练抬腿或过墙成果。
当前诊断任务没有抬腿奖励或墙体成功事件，后腿合法滑擦与新奖励另行验证。旧参数下的成绩不归入新配置。
所有源模块从独立交付目录导入；采用现有兼容解释器验证，未重新下载整套CUDA依赖。
逐项覆盖检查通过不意味着软件绝无错误。
