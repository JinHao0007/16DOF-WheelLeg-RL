"""单木桥（2027 RoboCon 足式机器人挑战赛）任务注册。

Robot-SingleBeam-RC-v0：MXZ 16DOF 轮腿（25.1 kg）/ U-346-v1 观测 / A-16-v1 动作
/ 力矩 40-40-60-15 N·m / 控制 50 Hz。

赛事条文（robocon_2027_rules_v2.0.pdf）：
    * 桥长 3000 mm、宽 400 mm、高 100 mm，桥面绿色水性漆，无护栏；
    * 从一侧短边进入、另一侧短边离开算通过；
    * 从侧面摔下，或 1/2 以上足着地（含 1/2）须重过。

runner 用官方 UnifiedRunner：保存/加载时校验 OBS/ACTION/ROBOT 三个契约 hash，
构造时校验 50 Hz、单动作项、16 个执行器、力矩/增益/限位与契约一致。
"""

from mjlab.tasks.registry import register_mjlab_task

from wheelleg_unified.checkpoints import UnifiedRunner

from .config.env_cfgs import TASK_ID, beam_env_cfg
from .config.rl_cfg import single_beam_ppo_runner_cfg

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=beam_env_cfg(),
    play_env_cfg=beam_env_cfg(play=True),
    rl_cfg=single_beam_ppo_runner_cfg(),
    runner_cls=UnifiedRunner,
)