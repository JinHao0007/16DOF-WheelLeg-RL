# 自研 16DOF 训练约定

- 最终目标为一个策略完成八项障碍。共用接口已实现于 `src/wheelleg_unified/`，
  新任务使用 `apply_unified_actions(cfg)`、`apply_unified_obs(cfg)` 和 `UnifiedRunner`。
  详见 `docs/UNIFIED_POLICY_INTERFACES.md` 及 `docs/contracts/`；示例通过显式
  `import wheelleg_unified.tasks` 注册，避免与旧robot自动注册循环导入。
  专项不得重排字段、修改动作缩放或锁轮。禁止agent/wrapper再次施加±1全局动作裁剪。
  共享MXZ物理配置为40/60/15N·m，不能混入旧本地30/20/5；统一入口内部调用命名空间内
  `apply_training_zero`，旧task_16dof同名helper只用于其原有任务。
  本轮只完成接口验证，没有训练346维八项策略；现有MH仍为53维Legacy。

- 所有生成物、虚拟环境、缓存、临时目录留在本项目所在的非 C 盘目录内。
- 2026-11-29用户采用 `U-346-v1` 作为后续自研16DOF训练统一观测规范。
  原文见 `docs/specs/2027-16DOF-统一训练维度方案-1129.md`，执行细节见 `docs/UNIFIED_OBS_ADOPTION.md`。
  后续新训练（含续训适配）actor=346、critic=349、动作=16、控制50Hz；观测仅通过团队统一的
  `apply_unified_obs(cfg)` 构造，不在各场地私加/删改项，不改前330项的顺序、数值语义或21×13/0.08m网格。
  checkpoint的extras写OBS_SPEC_ID="U-346-v1"、actor_dim=346，加载核对实际形状及动作契约。
  当前已交付MH为53维actor/60维critic，保留原维度的Legacy回放/对照，不伪装成新规范。
  新训练前先补齐/核对统一实现、传感器语义和旧权重迁移；维度相同不代表可直接合并或兼容。
- 后续自研 16DOF 行走、步态、爬行、越障任务统一从
  `assets/16dof/training_zero.json` 的 `zero-45-90-v1` 参考启动。
- 初始姿态：前腿 hip/thigh/calf = 0°/+45°/−90°；后腿为0°/−45°/+90°。
  软件腿角为模型角减参考角。不得通过修改关节轴、几何或原始限位来伪造清零。
- 新16DOF任务调用 `apply_training_zero(cfg)`；目标高度/步态可以另设，参考零点不变。
- wheel使用零速度目标，不将轮子连续转角作为腿部标定零点。
- 后续所有自研16DOF任务沿用 `calf-1.21-2.7-v1` 小腿限位（相对模型原始零点）：
  FR/FL 为 [-2.7,-1.21] rad，RL/RR 为 [1.21,2.7] rad。
  JSON、XML、转换脚本、训练动作目标及所有对应执行器的限幅必须一致。
  这是用户明确要求的物理限位变更，不得因软件归零或新任务自动恢复到0.9 rad。
  ±90°参考角保持不变；历史策略仅可在明确的Legacy任务/旧回放模型中保留旧限位。
- 旧 `robot_stand_16dof_v2/model_500` 保留原参考和回放契约；mjlab回放使用
  `Robot-16DOF-Stand-LegacyV2-v0`。新参考任务不直接加载旧坐标约定的策略。
- go2w/2027RC 是其他模型，不把自研16DOF零点强加给它们。
- 本约定是训练软件坐标，不代表硬件编码器已经标定，也不代表新参考策略已经训练完成。
- 细节见 `docs/TRAINING_ZERO_REFERENCE.md`。
- 2026-11-26起的新训练模型由mjlab单独生成16个受控执行器，移除训练实体中的源XML
  重复执行器，避免32槽重复PD出力。源XML的16个执行器留给独立模型查看；旧LegacyV2
  保留历史模型。轮足平地移动配置与结果见 `docs/FLAT_16DOF_TRAINING.md`。
