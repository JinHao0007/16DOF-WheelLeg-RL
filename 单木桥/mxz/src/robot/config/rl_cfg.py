"""PPO runner 配置（单木桥任务）。"""

from mjlab.rl import (
    RslRlModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


def single_beam_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
    """单木桥任务：沿用 RC 基线 PPO 超参，只换实验名。

    观测为 U-346-v1（actor 346 / critic 349），网络结构不变。
    一段训练默认 1000 迭代（可用 ``--max_iterations`` 覆盖），
    方便按阶段「跑 1000 迭代 → 看曲线 → 改配置」推进。
    """
    return RslRlOnPolicyRunnerCfg(
        logger="tensorboard",
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                "init_std": 1.0,
                "std_type": "log",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=False,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.003,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=8.0e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
        experiment_name="robot_single_beam_rc",
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=1_000,
    )