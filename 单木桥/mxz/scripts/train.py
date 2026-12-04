"""Training entry point for the single-beam (单木桥) task.

用法（在项目目录下，用 run_train.ps1 最省事）：

    python scripts/train.py Robot-SingleBeam-RC-v0
    python scripts/train.py Robot-SingleBeam-RC-v0 --agent.max-iterations 1000

为什么不用 mjlab 自带的 train.py：mjlab 的 ``main()`` 用 tyro 把 ``TrainConfig``
按 dataclass 字段重新构造，``env`` 配置里由 ``apply_unified_actions/obs`` 写入的
``unified_action_spec`` / ``unified_obs_spec``（动态属性，不在 dataclass 字段里）
会被丢掉，于是 ``UnifiedRunner`` 的契约校验会报 ``Observation contract changed``。
这里在 CLI 解析之后按同一份契约重跑一次（幂等），再把 args 交给 mjlab。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import mjlab  # noqa: E402
import tyro  # noqa: E402
import mjlab.tasks  # noqa: E402,F401  填充任务注册表
from mjlab.scripts.train import TrainConfig, launch_training  # noqa: E402
from mjlab.tasks.registry import list_tasks  # noqa: E402
from wheelleg_unified import apply_unified_actions, apply_unified_obs  # noqa: E402


def main() -> None:
    import robot  # noqa: F401  注册 Robot-SingleBeam-RC-v0

    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )
    args = tyro.cli(
        TrainConfig,
        args=remaining_args,
        default=TrainConfig.from_task(chosen_task),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )

    # 补回 tyro 重建时丢掉的统一接口元数据（apply_unified_* 是幂等的）。
    apply_unified_actions(args.env)
    apply_unified_obs(args.env)

    launch_training(task_id=chosen_task, args=args)


if __name__ == "__main__":
    main()