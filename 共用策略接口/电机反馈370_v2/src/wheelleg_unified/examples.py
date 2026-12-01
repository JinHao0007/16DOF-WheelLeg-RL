"""Independent example tasks, not trained eight-event policies."""
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.tasks.registry import register_mjlab_task
from .mxz.config.env_cfgs import walk_turn_env_cfg
from .mxz.config.rl_cfg import walk_turn_ppo_runner_cfg
from .competition_terrains import RCWallTerrainCfg, RCLowBarTerrainCfg
from .actions import apply_unified_actions
from .observations import apply_unified_obs


def make_example(kind='flat',num_envs=4,training=False,seed=42):
    if kind not in ('flat','wall','lowbar'): raise ValueError(kind)
    cfg=walk_turn_env_cfg(play=not training)
    cfg.unified_training=training
    cfg.seed=seed
    cfg.events.pop('push_robot',None)
    cfg.events.pop('wheel_friction',None)
    cfg.scene.num_envs=num_envs
    # Same physical reference/initial height, built by the namespaced MXZ asset;
    # do not call the legacy robot.config.task_16dof helper, which replaces the
    # asset with a different model and motor profile.
    if kind=='flat':
        cfg.scene.terrain=TerrainEntityCfg(terrain_type='plane',num_envs=num_envs,env_spacing=2.5)
    else:
        # Same committed terrain construction; single explicit test difficulty.
        terrain=RCWallTerrainCfg(proportion=1.,wall_height_range=(.30,.30)) if kind=='wall' else RCLowBarTerrainCfg(proportion=1.,clearance_range=(.29,.29))
        cfg.scene.terrain=TerrainEntityCfg(terrain_type='generator',num_envs=num_envs,env_spacing=2.5,
            terrain_generator=TerrainGeneratorCfg(size=(8.,1.6),num_rows=1,num_cols=1,border_width=20.,
                curriculum=False,sub_terrains={kind:terrain}))
    cfg.episode_length_s=30.
    cfg.sim.nan_guard.enabled=True
    from .spec import ROOT
    cfg.sim.nan_guard.output_dir=str(ROOT/'logs/unified/nan_dumps')
    # Existing MXZ metric assumes split terms; its meaning is not valid for the
    # new single, canonical action term. Example validation supplies diagnostics.
    cfg.metrics={}
    apply_unified_actions(cfg)
    apply_unified_obs(cfg)
    return cfg


def register_examples():
    from mjlab.tasks.registry import list_tasks
    from .checkpoints import UnifiedRunner
    for kind in ('flat','wall','lowbar'):
        task_id=f'Robot-16DOF-Unified-{kind.title()}-v1'
        if task_id in list_tasks(): continue
        agent=walk_turn_ppo_runner_cfg('unified_'+kind)
        agent.upload_model=False
        register_mjlab_task(task_id=task_id,
            env_cfg=make_example(kind,256,True),play_env_cfg=make_example(kind,1,False),rl_cfg=agent,
            runner_cls=UnifiedRunner)
