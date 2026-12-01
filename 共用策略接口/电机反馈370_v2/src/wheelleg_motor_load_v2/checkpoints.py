"""Explicit strict370/373 checkpoint identity; no relabeling legacy weights."""
from pathlib import Path
import torch
from mjlab.rl import MjlabOnPolicyRunner
from wheelleg_unified.spec import ROOT
from .spec import checkpoint_metadata
from .observations import validate_motor_load_contract

def validate_checkpoint(data,config=None):
    for name,value in checkpoint_metadata(config).items():
        if data.get('extras',{}).get(name)!=value:raise ValueError(f'Motor-load checkpoint{name} mismatch')
    for key,input_width,output_width in (('actor_state_dict',370,16),('critic_state_dict',373,1)):
        state=data.get(key,{})
        ordered=sorted(((int(k.split('.')[1]),v) for k,v in state.items()
                        if k.startswith('mlp.') and k.endswith('.weight') and v.ndim==2),key=lambda p:p[0])
        weights=[v for _,v in ordered]
        if (not weights or weights[0].shape[1]!=input_width or weights[-1].shape[0]!=output_width
                or any(right.shape[1]!=left.shape[0] for left,right in zip(weights,weights[1:]))
                or any(not torch.isfinite(v).all() for v in state.values() if isinstance(v,torch.Tensor))):
            raise ValueError(f'Motor-load actual network shape mismatch:{key}')
    return data['extras']

class MotorLoadRunner(MjlabOnPolicyRunner):
    def __init__(self,env,train_cfg,log_dir=None,device='cpu'):
        if getattr(env,'clip_actions',None) is not None:raise ValueError('No wrapper action clipping')
        super().__init__(env,train_cfg,log_dir,device)
        self.motor_load_config=env.unwrapped.cfg.motor_load_config
        validate_motor_load_contract(env.unwrapped)
    def save(self,path,infos=None):
        if not Path(path).resolve().is_relative_to(ROOT):raise ValueError('Output must remain inside F project')
        saved=self.alg.save();saved['iter']=self.current_learning_iteration
        saved['infos']={**(infos or {}),'env_state':{'common_step_counter':self.env.unwrapped.common_step_counter}}
        saved['extras']=checkpoint_metadata(self.motor_load_config);validate_checkpoint(saved,self.motor_load_config)
        torch.save(saved,path)
    def load(self,path,load_cfg=None,strict=True,map_location=None):
        if not strict:raise ValueError('Motor-load requires strict checkpoint loading')
        validate_checkpoint(torch.load(path,map_location='cpu',weights_only=False),self.motor_load_config)
        return super().load(path,load_cfg=load_cfg,strict=True,map_location=map_location)
