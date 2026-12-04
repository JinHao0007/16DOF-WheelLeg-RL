"""Explicit checkpoint extras; reject shape/contract mismatch before loading."""
from pathlib import Path
import torch
from mjlab.rl import MjlabOnPolicyRunner
from .spec import checkpoint_metadata


def validate_checkpoint(data):
    expected=checkpoint_metadata()
    extras=data.get('extras',{})
    for name,value in expected.items():
        if extras.get(name)!=value: raise ValueError(f'Checkpoint {name} mismatch; legacy models require their original entrypoint')
    for key,input_dim,output_dim in [('actor_state_dict',346,16),('critic_state_dict',349,1)]:
        state=data.get(key,{})
        weights=[v for k,v in state.items() if k.startswith('mlp.') and k.endswith('.weight') and v.ndim==2]
        if not weights or weights[0].shape[1]!=input_dim or weights[-1].shape[0]!=output_dim:
            raise ValueError(f'Actual network shape mismatch: {key}')
    return extras


class UnifiedRunner(MjlabOnPolicyRunner):
    def __init__(self,env,train_cfg,log_dir=None,device='cpu'):
        if getattr(env,'clip_actions',None) is not None:
            raise ValueError('A-16-v1 forbids an extra global wrapper action clip')
        super().__init__(env,train_cfg,log_dir,device)
        from .observations import validate_observation_contract
        validate_observation_contract(self.env.unwrapped)

    def save(self,path,infos=None):
        from .spec import ROOT
        if not Path(path).resolve().is_relative_to(ROOT): raise ValueError('Checkpoints must stay inside this project')
        saved=self.alg.save()
        saved['iter']=self.current_learning_iteration
        saved['infos']={**(infos or {}),'env_state':{'common_step_counter':self.env.unwrapped.common_step_counter}}
        saved['extras']=checkpoint_metadata()
        validate_checkpoint(saved)
        torch.save(saved,path)
        if self.cfg.get('upload_model'): self.logger.save_model(path,self.current_learning_iteration)

    def load(self,path,load_cfg=None,strict=True,map_location=None):
        validate_checkpoint(torch.load(path,map_location='cpu',weights_only=False))
        if not strict: raise ValueError('Unified checkpoints require strict loading')
        return super().load(path,load_cfg=load_cfg,strict=True,map_location=map_location)
