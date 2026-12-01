"""Measured actuator load + persistent wheel-speed lag, never terrain truth."""
from dataclasses import dataclass
import math
import numpy as np
import torch

TORQUE_LIMITS=(40.,40.,60.)*4+(15.,)*4

@dataclass(frozen=True)
class BlockageConfig:
    control_dt: float=.02
    torque_filter_hz: float=8.
    min_wheel_target: float=1.
    torque_on_nm: float=1.5
    torque_off_nm: float=.9
    lag_on_fraction: float=.5
    lag_off_fraction: float=.3
    confirm_s: float=.08
    release_s: float=.04
    command_settle_s: float=.12
    target_change_rad_s: float=.5
    command_threshold: float=.1
    max_feedback_age_s: float=.10

    def __post_init__(self):
        if not all(math.isfinite(v) for v in vars(self).values()):raise ValueError('Finite detector parameters required')
        if self.command_threshold<0:raise ValueError('Nonnegative command threshold required')
        if abs(self.control_dt-.02)>1e-9:raise ValueError('Motor-load v1 requires50Hz')
        if not(0<self.torque_off_nm<self.torque_on_nm<=15.):raise ValueError('Torque hysteresis')
        if not(0<self.lag_off_fraction<self.lag_on_fraction<1):raise ValueError('Speed-lag hysteresis')
        if min(self.torque_filter_hz,self.min_wheel_target,self.confirm_s,self.release_s,
               self.command_settle_s,self.target_change_rad_s,self.max_feedback_age_s)<=0:raise ValueError('Positive detector parameters required')

class MotorLoadEncoder:
    """Batched50Hz estimator. State/cache/reset belong to each environment.

    Torque is actuator output at joint side in Nm, not external/contact force.
    wheel_targets are actual applied targets after clipping/delay/filter.
    Detection combines drive-direction torque, lag, persistence and settling.
    It may fire on a brake/slope and miss a spinning wheel touching a wall.
    """
    def __init__(self,n,device='cpu',config=None):
        self.n=n;self.device=torch.device(device);self.config=config or BlockageConfig()
        self.limits=torch.tensor(TORQUE_LIMITS,device=device)
        self.torque=torch.zeros(n,16,device=device)
        self.previous_target=torch.zeros(n,4,device=device)
        self.anchor=torch.zeros(n,4,device=device)
        self.settle=torch.zeros(n,4,device=device)
        self.on_timer=torch.zeros(n,4,device=device);self.off_timer=torch.zeros_like(self.on_timer)
        self.blocked=torch.zeros(n,4,device=device,dtype=torch.bool)
        self.last=torch.full((n,),-1,device=device,dtype=torch.long)
        self.features=torch.zeros(n,24,device=device)
        self.alpha=1-math.exp(-2*math.pi*self.config.torque_filter_hz*self.config.control_dt)

    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        for state in (self.torque,self.previous_target,self.anchor,self.settle,self.on_timer,self.off_timer,self.features):state[ids]=0
        self.blocked[ids]=False;self.last[ids]=-1

    @torch.no_grad()
    def update(self,torque,wheel_target,wheel_velocity,command,step):
        for name,value,shape in (('torque',torque,(self.n,16)),('wheel_target',wheel_target,(self.n,4)),
                                  ('wheel_velocity',wheel_velocity,(self.n,4)),('command',command,(self.n,3))):
            if value.shape!=shape or value.device!=self.device or not torch.isfinite(value).all():
                raise ValueError(f'Invalid {name}: finite{shape} on{self.device} required')
        if (wheel_target.abs()>20.+1e-5).any():raise ValueError('Applied wheel target exceeds A-16-v1')
        if not isinstance(step,int) or step<0:raise ValueError('Nonnegative integer step required')
        due=self.last!=step
        if (self.last[due]>step).any():raise ValueError('Out-of-order motor feedback step')
        if not due.any():return self.features
        ids=due.nonzero(as_tuple=False).flatten();c=self.config;dt=c.control_dt
        t=torque[ids];target=wheel_target[ids];speed=wheel_velocity[ids]
        filtered=self.torque[ids]+self.alpha*(t-self.torque[ids])
        #Direction changes and cumulative target changes start a settling period.
        changed=((target-self.anchor[ids]).abs()>=c.target_change_rad_s)|(
            torch.sign(target)!=torch.sign(self.previous_target[ids]))
        self.anchor[ids]=torch.where(changed,target,self.anchor[ids])
        self.settle[ids]=torch.where(changed,torch.full_like(target,c.command_settle_s),
                                   (self.settle[ids]-dt).clamp_min(0))
        direction=target.sign();requested=target.abs()
        lag=(requested-speed*direction)/requested.clamp_min(c.min_wheel_target)
        drive=filtered[:,12:]*direction
        moving=(command[ids].abs().sum(1)>=c.command_threshold)[:,None]
        eligible=moving&(requested>=c.min_wheel_target)&(self.settle[ids]<=1e-7)
        on=eligible&(drive>=c.torque_on_nm)&(lag>=c.lag_on_fraction)
        keep=eligible&(drive>=c.torque_off_nm)&(lag>=c.lag_off_fraction)
        self.on_timer[ids]=torch.where(on,self.on_timer[ids]+dt,0.)
        blocked=self.blocked[ids]|(self.on_timer[ids]>=c.confirm_s-1e-7)
        self.off_timer[ids]=torch.where(~keep,self.off_timer[ids]+dt,0.)
        blocked&=(self.off_timer[ids]<c.release_s-1e-7)
        #Stop/change direction clears suspicion immediately; no hidden action override.
        blocked&=moving&(requested>=c.min_wheel_target)&~changed
        self.blocked[ids]=blocked;self.torque[ids]=filtered;self.previous_target[ids]=target
        self.features[ids,:16]=(filtered/self.limits).clamp(-1,1)
        self.features[ids,16:20]=target/20.
        self.features[ids,20:24]=blocked.float()
        self.last[ids]=step
        return self.features

class FeedbackUnavailable(RuntimeError):pass

class ExternalMotorFeedback:
    """Timestamped hardware/replay adapter. No missing-feedback zero fallback.

    Canonical joint-side torque/velocity signs and gear ratios must be calibrated
    upstream. Repeated reads reuse one acquisition; no repeated timer updates.
    """
    def __init__(self,config=None):
        self.config=config or BlockageConfig();self.encoder=MotorLoadEncoder(1,config=self.config)
        self.stamp=None;self.step=-1;self.features=None

    def reset(self):
        self.encoder.reset();self.stamp=None;self.step=-1;self.features=None

    def submit(self,torque_nm,wheel_target_rad_s,wheel_velocity_rad_s,command,stamp_s):
        if not np.isfinite(stamp_s):raise ValueError('Invalid acquisition timestamp')
        values=[]
        for value,width in ((torque_nm,16),(wheel_target_rad_s,4),(wheel_velocity_rad_s,4),(command,3)):
            array=np.asarray(value,dtype=np.float32)
            if array.shape!=(width,) or not np.isfinite(array).all():raise ValueError('Invalid motor-feedback shape/finite')
            values.append(torch.from_numpy(array.copy())[None])
        if self.stamp is not None:
            elapsed=float(stamp_s)-self.stamp
            if elapsed<0:raise ValueError('Out-of-order acquisition timestamp')
            if elapsed==0:return
            if abs(elapsed-self.config.control_dt)>.005:
                self.encoder.reset() #Gaps/irregular cadence cannot accumulate false persistence.
        self.step+=1
        self.features=self.encoder.update(*values,self.step).numpy()[0].copy()
        self.stamp=float(stamp_s)

    def read(self,now_s):
        if not np.isfinite(now_s):raise ValueError('Invalid feedback clock')
        if self.stamp is None:raise FeedbackUnavailable('No motor feedback')
        age=now_s-self.stamp
        if age<0 or age>self.config.max_feedback_age_s+1e-9:raise FeedbackUnavailable('Future or stale motor feedback; do not advance policy')
        return self.features.copy()
