"""NumPy reference and vectorized Torch encoding. No ROS or simulator imports."""
import numpy as np
from .spec import FIELDS, SLICES, REFERENCE


def grid_numpy():
    return np.meshgrid(-.8+.08*np.arange(21,dtype=np.float32), -.5+.08*np.arange(13,dtype=np.float32))


def height_numpy(height, valid):
    return np.clip(np.where(valid, height, 5.), -1., 1.).astype(np.float32).reshape(-1,273)


def height_torch(height, valid):
    import torch
    return torch.where(valid, height, 5.).clamp(-1,1).reshape(-1,273)


def obstacle_numpy(height, valid, wheel_xy):
    h = np.asarray(height).reshape(-1,13,21)
    valid = np.asarray(valid).reshape(-1,13,21)
    w = np.asarray(wheel_xy)
    x,y = grid_numpy()
    x = ((x[:,:-1]+x[:,1:])*.5).ravel()
    y = y[:,:-1].ravel()
    dh = (h[:,:,:-1]-h[:,:,1:]).reshape(-1,260)
    edge = (valid[:,:,:-1]&valid[:,:,1:]).reshape(-1,260)&(np.abs(dh)>=.08)
    out=np.tile(np.array([1.,0.,0.],np.float32),(len(h),4,1))
    for b in range(len(h)):
        for k in range(4):
            dx,dy=x-w[b,k,0],y-w[b,k,1]
            ids=np.flatnonzero(edge[b]&(dx>=0)&(dx<=.8)&(np.abs(dy)<=.12))
            if len(ids):
                i=ids[np.lexsort((ids,np.abs(dy[ids]),dx[ids]))[0]]
                out[b,k]=[np.clip(dx[i]/.8,0,1),np.clip(dy[i]/.5,-1,1),np.clip(dh[b,i]/.5,-1,1)]
    return out.reshape(-1,12)


def obstacle_torch(height, valid, wheel_xy):
    import torch
    h,valid=height.reshape(-1,13,21),valid.reshape(-1,13,21)
    n=len(h)
    xs=torch.arange(20,device=h.device,dtype=h.dtype)*.08-.76
    ys=torch.arange(13,device=h.device,dtype=h.dtype)*.08-.5
    y,x=torch.meshgrid(ys,xs,indexing='ij')
    x,y=x.flatten(),y.flatten()
    dh=(h[:,:,:-1]-h[:,:,1:]).reshape(n,260)
    edge=(valid[:,:,:-1]&valid[:,:,1:]).reshape(n,260)&(dh.abs()>=.08)
    dx=x[None,None,:]-wheel_xy[:,:,0,None]
    dy=y[None,None,:]-wheel_xy[:,:,1,None]
    candidates=edge[:,None,:]&(dx>=0)&(dx<=.8)&(dy.abs()<=.12)
    # Exact lexicographic reductions, not an epsilon-weighted approximate sort.
    min_dx=dx.masked_fill(~candidates,float('inf')).min(-1,keepdim=True).values
    tied=candidates&(dx==min_dx)
    min_dy=dy.abs().masked_fill(~tied,float('inf')).min(-1,keepdim=True).values
    tied &= dy.abs()==min_dy
    idx=tied.to(torch.int64).argmax(-1,keepdim=True)
    result=torch.stack((dx.gather(-1,idx).squeeze(-1)/.8,
                        dy.gather(-1,idx).squeeze(-1)/.5,
                        dh[:,None,:].expand(n,4,260).gather(-1,idx).squeeze(-1)/.5),-1)
    result[:,:,0].clamp_(0,1)
    result[:,:,1:].clamp_(-1,1)
    miss=torch.tensor([1.,0.,0.],device=h.device,dtype=h.dtype)
    return torch.where(candidates.any(-1,keepdim=True),result,miss).reshape(n,12)


def assemble_numpy(values, linear_velocity=None):
    arrays=[]
    n=None
    for name,width in FIELDS:
        a=np.asarray(values[name],dtype=np.float32)
        if a.ndim!=2 or a.shape[1]!=width or (n is not None and len(a)!=n):
            raise ValueError(f'{name}: expected [N,{width}], got {a.shape}')
        if not np.isfinite(a).all(): raise ValueError(f'Nonfinite {name}')
        n=len(a)
        arrays.append(a)
    result=np.concatenate(arrays,-1)
    if linear_velocity is not None:
        v=np.asarray(linear_velocity,dtype=np.float32)
        if v.shape!=(n,3) or not np.isfinite(v).all(): raise ValueError('Invalid critic velocity')
        result=np.concatenate((result,2*v),-1)
    return result


def assemble_torch(values, linear_velocity=None):
    import torch
    parts=[]
    n=None
    for name,width in FIELDS:
        a=values[name]
        if a.ndim!=2 or a.shape[1]!=width or (n is not None and len(a)!=n): raise ValueError(name)
        n=len(a)
        parts.append(a.to(dtype=torch.float32))
    if linear_velocity is not None:
        if linear_velocity.shape!=(n,3): raise ValueError('critic velocity')
        parts.append(linear_velocity.to(dtype=torch.float32)*2)
    result=torch.cat(parts,-1)
    if not torch.isfinite(result).all(): raise ValueError('Nonfinite observation')
    return result


def encode_proprio_numpy(angular_velocity,gravity,command,joint_position,joint_velocity,wheel_velocity,last_action):
    """Measured physical inputs in canonical order -> the common 53D prefix.

    Units: rad/s, body-frame unit gravity, [m/s,m/s,rad/s], model-angle rad,
    rad/s, rad/s, and previous raw policy action. No noise on hardware/replay.
    """
    ref=np.asarray(REFERENCE,dtype=np.float32)
    return {'base_ang_vel':np.asarray(angular_velocity,dtype=np.float32)*.25,
            'projected_gravity':np.asarray(gravity,dtype=np.float32),
            'command':np.asarray(command,dtype=np.float32),
            'joint_pos':np.asarray(joint_position,dtype=np.float32)-ref,
            'joint_vel':np.asarray(joint_velocity,dtype=np.float32)*.05,
            'wheel_vel':np.asarray(wheel_velocity,dtype=np.float32)*.05,
            'actions':np.asarray(last_action,dtype=np.float32)}


class PerceptionUnavailable(RuntimeError):
    pass


class ExternalPerception:
    """Hardware/replay adapter. Timestamps are acquisition monotonic seconds.

    This accepts measured maps, upward ranges and estimated wheel loads, never
    obstacle object positions. No new policy dimensions are added for status.
    """
    def __init__(self):
        self.status='no_data'
        self.frame=None
        self.loads=None
        self.load_stamp=None

    def update_wheel_loads(self,force_on_wheel_z_n,stamp_s):
        """Separate 50Hz contact estimator; maps/upward ranges remain 10Hz."""
        force=np.asarray(force_on_wheel_z_n,dtype=np.float32)
        if force.shape!=(4,) or not np.isfinite(force).all() or not np.isfinite(stamp_s): raise ValueError('Invalid wheel loads')
        if self.load_stamp is not None and stamp_s<self.load_stamp: raise ValueError('Out-of-order contact estimate')
        self.loads=force.copy()
        self.load_stamp=float(stamp_s)

    def submit(self, height, valid, wheel_xy, upward_m, upward_valid, upward_force_n, stamp_s):
        h=np.asarray(height,dtype=np.float32)
        v=np.asarray(valid,dtype=bool)
        w=np.asarray(wheel_xy,dtype=np.float32)
        up=np.asarray(upward_m,dtype=np.float32)
        uv=np.asarray(upward_valid,dtype=bool)
        f=np.asarray(upward_force_n,dtype=np.float32)
        if h.shape!=(13,21) or v.shape!=h.shape or w.shape!=(4,2) or up.shape!=(4,) or uv.shape!=(4,) or f.shape!=(4,):
            raise ValueError('External perception shape mismatch')
        if not np.isfinite(stamp_s) or not np.isfinite(h[v]).all() or not np.isfinite(w).all() or not np.isfinite(up[uv]).all() or not np.isfinite(f).all():
            raise ValueError('Nonfinite external measurement')
        if (up[uv]<0).any(): raise ValueError('Valid upward distance must be nonnegative')
        if self.frame is not None and stamp_s < self.frame['stamp']: raise ValueError('Out-of-order perception frame')
        self.frame={'height':h.copy(),'valid':v.copy(),'wheel_xy':w.copy(),'up':up.copy(),'up_valid':uv.copy(),'force':f.copy(),'stamp':float(stamp_s)}
        if self.load_stamp is None or stamp_s>=self.load_stamp: self.update_wheel_loads(f,stamp_s)
        self.status='ok' if v.any() else 'all_invalid'

    def read(self, now_s):
        if not np.isfinite(now_s): raise ValueError('Nonfinite perception clock')
        if self.frame is None: self.status='no_data'
        elif not self.frame['valid'].any(): self.status='all_invalid'
        elif now_s-self.frame['stamp']>.3+1e-9: self.status='stale'
        elif now_s<self.frame['stamp']: self.status='future_stamp'
        elif self.load_stamp is None or now_s-self.load_stamp>.3+1e-9: self.status='stale_contact'
        elif now_s<self.load_stamp: self.status='future_contact'
        else: self.status='ok'
        if self.status!='ok': raise PerceptionUnavailable(self.status)
        f=self.frame
        return {'height_scan':height_numpy(f['height'][None],f['valid'][None]),
                'wheel_obstacle_geom':obstacle_numpy(f['height'][None],f['valid'][None],f['wheel_xy'][None]),
                'overhead_clearance':np.where(f['up_valid'],np.clip(f['up'],0,1),1).astype(np.float32)[None],
                'wheel_contact':(self.loads>10).astype(np.float32)[None]}

    def build_observation(self, proprio, now_s, linear_velocity=None):
        # Validate freshness BEFORE a caller invokes its policy.
        return assemble_numpy({**proprio,**self.read(now_s)},linear_velocity)
