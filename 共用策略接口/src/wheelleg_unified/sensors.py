"""Actual 10Hz ray acquisition, independent from mjlab's every-step sense graph.

One private SensorContext contains only the 273 downward and four upward rays.
The wrapper is a Sensor (not a RayCastSensor), so sim.sense cannot accidentally
launch these rays at 50Hz. BVH refit and rays run only when acquisition is due.
"""
from dataclasses import dataclass
import torch
import warp as wp
import mujoco_warp as mjwarp
from mjlab.sensor.sensor import Sensor, SensorCfg
from mjlab.sensor.raycast_sensor import RayCastSensorCfg
from mjlab.sensor.builtin_sensor import ObjRef
from mjlab.sensor.sensor_context import SensorContext
from mjlab.utils.lab_api.math import yaw_quat, quat_apply_inverse
from .encoding import height_torch, obstacle_torch
from .spec import LEGS


@dataclass
class FixedGrid:
    def generate_rays(self,mj_model,device):
        y,x=torch.meshgrid(torch.arange(13,device=device)*.08-.5,
                          torch.arange(21,device=device)*.08-.8,indexing='ij')
        origin=torch.stack((x.flatten(),y.flatten(),torch.zeros(273,device=device)),1)
        return origin,torch.tensor([0.,0.,-1.],device=device).expand(273,3).clone()


@dataclass
class UpwardPattern:
    def generate_rays(self,mj_model,device):
        return torch.tensor([[0.,0.,.0839+.02]],device=device),torch.tensor([[0.,0.,1.]],device=device)


@dataclass
class UnifiedPerceptionCfg(SensorCfg):
    name: str='unified_perception'
    training: bool=False
    def build(self): return UnifiedPerception(self)


class UnifiedPerception(Sensor):
    requires_sensor_context=False
    def __init__(self,cfg):
        super().__init__()
        self.cfg=cfg
        self.scans=[RayCastSensorCfg(name='unified_height',frame=ObjRef(type='body',name='base',entity='robot'),
            pattern=FixedGrid(),ray_alignment='yaw',max_distance=5.,include_geom_groups=(0,)).build(),
            RayCastSensorCfg(name='unified_upward',frame=tuple(ObjRef(type='body',name=f'{leg}_wheel_Link',entity='robot') for leg in LEGS),
            pattern=UpwardPattern(),ray_alignment='world',max_distance=1.,include_geom_groups=(0,)).build()]
        self.acquisition_launches=0

    def edit_spec(self,spec,entities):
        self.asset=entities['robot']
        # Only terrain/obstacles group0 is ray-visible, excluding the WHOLE robot.
        if any(g.group==0 for g in self.asset.spec.geoms):
            raise ValueError('Robot has group0 geoms; rays would see robot self-geometry')
        for s in self.scans: s.edit_spec(spec,entities)

    def initialize(self,mj_model,model,data,device):
        self.device=device
        for s in self.scans: s.initialize(mj_model,model,data,device)
        self.context=SensorContext(mj_model,model,data,[],self.scans,device)
        self.model,self.sim_data=model,data
        n=data.qpos.shape[0]
        self.wheel_ids=self.asset.find_bodies(tuple(f'{l}_wheel_Link' for l in LEGS),preserve_order=True)[0]
        self.age=torch.full((n,),1.,device=device)
        self.dirty=torch.ones(n,device=device,dtype=torch.bool)
        self.samples=torch.zeros(n,device=device,dtype=torch.long)
        self.clean_height=torch.ones(n,273,device=device)
        self.height=torch.ones(n,273,device=device)
        self.valid=torch.zeros(n,273,device=device,dtype=torch.bool)
        self.wheel_xy=torch.zeros(n,4,2,device=device)
        self.obstacle=torch.tensor([1.,0.,0.],device=device).repeat(n,4)
        self.overhead=torch.ones(n,4,device=device)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        if hasattr(self,'dirty'):
            ids=slice(None) if env_ids is None else env_ids
            self.dirty[ids]=True
            self.age[ids]=1.

    def update(self,dt):
        super().update(dt)
        self.age+=dt

    def _compute_data(self):
        due=self.dirty|(self.age>=.1-1e-6)
        if due.any():
            # Child sensors are owned by this wrapper, not Scene.update().
            # Invalidate their RayCastData snapshots before a new acquisition;
            # otherwise hit_pos/frame_pos would remain from the first frame.
            for s in self.scans: s.update(0.)
            self.context.prepare()
            with wp.ScopedDevice(self.device):
                mjwarp.refit_bvh(self.model,self.sim_data,self.context.render_context)
                for s in self.scans: s.raycast_kernel(self.context.render_context)
            self.context.finalize()
            self.acquisition_launches+=1
            ids=due.nonzero(as_tuple=False).squeeze(-1)
            down,up=self.scans[0].data,self.scans[1].data
            h=down.frame_pos_w[ids,0,2,None]-down.hit_pos_w[ids,:,2]
            valid=(down.distances[ids]>=0)&torch.isfinite(h)
            clean=h.clone()
            if self.cfg.training:
                h=h+(torch.rand_like(h)*.06-.03)*valid
            self.clean_height[ids]=height_torch(clean,valid)
            self.height[ids]=height_torch(h,valid)
            self.valid[ids]=valid
            wheels=self.asset.data.body_link_pos_w[ids][:,self.wheel_ids]
            local=quat_apply_inverse(yaw_quat(down.frame_quat_w[ids,0])[:,None,:].expand(-1,4,-1).reshape(-1,4),
                                    (wheels-down.frame_pos_w[ids,0,None,:]).reshape(-1,3)).reshape(-1,4,3)
            self.wheel_xy[ids]=local[:,:,:2]
            self.obstacle[ids]=obstacle_torch(h,valid,local[:,:,:2])
            ranges=up.distances[ids]
            self.overhead[ids]=torch.where((ranges>=0)&torch.isfinite(ranges),ranges.clamp(0,1),1.)
            self.age[ids]=0
            self.dirty[ids]=False
            self.samples[ids]+=1
        return {'height_scan':self.height,'clean_height_scan':self.clean_height,'valid':self.valid,
                'wheel_obstacle_geom':self.obstacle,'overhead_clearance':self.overhead}
