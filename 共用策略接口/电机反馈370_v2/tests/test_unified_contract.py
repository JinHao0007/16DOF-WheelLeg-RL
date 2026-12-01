"""Physical and semantic regressions for shared policy interfaces."""
import math
from pathlib import Path
import sys
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from perception.frame import TerrainFrame, grid_centers
from perception.encode import encode
from wheelleg_unified.spec import FIELDS,SLICES,JOINTS,WHEELS,REFERENCE,BOUNDS,get_obs_spec,get_action_spec,checkpoint_metadata
from wheelleg_unified.encoding import (assemble_numpy,assemble_torch,height_numpy,height_torch,encode_proprio_numpy,
    obstacle_numpy,obstacle_torch,ExternalPerception,PerceptionUnavailable,grid_numpy)
from wheelleg_unified.actions import ActionProcessor
from wheelleg_unified.checkpoints import validate_checkpoint


class LayoutTests(unittest.TestCase):
    def test_config_application_is_idempotent_and_registration_binds_runner(self):
        from wheelleg_unified.examples import make_example,register_examples
        from wheelleg_unified import apply_unified_obs,apply_unified_actions
        from mjlab.tasks.registry import load_runner_cls,load_env_cfg
        from wheelleg_unified.checkpoints import UnifiedRunner
        cfg=make_example('flat',2,True)
        before=([s.name for s in cfg.scene.sensors],list(cfg.actions),list(cfg.observations['actor'].terms))
        apply_unified_actions(cfg); apply_unified_obs(cfg)
        self.assertEqual(before,([s.name for s in cfg.scene.sensors],list(cfg.actions),list(cfg.observations['actor'].terms)))
        self.assertTrue(cfg.actions['unified'].training)
        register_examples(); register_examples()
        for label in ('Flat','Wall','Lowbar'):
            self.assertIs(load_runner_cls(f'Robot-16DOF-Unified-{label}-v1'),UnifiedRunner)
            self.assertEqual(list(load_env_cfg(f'Robot-16DOF-Unified-{label}-v1').observations['actor'].terms),[n for n,_ in FIELDS])
    def test_measured_units_reference_and_scaling(self):
        values=encode_proprio_numpy([[4,8,12]],[[0,0,-1]],[[.4,0,.8]],
            np.asarray(REFERENCE)[None]+.1,np.ones((1,12))*20,np.ones((1,4))*40,np.ones((1,16))*.2)
        np.testing.assert_allclose(values['base_ang_vel'],[[1,2,3]])
        np.testing.assert_allclose(values['joint_pos'],.1,atol=1e-6)
        np.testing.assert_allclose(values['joint_vel'],1)
        np.testing.assert_allclose(values['wheel_vel'],2)
        np.testing.assert_allclose(values['actions'],.2)
    def test_unique_exact_layout_and_critic_velocity(self):
        values={n:np.full((2,d),i,np.float32) for i,(n,d) in enumerate(FIELDS)}
        a=assemble_numpy(values)
        c=assemble_numpy(values,np.array([[1,2,3],[4,5,6]],np.float32))
        self.assertEqual(a.shape,(2,346)); self.assertEqual(c.shape,(2,349))
        self.assertEqual(a.dtype,np.float32)
        for i,(n,_) in enumerate(FIELDS):
            start,end=SLICES[n]
            np.testing.assert_array_equal(a[:,start:end],i)
        np.testing.assert_array_equal(c[:,:346],a)
        np.testing.assert_array_equal(c[:,346:],[[2,4,6],[8,10,12]])
        np.testing.assert_array_equal(assemble_torch({k:torch.tensor(v) for k,v in values.items()}).numpy(),a)

    def test_wrong_dimensions_or_nonfinite_are_rejected(self):
        values={n:np.zeros((2,d),np.float32) for n,d in FIELDS}
        values['joint_pos']=np.zeros((2,11),np.float32)
        with self.assertRaises(ValueError): assemble_numpy(values)
        values['joint_pos']=np.full((2,12),np.nan,np.float32)
        with self.assertRaises(ValueError): assemble_numpy(values)

    def test_spec_returns_copy_and_contains_fixed_identity(self):
        a=get_obs_spec(); b=get_obs_spec()
        a['fields'][0]['slice'][0]=100
        self.assertEqual(b['fields'][0]['slice'][0],0)
        self.assertEqual(len(b['hash']),64)
        self.assertEqual(get_action_spec()['order'],list(JOINTS+WHEELS))


class GeometryTests(unittest.TestCase):
    def map(self):
        return np.full((1,13,21),.32,np.float32),np.ones((1,13,21),bool),np.zeros((1,4,2),np.float32)

    def test_height_exactly_matches_existing_numpy_reference(self):
        h,v,w=self.map()
        h[0,0,0]=-2; h[0,0,1]=2; v[0,1,1]=False
        np.testing.assert_array_equal(height_numpy(h,v)[0],encode(TerrainFrame.from_height(h[0],v[0])))
        np.testing.assert_array_equal(grid_numpy(),grid_centers())
        np.testing.assert_array_equal(height_torch(torch.tensor(h),torch.tensor(v)),height_numpy(h,v))

    def test_flat_is_no_obstacle(self):
        h,v,w=self.map()
        np.testing.assert_array_equal(obstacle_numpy(h,v,w),[[1,0,0]*4])

    def test_step_and_pit_have_opposite_height_sign(self):
        for change in (-.2,.2):
            h,v,w=self.map(); h[:,:,13:]+=change
            result=obstacle_numpy(h,v,w).reshape(1,4,3)
            self.assertAlmostEqual(result[0,0,0],.2/.8,places=5)
            self.assertAlmostEqual(result[0,0,2],-change/.5,places=5)
            np.testing.assert_allclose(obstacle_torch(torch.tensor(h),torch.tensor(v),torch.tensor(w)),result.reshape(1,12),atol=1e-6)

    def test_invalid_or_behind_wheel_edges_do_not_count(self):
        h,v,w=self.map(); h[:,:,:5]=.1
        np.testing.assert_array_equal(obstacle_numpy(h,v,w),[[1,0,0]*4])
        h[:,:,13:]=.1; v[:,:,12:14]=False
        np.testing.assert_array_equal(obstacle_numpy(h,v,w),[[1,0,0]*4])

    def test_torch_matches_numpy_batched(self):
        r=np.random.default_rng(321)
        h=r.uniform(-1,2,(12,13,21)).astype(np.float32); v=r.random(h.shape)>.2
        w=r.uniform(-.4,.4,(12,4,2)).astype(np.float32)
        expected=obstacle_numpy(h,v,w)
        for device in (['cpu','cuda:0'] if torch.cuda.is_available() else ['cpu']):
            got=obstacle_torch(torch.tensor(h,device=device),torch.tensor(v,device=device),torch.tensor(w,device=device))
            np.testing.assert_allclose(got.cpu(),expected,atol=1e-6)

    def test_nearest_lateral_candidate_breaks_ties(self):
        h,v,w=self.map(); h[:,:,13:]=.1
        w[:,: ,1]=.041
        result=obstacle_numpy(h,v,w).reshape(1,4,3)
        self.assertAlmostEqual(result[0,0,1],(.06-.041)/.5,places=5)


class ExternalTests(unittest.TestCase):
    def test_future_and_out_of_order_measurements_are_rejected(self):
        s=self.source()
        with self.assertRaises(PerceptionUnavailable): s.read(.99)
        s.update_wheel_loads([0,0,0,0],1.1)
        with self.assertRaises(PerceptionUnavailable): s.read(1.05)
        self.assertEqual(s.status,'future_contact')
        with self.assertRaises(ValueError): s.update_wheel_loads([0,0,0,0],1.)
    def test_contact_updates_at_control_rate_without_new_map(self):
        s=self.source(); before=s.read(1.)
        s.update_wheel_loads([50,50,0,0],1.02)
        after=s.read(1.02)
        np.testing.assert_array_equal(before['height_scan'],after['height_scan'])
        np.testing.assert_array_equal(after['wheel_contact'],[[1,1,0,0]])
    def source(self):
        s=ExternalPerception()
        s.submit(np.full((13,21),.32,np.float32),np.ones((13,21),bool),np.zeros((4,2)),
                 [.2,.4,.7,np.nan],[True,True,True,False],[0,10,10.01,50],1.)
        return s

    def test_no_data_stale_and_all_invalid_stop_before_policy(self):
        with self.assertRaises(PerceptionUnavailable): ExternalPerception().read(0)
        s=self.source(); s.read(1.3)
        with self.assertRaises(PerceptionUnavailable): s.read(1.30001)
        self.assertEqual(s.status,'stale')
        s=self.source(); s.frame['valid'][:]=False
        with self.assertRaises(PerceptionUnavailable): s.read(1.)
        self.assertEqual(s.status,'all_invalid')

    def test_contact_threshold_upward_range_and_read_is_pure(self):
        s=self.source(); a=s.read(1.); b=s.read(1.02)
        np.testing.assert_array_equal(a['wheel_contact'],[[0,0,1,1]])
        np.testing.assert_allclose(a['overhead_clearance'],[[.2,.4,.7,1.]])
        for key in a: np.testing.assert_array_equal(a[key],b[key])


class ActionTests(unittest.TestCase):
    def test_zero_target_and_full_physical_range(self):
        p=ActionProcessor(2)
        torch.testing.assert_close(p.process(torch.zeros(2,16)),p.reference.expand(2,16))
        for sign in (-1,1):
            for _ in range(3): target=p.process(torch.full((2,16),sign*10000.))
            torch.testing.assert_close(target,p.bounds[:,0 if sign==-1 else 1].expand(2,16))
        self.assertGreater(p.hi[1].item(),1.)

    def test_named_joint_impulse_affects_only_one_target(self):
        for j in range(16):
            p=ActionProcessor(1)
            a=torch.zeros(1,16); a[0,j]=.01
            delta=p.process(a)-p.reference
            changed=(delta[0].abs()>1e-7).nonzero().flatten().tolist()
            self.assertEqual(changed,[j])

    def test_two_tap_not_recursive_iir(self):
        p=ActionProcessor(1)
        a=torch.zeros(1,16); a[0,0]=1
        alpha=1-math.exp(-2*math.pi*5/50)
        self.assertAlmostEqual(p.process(a)[0,0].item(),alpha*.125,places=6)
        self.assertAlmostEqual(p.process(torch.zeros_like(a))[0,0].item(),(1-alpha)*.125,places=6)
        self.assertAlmostEqual(p.process(torch.zeros_like(a))[0,0].item(),0,places=6)

    def test_separate_delays_and_partial_reset(self):
        p=ActionProcessor(2,training=True)
        self.assertTrue(((p.delay>=0)&(p.delay<=2)).all())
        p.delay[0]=torch.tensor([2,1]); p.delay[1]=0
        a=torch.ones(2,16)*.01
        t=p.process(a).clone()
        torch.testing.assert_close(t[0],p.reference)
        t=p.process(a)
        torch.testing.assert_close(t[0,:12],p.reference[:12])
        self.assertTrue((t[0,12:]>0).all())
        peer=p.target[1].clone(); buf=p.buffer[:,1].clone()
        p.reset(torch.tensor([0]))
        torch.testing.assert_close(p.target[1],peer); torch.testing.assert_close(p.buffer[:,1],buf)
        torch.testing.assert_close(p.raw[0],torch.zeros(16))

    def test_invalid_action_cannot_mutate_processor(self):
        p=ActionProcessor(1); original=p.target.clone(); history=p.buffer.clone()
        for a in (torch.zeros(1,15),torch.full((1,16),float('nan')),torch.full((1,16),float('inf'))):
            with self.assertRaises(ValueError): p.process(a)
            torch.testing.assert_close(p.target,original); torch.testing.assert_close(p.buffer,history)


class CheckpointTests(unittest.TestCase):
    def checkpoint(self):
        return {'extras':checkpoint_metadata(),
            'actor_state_dict':{'mlp.0.weight':torch.zeros(512,346),'mlp.6.weight':torch.zeros(16,128)},
            'critic_state_dict':{'mlp.0.weight':torch.zeros(512,349),'mlp.6.weight':torch.zeros(1,128)}}
    def test_tags_alone_do_not_hide_wrong_shapes(self):
        d=self.checkpoint(); validate_checkpoint(d)
        d['actor_state_dict']['mlp.0.weight']=torch.zeros(512,53)
        with self.assertRaises(ValueError): validate_checkpoint(d)
    def test_hash_change_and_legacy_are_rejected(self):
        d=self.checkpoint(); d['extras']['action_contract_hash']='wrong'
        with self.assertRaises(ValueError): validate_checkpoint(d)
        d=self.checkpoint(); del d['extras']
        with self.assertRaises(ValueError): validate_checkpoint(d)


if __name__=='__main__': unittest.main()
