"""Meaningful load-sensing/compatibility tests; no learned capability claim."""
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import numpy as np
import torch
from wheelleg_motor_load_v2.core import BlockageConfig,MotorLoadEncoder,ExternalMotorFeedback,FeedbackUnavailable
from wheelleg_motor_load_v2.spec import get_motor_load_obs_spec,checkpoint_metadata
from wheelleg_motor_load_v2.checkpoints import validate_checkpoint
from wheelleg_unified.spec import get_obs_spec,checkpoint_metadata as old_metadata
from wheelleg_unified.checkpoints import validate_checkpoint as validate_old

class LoadTests(unittest.TestCase):
    def test_v2_profile_normalizes_all_motors_without_mutating_legacy(self):
        from wheelleg_motor_load_v2.spec import get_robot_spec,get_action_spec
        from wheelleg_motor_load_v2.core import TORQUE_LIMITS
        from wheelleg_motor_load.core import TORQUE_LIMITS as previous
        self.assertEqual(TORQUE_LIMITS,(60.,)*12+(19.,)*4)
        self.assertEqual(previous,(40.,40.,60.)*4+(15.,)*4)
        self.assertEqual(get_robot_spec()['model'],'MXZ-60-19-v1')
        self.assertEqual(get_action_spec()['ACTION_SPEC_ID'],'A-16-v2')
        encoder=MotorLoadEncoder(2);torque=torch.tensor(TORQUE_LIMITS).expand(2,-1).clone()
        for step in range(25):value=encoder.update(torque,torch.ones(2,4)*4,torch.zeros(2,4),torch.ones(2,3),step)
        torch.testing.assert_close(value[:,:16],torch.ones(2,16),atol=1e-5,rtol=0)
        BlockageConfig(torque_on_nm=18.,torque_off_nm=17.)
        with self.assertRaises(ValueError):BlockageConfig(torque_on_nm=20.)

    def test_v2_config_is_idempotent_and_diagnostic_rewards_do_not_teach_world_height(self):
        from wheelleg_motor_load_v2.tasks import make_task
        from wheelleg_motor_load_v2 import apply_unified_actions,apply_motor_load_obs
        from wheelleg_unified.examples import make_example
        cfg=make_task(.03,4,True)
        first=[a.effort_limit for a in cfg.scene.entities['robot'].articulation.actuators]
        apply_unified_actions(cfg);apply_motor_load_obs(cfg)
        self.assertEqual(first,[a.effort_limit for a in cfg.scene.entities['robot'].articulation.actuators])
        self.assertEqual(first,[60.,60.,19.])
        self.assertEqual(set(cfg.rewards),{'actuator_effort','action_rate'})
        self.assertEqual([a.effort_limit for a in make_example().scene.entities['robot'].articulation.actuators],[40.,60.,15.])

    def inputs(self,n=2):
        torque=torch.zeros(n,16);torque[:,12:]=3.
        return torque,torch.full((n,4),4.),torch.zeros(n,4),torch.tensor([[.3,0.,0.]]*n)
    def test_persistent_stall_and_normalized_motor_meaning(self):
        encoder=MotorLoadEncoder(2);values=self.inputs()
        for step in range(20):out=encoder.update(*values,step)
        self.assertTrue(encoder.blocked.all())
        torch.testing.assert_close(out[:,12:16],torch.full((2,4),3./19.),atol=1e-5,rtol=0)
        torch.testing.assert_close(out[:,16:20],torch.full((2,4),.2))
        torch.testing.assert_close(out[:,20:],torch.ones(2,4))
        self.assertFalse(encoder.features[:,:12].any())
    def test_acceleration_transient_reverse_and_no_motion_do_not_lift_by_rule(self):
        encoder=MotorLoadEncoder(2);torque,target,speed,cmd=self.inputs()
        for step in range(4):encoder.update(torque,target,speed,cmd,step)
        self.assertFalse(encoder.blocked.any())
        speed[:]=4.
        for step in range(4,20):encoder.update(torque,target,speed,cmd,step)
        self.assertFalse(encoder.blocked.any())
        speed.zero_()
        for step in range(20,35):encoder.update(torque,target,speed,cmd,step)
        self.assertTrue(encoder.blocked.all())
        encoder.update(-torque,-target,speed,cmd,35)
        self.assertFalse(encoder.blocked.any())
        for step in range(36,55):encoder.update(-torque,-target,speed,cmd,step)
        self.assertTrue(encoder.blocked.all())
        encoder.update(-torque,-target,speed,torch.zeros_like(cmd),55)
        self.assertFalse(encoder.blocked.any())
    def test_spinning_wheel_or_instant_load_is_not_persistent_stall(self):
        encoder=MotorLoadEncoder(2);torque,target,speed,cmd=self.inputs()
        speed[:]=6.
        for step in range(20):encoder.update(torque,target,speed,cmd,step)
        self.assertFalse(encoder.blocked.any())
        encoder.reset();torque.zero_()
        for step in range(20):encoder.update(torque,target,speed.zero_(),cmd,step)
        self.assertFalse(encoder.blocked.any())
    def test_hysteresis_release_repeat_read_and_local_reset(self):
        encoder=MotorLoadEncoder(2);values=self.inputs()
        for step in range(20):encoder.update(*values,step)
        snapshot=encoder.features.clone();timer=encoder.on_timer.clone()
        for _ in range(5):torch.testing.assert_close(encoder.update(*values,19),snapshot)
        torch.testing.assert_close(timer,encoder.on_timer)
        encoder.reset(torch.tensor([0]));self.assertFalse(encoder.blocked[0].any());self.assertTrue(encoder.blocked[1].all())
        encoder.update(*values,19)
        self.assertFalse(encoder.blocked[0].any());self.assertTrue(encoder.blocked[1].all())
        values[2][:]=values[1]
        encoder.update(*values,20)
        self.assertTrue(encoder.blocked[1].all())
        encoder.update(*values,21)
        self.assertFalse(encoder.blocked.any())
    def test_invalid_data_does_not_update_detector(self):
        encoder=MotorLoadEncoder(2);values=list(self.inputs());before=encoder.features.clone()
        values[0][0,0]=float('nan')
        with self.assertRaises(ValueError):encoder.update(*values,0)
        torch.testing.assert_close(before,encoder.features);self.assertTrue((encoder.last==-1).all())
        values=list(self.inputs());values[1][:]=21.
        with self.assertRaises(ValueError):encoder.update(*values,0)
        values=list(self.inputs());encoder.update(*values,10)
        with self.assertRaises(ValueError):encoder.update(*values,9)
    def test_nonfinite_or_negative_configuration_rejected(self):
        for options in ({'control_dt':float('nan')},{'confirm_s':float('inf')},
                        {'torque_filter_hz':float('nan')},{'command_threshold':-.1}):
            with self.assertRaises(ValueError):BlockageConfig(**options)
    def test_default_thresholds_are_explicit_and_versioned(self):
        spec=get_motor_load_obs_spec();old=get_obs_spec()
        self.assertEqual((spec['actor_dim'],spec['critic_dim']),(370,373))
        self.assertEqual(spec['legacy_prefix']['hash'],old['hash'])
        self.assertEqual(old['hash'],'32e8deb3b065c8a3328746d8842bc66a88c457b5d45bd1ddd8dab9523953083a')
        self.assertEqual([f['slice'] for f in spec['fields'][-3:]],[[346,362],[362,366],[366,370]])
        changed=get_motor_load_obs_spec(BlockageConfig(torque_on_nm=2.))
        self.assertNotEqual(spec['hash'],changed['hash'])
        self.assertNotEqual(checkpoint_metadata()['action_contract_hash'],old_metadata()['action_contract_hash'])
    def test_hardware_repeated_sample_age_gap_and_missing_feedback(self):
        adapter=ExternalMotorFeedback()
        with self.assertRaises(FeedbackUnavailable):adapter.read(0.)
        torque=np.zeros(16,np.float32);torque[12:]=3.;target=np.ones(4,np.float32)*4;speed=np.zeros(4,np.float32)
        for step in range(20):adapter.submit(torque,target,speed,[.3,0,0],step*.02)
        np.testing.assert_array_equal(adapter.read(.38)[20:],1.)
        timer=adapter.encoder.on_timer.clone();adapter.submit(torque,target,speed,[.3,0,0],.38)
        torch.testing.assert_close(timer,adapter.encoder.on_timer)
        with self.assertRaises(FeedbackUnavailable):adapter.read(.50)
        with self.assertRaises(FeedbackUnavailable):adapter.read(.37)
        with self.assertRaises(ValueError):adapter.submit(torque,target,speed,[.3,0,0],.36)
        adapter.submit(torque,target,speed,[.3,0,0],.46)
        np.testing.assert_array_equal(adapter.read(.46)[20:],0.)
    def test_old_checkpoints_and_mislabeled_shapes_rejected(self):
        def data(metadata,actor,critic):
            return {'extras':metadata,'actor_state_dict':{'mlp.0.weight':torch.zeros(8,actor),'mlp.2.weight':torch.zeros(16,8)},
                'critic_state_dict':{'mlp.0.weight':torch.zeros(8,critic),'mlp.2.weight':torch.zeros(1,8)}}
        legacy=data(old_metadata(),346,349)
        with self.assertRaises(ValueError):validate_checkpoint(legacy)
        new=data(checkpoint_metadata(),370,373);validate_checkpoint(new)
        with self.assertRaises(ValueError):validate_old(new)
        new['actor_state_dict']['mlp.0.weight']=torch.zeros(8,346)
        with self.assertRaisesRegex(ValueError,'shape'):validate_checkpoint(new)
    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cpu_gpu_load_encoding_agrees(self):
        cpu=MotorLoadEncoder(2);gpu=MotorLoadEncoder(2,'cuda:0');values=self.inputs()
        for step in range(25):
            a=cpu.update(*values,step);b=gpu.update(*(v.cuda() for v in values),step)
            torch.testing.assert_close(a,b.cpu(),atol=1e-6,rtol=1e-5)

if __name__=='__main__':unittest.main()
