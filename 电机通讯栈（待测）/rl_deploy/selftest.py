"""rl_deploy 回归自测：覆盖"象限 III"修掉的 8 条 + 契约顺序/缩放开关。

运行：
    python selftest.py            # 全部
    python selftest.py -v         # 逐步

不依赖真硬件：只用 loopback + 假电机 + 04 标定模板。
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:  # noqa: BLE001
    pass

import yaml  # noqa: E402

from calibration import Calibration, CalibrationError, apply_to_contract, normalize_joint  # noqa: E402
from contract import Contract, default_contract_path  # noqa: E402
from control_loop import ControlLoop  # noqa: E402
from hardware import MotorBus, MotorReading, StaticImu  # noqa: E402
from obs_builder import ObsBuilder, RobotState  # noqa: E402
from policy import Policy  # noqa: E402
from safety import SafetyMonitor  # noqa: E402

TEMPLATE = os.path.join(os.path.dirname(HERE), "04_calibration_template.yaml")


def load_contract() -> Contract:
    return Contract.load(default_contract_path())


def make_state(gz: float = -1.0) -> RobotState:
    return RobotState(projected_gravity=[0.0, 0.0, gz], command=[0.0, 0.0, 0.0])


class OnePolicy(Policy):
    """恒定动作：腿 1.0、轮 0.5。"""

    name = "one"

    def act(self, obs):
        return [1.0] * 12 + [0.5] * 4


class T1_JointOrder(unittest.TestCase):
    """III-8：契约顺序必须由 joint_pairs() 单点决定。"""

    def test_pairs(self):
        c = load_contract()
        pairs = c.joint_pairs()
        self.assertEqual(len(pairs), 16)
        self.assertEqual(pairs[0], ("FR", "hip"))
        self.assertEqual(pairs[1], ("FR", "thigh"))
        self.assertEqual(pairs[12], ("FR", "wheel"))
        self.assertEqual([p[0] for p in pairs[12:]], ["FR", "FL", "RR", "RL"])

    def test_normalize_alias(self):
        for raw, want in [
            ("fl_hip", "FL.hip"),
            ("FR.calf", "FR.calf"),
            ("rr-knee", "RR.calf"),
            ("fl wheel", "FL.wheel"),
        ]:
            self.assertEqual(normalize_joint(raw), want)


class T2_CalibrationLoad(unittest.TestCase):
    """III-1：标定表真的被读进代码，而不是只躺在文档里。"""

    def setUp(self):
        self.c = load_contract()
        self.calib = Calibration.load(TEMPLATE)

    def test_summary_and_count(self):
        self.assertEqual(len(self.calib.motors), 16)
        self.assertIn("16dof-wheelleg-rs03", self.calib.summary())

    def test_ordered_matches_contract_order(self):
        entries = self.calib.ordered(self.c.joint_order, self.c.leg_joint_names)
        self.assertEqual([e.joint for e in entries][:3], ["FR.hip", "FR.thigh", "FR.calf"])
        self.assertEqual(entries[0].id, 5)
        self.assertEqual(entries[3].id, 1)  # FL.hip 在 can0 上是 1

    def test_ids_are_contract_order(self):
        ids = self.calib.ids(self.c.joint_order, self.c.leg_joint_names)
        self.assertEqual(ids, [5, 6, 7, 1, 2, 3, 5, 6, 7, 1, 2, 3, 8, 4, 8, 4])

    def test_blockers_list_all_unverified(self):
        blockers = self.calib.blockers(self.c.joint_order, self.c.leg_joint_names)
        self.assertTrue(blockers)
        self.assertTrue(any("meta.verified" in b for b in blockers))
        self.assertTrue(any("motors_verified" in b for b in blockers))
        # A 报告 P1-1：这些开关曾被门禁忽略
        for key in (
            "stand_pose_verified",
            "expected_bus_load_verified",
            "protection_verified",
            "min_bus_voltage_verified",
            "imu.verified",
        ):
            self.assertTrue(any(key in b for b in blockers), key)

    def test_multibus_refused(self):
        self.assertEqual(self.calib.buses(), ["can1", "can2"])  # can1=前腿, can2=后腿
        with self.assertRaises(CalibrationError):
            self.calib.require_single_bus()

    def test_duplicate_id_rejected(self):
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        raw["motors"][1]["id"] = raw["motors"][0]["id"]  # 同总线重复 ID
        with self.assertRaises(CalibrationError):
            Calibration(raw, "dup.yaml")

    def test_bad_joint_name(self):
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        raw["motors"][0]["joint"] = "xx_hip"
        with self.assertRaises(CalibrationError):
            Calibration(raw, "bad.yaml")


class T3_ContractOverride(unittest.TestCase):
    """III-1 收尾：填进去的值真的改变契约，且方向/零位参与计算。"""

    def setUp(self):
        self.c = load_contract()
        self.calib = Calibration.load(TEMPLATE)

    def test_default_pose_reordered_not_shifted(self):
        c2 = apply_to_contract(self.c, self.calib)
        # 契约第 0~2 是 FR：模板里 FR 是 +0.698 / -1.082（前腿）
        self.assertAlmostEqual(c2.default_dof_pos[0], 0.0, places=6)
        self.assertAlmostEqual(c2.default_dof_pos[1], 0.698132, places=6)
        self.assertAlmostEqual(c2.default_dof_pos[2], -1.082104, places=6)
        # 第 3~5 是 FL：+0.698 / -1.082
        self.assertAlmostEqual(c2.default_dof_pos[4], 0.698132, places=6)
        # 第 6~8 是 RR：后腿镜像 -0.698 / +1.082
        self.assertAlmostEqual(c2.default_dof_pos[7], -0.698132, places=6)
        self.assertAlmostEqual(c2.default_dof_pos[8], 1.082104, places=6)

    def test_default_stays_joint_frame_and_maps_to_bus(self):
        """dir/零位不再污染契约默认姿态；它们只在 MotorBus 编解码边界生效（IV-3）。"""
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        for m in raw["motors"]:
            m["dir"] = -1
            m["zero_offset"] = 0.1
        calib = Calibration(raw, "flip.yaml")
        c2 = apply_to_contract(self.c, calib)
        # 默认姿态保持关节系，与 dir 无关
        self.assertAlmostEqual(c2.default_dof_pos[1], 0.698132, places=6)
        d, z = calib.joint_maps(self.c.joint_order, self.c.leg_joint_names)
        self.assertEqual(len(d), 16)
        self.assertTrue(all(x == -1 for x in d))
        self.assertTrue(all(abs(x - 0.1) < 1e-9 for x in z))

    def test_bus_maps_motor_and_joint_frames(self):
        """写关节目标 0.3、dir=-1、zero=0.5 → 电机收到 -0.3+0.5；读回仍是 0.3。"""
        bus = MotorBus("loopback", ids=list(range(1, 17)),
                       direction=[-1] * 16, zero_offset=[0.5] * 16)
        bus.open()
        try:
            bus.enable_all()
            pos = [0.3] * 16
            for _ in range(400):
                bus.write(pos, [0.0] * 16, [60.0] * 16, [2.0] * 16)
                rd = bus.read()
            for i in range(16):
                self.assertAlmostEqual(rd.pos[i], 0.3, places=3)
        finally:
            bus.stop_all()
            bus.close()

    def test_scale_follows_motors_order(self):
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        raw["action"]["scale"] = [float(i) for i in range(16)]
        calib = Calibration(raw, "scale.yaml")
        c2 = apply_to_contract(self.c, calib)
        # YAML/motors 逐腿交错：第 4 项(索引 4)是 FR.hip → 契约第 0 位；索引 7 是 FR.wheel → 第 12
        self.assertAlmostEqual(c2.action_scale[0], 4.0, places=6)
        self.assertAlmostEqual(c2.action_scale[12], 7.0, places=6)


class T4_SafetyFreshness(unittest.TestCase):
    """III-6：fresh 永不清零的问题，改成"连续多少帧没收到"判定。"""

    def setUp(self):
        self.c = load_contract()
        self.mon = SafetyMonitor(self.c)

    def test_all_fresh_no_trip(self):
        r = MotorReading(fresh=[True] * 16, age_steps=[0] * 16)
        self.assertTrue(self.mon.check(make_state(), r).ok)

    def test_single_stale_trips(self):
        ages = [0] * 16
        ages[7] = self.mon.max_age_steps + 1
        r = MotorReading(fresh=[True] * 16, age_steps=ages)
        v = self.mon.check(make_state(), r)
        self.assertFalse(v.ok)
        self.assertIn("idx=[7]", v.reason)

    def test_stale_voltage_trips(self):
        # 第 4 轮：电压陈旧必须跳闸，但 1.5 s 阈值要晚于 guard 的 0.5 s 刷新
        r = MotorReading(age_steps=[0] * 16, bus_voltage=22.4,
                         bus_voltage_steps=self.mon.max_voltage_age_steps + 1)
        v = self.mon.check(make_state(), r)
        self.assertFalse(v.ok)
        self.assertIn("未刷新", v.reason)

    def test_fresh_voltage_ok(self):
        r = MotorReading(age_steps=[0] * 16, bus_voltage=22.4, bus_voltage_steps=30)
        self.assertTrue(self.mon.check(make_state(), r).ok)

    def test_all_dead_trips(self):
        r = MotorReading(age_steps=[self.mon.max_age_steps + 1] * 16)
        v = self.mon.check(make_state(), r)
        self.assertFalse(v.ok)
        self.assertIn("所有电机", v.reason)

    def test_first_frame_not_false_trip(self):
        r = MotorReading(age_steps=[1] * 16)
        self.assertTrue(self.mon.check(make_state(), r).ok)

    def test_loopback_ages_reset(self):
        bus = MotorBus("loopback", ids=list(range(1, 17)))
        bus.open()
        try:
            bus.enable_all()
            for _ in range(3):
                reading = bus.read()
            self.assertEqual(reading.age_steps, [0] * 16)
            self.assertTrue(all(reading.fresh))
        finally:
            bus.stop_all()
            bus.close()

    def test_dead_bus_increments_age(self):
        bus = MotorBus("loopback", ids=list(range(1, 17)))
        bus.open()
        try:
            bus._fakes[0] = None  # 模拟总线断：不推进假电机（v0.9 多总线按线存）
            for _ in range(5):
                reading = bus.read()
            self.assertEqual(max(reading.age_steps), 5)
        finally:
            bus.close()


class T5_ScaleAndNormalizeSwitches(unittest.TestCase):
    """III-2 / III-3：两个 inside_graph 开关必须真的有消费者。"""

    def setUp(self):
        self.c = load_contract()

    def _run(self, contract, steps: int = 5):
        bus = MotorBus("loopback", ids=list(range(1, 17)))
        bus.open()
        try:
            bus.enable_all()
            loop = ControlLoop(contract, OnePolicy(), bus, StaticImu(), soft_start=False)
            for _ in range(steps):
                result = loop.step()
            return result
        finally:
            bus.stop_all()
            bus.close()

    def test_scale_outside_graph(self):
        c = self.c
        r = self._run(c)
        for i in range(12):
            self.assertAlmostEqual(
                r.target_pos[i], c.default_dof_pos[i] + c.action_scale[i] * 1.0, places=6
            )
        for i in range(12, 16):
            self.assertAlmostEqual(r.target_vel[i], c.action_scale[i] * 0.5, places=6)

    def test_scale_inside_graph(self):
        c = self.c.with_overrides(action_scale_inside_graph=True)
        r = self._run(c)
        for i in range(12):
            self.assertAlmostEqual(r.target_pos[i], c.default_dof_pos[i] + 1.0, places=6)
        for i in range(12, 16):
            self.assertAlmostEqual(r.target_vel[i], 0.5, places=6)

    def test_normalize_outside_graph(self):
        mean = [0.0] * self.c.obs_dim
        std = [1.0] * self.c.obs_dim
        mean[0] = 10.0
        std[0] = 2.0
        c = self.c.with_overrides(normalized_inside_graph=False, obs_mean=mean, obs_std=std)
        obs = ObsBuilder(c).build(RobotState(), [0.0] * 16)
        # 第 0 维 = gyro[0]*0.25 = 0 → (0-10)/2 = -5
        self.assertAlmostEqual(obs[0], -5.0, places=6)

    def test_normalize_inside_graph_untouched(self):
        c = self.c.with_overrides(normalized_inside_graph=True)
        obs = ObsBuilder(c).build(RobotState(), [0.0] * 16)
        self.assertAlmostEqual(obs[0], 0.0, places=6)

    def test_contract_rejects_double_normalize(self):
        with self.assertRaises(ValueError):
            self.c.with_overrides(
                normalized_inside_graph=True, obs_mean=[0.0] * self.c.obs_dim,
                obs_std=[1.0] * self.c.obs_dim,
            )

    # ---------------------------------------------------------------- v3 布局
    def test_load_v3_layout(self):
        c = self.c
        self.assertEqual(c.version, "U-346-Load-v3")
        self.assertEqual(c.base_dim, 53)
        self.assertEqual(c.perception_dim, 273)
        self.assertEqual(c.tail_dim, 20)
        self.assertEqual(c.obs_dim, 346)
        segs = {s.name: s for s in c.tail_segments}
        self.assertEqual(segs["motor_torque_leg"].offset, 326)
        self.assertEqual(segs["motor_torque_wheel"].offset, 338)
        self.assertEqual(segs["wheel_speed_target"].offset, 342)
        self.assertAlmostEqual(segs["motor_torque_leg"].scale, 1.0 / 60.0, places=6)

    def test_obs_fills_load_tail_and_scan_zero(self):
        st = RobotState(
            motor_torque=[60.0] * 12 + [19.0] * 4,
            wheel_speed_target=[10.0, -10.0, 20.0, 0.0],
        )
        obs = ObsBuilder(self.c).build(st, [0.0] * 16)
        self.assertEqual(len(obs), 346)
        self.assertEqual(sum(abs(v) for v in obs[53:326]), 0.0)   # 无 ODIN 时高度图占位
        for i in range(12):
            self.assertAlmostEqual(obs[326 + i], 1.0, places=6)
        for i in range(4):
            self.assertAlmostEqual(obs[338 + i], 1.0, places=6)
        self.assertAlmostEqual(obs[342], 0.5, places=6)
        self.assertAlmostEqual(obs[343], -0.5, places=6)
        self.assertAlmostEqual(obs[344], 1.0, places=6)    # 20 rad/s × 0.05

    def test_torque_clip_and_lpf(self):
        b = ObsBuilder(self.c)
        obs = b.build(RobotState(motor_torque=[300.0] * 12 + [-100.0] * 4), [0.0] * 16)
        self.assertAlmostEqual(obs[326], 1.0, places=6)     # 5.0 → 夹到 ±1
        self.assertAlmostEqual(obs[338], -1.0, places=6)
        # 8 Hz 低通：第二帧力矩归零后仍保留约 1-alpha 的上一帧值
        b2 = ObsBuilder(self.c)
        b2.build(RobotState(motor_torque=[30.0] * 16), [0.0] * 16)
        obs2 = b2.build(RobotState(), [0.0] * 16)
        self.assertGreater(obs2[326], 0.1)
        self.assertLess(obs2[326], 0.5)


class T6_EndToEndLoopback(unittest.TestCase):
    """闭环：按契约顺序喂 16 个唯一 ID，反馈必须全部更新（III-1/III-8 的联合验证）。"""

    def test_all_joints_feedback(self):
        bus = MotorBus("loopback", ids=list(range(1, 17)))
        bus.open()
        try:
            bus.enable_all()
            loop = ControlLoop(load_contract(), OnePolicy(), bus, StaticImu(), soft_start=False)
            for _ in range(30):
                loop.step()
            reading = bus.read()
            self.assertEqual(reading.age_steps, [0] * 16)
            self.assertTrue(all(seq > 0 for seq in bus.seq()))
        finally:
            bus.stop_all()
            bus.close()



class T12_Wrapper(unittest.TestCase):
    """第 8 轮 P0/P1：步内异常必须被兜住，且产物能被 logger 正常落盘。"""

    def test_exception_becomes_hold_and_loggable(self):
        from logger import make_row

        bus = MotorBus("loopback", ids=list(range(1, 17)))
        bus.open()
        try:
            bus.enable_all()
            loop = ControlLoop(load_contract(), OnePolicy(), bus,
                               StaticImu(available=True), soft_start=False)
            for _ in range(3):
                loop.step()
            orig = bus.read

            def boom():
                raise OSError("CAN 掉线")

            bus.read = boom
            try:
                res = loop.step()
            finally:
                bus.read = orig
            self.assertEqual(res.phase, "hold")
            self.assertIn("内部异常", res.safety)
            self.assertTrue(loop.holding)
            self.assertIn("CAN 掉线", res.safety)
            row = make_row(res, loop.last_reading, loop.last_state, loop.command, res.kp_leg)
            self.assertEqual(len(row), 112)
        finally:
            bus.stop_all()
            bus.close()


class T12b_TransportDrop(unittest.TestCase):
    """第 9 轮 P2：真实掉线是 recv 返回 []（反馈变旧），不是 read 抛异常。"""

    def test_stale_readings_become_feedback_timeout(self):
        from dataclasses import replace

        bus = MotorBus("loopback", ids=list(range(1, 17)))
        bus.open()
        try:
            bus.enable_all()
            loop = ControlLoop(load_contract(), OnePolicy(), bus,
                               StaticImu(available=True), soft_start=False)
            for _ in range(3):
                loop.step()
            base = loop.last_reading
            orig = bus.read
            n = [0]

            def stale():
                n[0] += 1
                return replace(base, age_steps=[a + n[0] for a in base.age_steps])

            bus.read = stale
            try:
                res = None
                for _ in range(30):
                    res = loop.step()
                    if loop.holding:
                        break
            finally:
                bus.read = orig
            self.assertTrue(loop.holding)
            self.assertEqual(res.phase, "hold")
            self.assertIn("反馈超时", res.safety or "")
        finally:
            bus.stop_all()
            bus.close()


class T13_Round10(unittest.TestCase):
    """第 10 轮逻辑终审：锁存不被覆盖、发送失败报 kp=0、读失败也写日志。"""

    def test_nonrecoverable_latch_not_overwritten_by_timeout(self):
        from dataclasses import replace

        bus = MotorBus("loopback")
        bus.open()
        bus.enable_all()
        try:
            loop = ControlLoop(load_contract(), OnePolicy(), bus,
                               StaticImu(available=True), soft_start=False)
            for _ in range(3):
                loop.step()
            loop.holding = True
            loop._latch = "姿态异常：倾角 80°（max_tilt_z=-0.3）"
            base = loop.last_reading
            orig = bus.read
            k = [0]

            def stale():
                k[0] += 1
                return replace(base, age_steps=[a + k[0] for a in base.age_steps])

            bus.read = stale
            try:
                for _ in range(20):
                    loop.step()
            finally:
                bus.read = orig
            self.assertIn("姿态", loop._latch)
            for _ in range(15):
                loop.step()
            self.assertTrue(loop.holding, "不可恢复锁存被自动放行了")
        finally:
            bus.stop_all()
            bus.close()

    def test_send_failure_reports_zero_kp(self):
        bus = MotorBus("loopback")
        bus.open()
        bus.enable_all()
        orig = bus.write
        calls = [0]

        def flaky(pos, vel, kp, kd):
            calls[0] += 1
            if calls[0] == 1:
                return 15
            return orig(pos, vel, kp, kd)

        bus.write = flaky
        try:
            loop = ControlLoop(load_contract(), OnePolicy(), bus,
                               StaticImu(available=True), soft_start=False)
            loop._phase, loop._phase_t = "boot", 0.0
            r = loop.step()
        finally:
            bus.stop_all()
            bus.close()
        self.assertEqual(r.phase, "hold")
        self.assertAlmostEqual(r.kp_leg, 0.0, places=6)

    def test_log_rows_when_first_read_fails(self):
        import os
        import tempfile

        from logger import CsvLogger

        bus = MotorBus("loopback")
        bus.open()
        bus.enable_all()
        try:
            loop = ControlLoop(load_contract(), OnePolicy(), bus,
                               StaticImu(available=True), soft_start=False)
            bus.read = lambda: (_ for _ in ()).throw(OSError("USB-CAN 掉线"))
            path = os.path.join(tempfile.gettempdir(), "rc_log_first_read_fail.csv")
            lg = CsvLogger(path)
            loop.run(3, logger=lg, printer=lambda *_: None)
            lg.close()
            lines = open(path, encoding="utf-8").read().splitlines()
        finally:
            bus.stop_all()
            bus.close()
        self.assertEqual(len(lines), 4)   # 表头 + 3 行


class BigPolicy(Policy):
    """超大动作：验限幅链路（相对默认姿态的偏离 / 机械行程 / 轮速上限）。"""

    name = "big"

    def act(self, obs):
        return [10.0] * 16


class FlippableImu:
    """可切换"翻倒/正常"的假 IMU（验安全恢复必须重新爬坡）。"""

    def __init__(self) -> None:
        self.bad = False

    def read(self):
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.5 if self.bad else -1.0]


class T7_LimitsAndTiming(unittest.TestCase):
    """第二轮复核：软起动单源、三个限幅、恢复重爬坡、反馈超时 500 ms。"""

    def _bus(self):
        bus = MotorBus("loopback", ids=list(range(1, 17)))
        bus.open()
        bus.enable_all()
        self.addCleanup(bus.close)
        self.addCleanup(bus.stop_all)
        return bus

    def test_startup_single_source(self):
        c = load_contract()
        self.assertEqual(c.startup["hold_s"], 0.4)
        self.assertEqual(c.startup["ramp_s"], 1.5)
        loop = ControlLoop(c, OnePolicy(), self._bus(), StaticImu())  # soft_start=True
        self.assertEqual(loop.phase_at(0.1), "boot")
        self.assertEqual(loop.phase_at(1.0), "ramp")
        self.assertEqual(loop.phase_at(2.0), "run")

    def test_target_offset_joint_limits_and_wheel_clamp(self):
        c = apply_to_contract(load_contract(), Calibration.load(TEMPLATE))
        c = c.with_overrides(joint_limits={"FR.hip": [-0.2, 0.2]})
        loop = ControlLoop(c, BigPolicy(), self._bus(), StaticImu(), soft_start=False)
        loop._phase, loop._phase_t = "run", 0.0  # 直接进 RUN
        r = loop.step()
        # FR.hip：offset=0.125*10=1.25（<2.4）→ 目标 1.25 → 机械行程裁到 0.2
        self.assertAlmostEqual(r.target_pos[0], 0.2, places=6)
        # FR.thigh：offset=0.25*10=2.5 → 先裁到 2.4 → 0.698+2.4=3.098 → 行程 2.60
        self.assertAlmostEqual(r.target_pos[1], 2.60, places=6)
        # 轮：5*10=50 → 裁到 max_wheel_vel=9.0（22.4 V 供电下的物理上限）
        for i in range(12, 16):
            self.assertAlmostEqual(r.target_vel[i], 9.0, places=6)

    def test_recovery_reenters_ramp(self):
        imu = FlippableImu()
        loop = ControlLoop(load_contract(), OnePolicy(), self._bus(), imu, soft_start=True)
        loop._phase, loop._phase_t = "run", 0.0
        imu.bad = True
        loop.step()
        self.assertTrue(loop.holding)
        self.assertEqual(loop.last_state.projected_gravity[2], 0.5)
        # 姿态类跳闸不可自动恢复（真机上"躺倒"不该被两帧好数据放行），必须先 reset()
        imu.bad = False
        loop.step()
        self.assertTrue(loop.holding)
        loop.reset()
        r = loop.step()
        self.assertFalse(loop.holding)
        # P0-2：恢复首帧必须还在 ramp（50*0.125=6.25），不能直接满刚度
        self.assertLessEqual(r.kp_leg, 50.0 * 0.125 + 1e-6)
        self.assertEqual(loop._phase, "boot")  # reset 后先回 boot 保持，再重新爬坡

    def test_nonfinite_action_zeroed(self):
        class NanPolicy(Policy):
            name = "nan"

            def act(self, obs):
                return [float("nan")] * 16

        loop = ControlLoop(load_contract(), NanPolicy(), self._bus(), StaticImu(), soft_start=False)
        loop._phase, loop._phase_t = "run", 0.0
        r = loop.step()
        self.assertEqual(r.target_pos, loop.contract.default_dof_pos)
        self.assertEqual(r.target_vel[12:], [0.0] * 4)
        self.assertIn("NaN", r.safety)

    def test_motor_timeout_is_500ms(self):
        c = load_contract()
        self.assertEqual(c.safety["motor_timeout_steps"], 25)
        self.assertEqual(SafetyMonitor(c).max_age_steps, 25)

    def test_calib_limits_merged_contract_wins(self):
        c = load_contract()
        calib = Calibration.load(TEMPLATE)
        ov = calib.contract_overrides(c.joint_order, c.leg_joint_names)
        self.assertIn("joint_limits", ov)
        self.assertEqual(ov["joint_limits"]["FR.hip"], [-1.30, 0.69])
        self.assertEqual(ov["joint_limits"]["RR.hip"], [-1.30, 0.69])
        self.assertEqual(ov["joint_limits"]["FL.hip"], [-0.69, 1.30])
        self.assertEqual(ov["joint_limits"]["RL.hip"], [-0.69, 1.30])
        # thigh/calf 在 URDF 里是"前(FR,FL)/后(RL,RR)"分组，与 hip 的左右分组不同
        self.assertEqual(ov["joint_limits"]["FR.thigh"], [-2.30, 2.60])
        self.assertEqual(ov["joint_limits"]["FL.thigh"], [-2.30, 2.60])
        self.assertEqual(ov["joint_limits"]["RL.thigh"], [-2.60, 2.30])
        self.assertEqual(ov["joint_limits"]["RR.thigh"], [-2.60, 2.30])
        self.assertEqual(ov["joint_limits"]["FR.calf"], [-2.73, 2.62])
        self.assertEqual(ov["joint_limits"]["FL.calf"], [-2.73, 2.62])
        self.assertEqual(ov["joint_limits"]["RL.calf"], [-2.62, 2.73])
        self.assertEqual(ov["joint_limits"]["RR.calf"], [-2.62, 2.73])
        self.assertNotIn("leg_kd", ov)  # 增益以契约为准
        self.assertNotIn("policy_hz", ov)
        c2 = apply_to_contract(c, calib)
        self.assertEqual(c2.leg_kd, c.leg_kd)
        self.assertEqual(c2.policy_hz, c.policy_hz)


class T9_Round3(unittest.TestCase):
    def test_can_timeout_tick_unit(self):
        """0x7028 是 uint32、单位 50µs/tick（20 tick = 1ms）：22ms → 440 tick；1s → 20000。"""
        from rs03_frame import encode_write_param_u32, Param
        _, d = encode_write_param_u32(7, Param.CAN_TIMEOUT, 440)
        self.assertEqual(int.from_bytes(d[4:8], "little"), 440)
        self.assertEqual(len(d), 8)
        # 与硬件层换算一致：ms*20，钳到 0..20000
        for ms, want in ((22, 440), (1000, 20000), (0, 0), (5000, 20000)):
            self.assertEqual(max(0, min(20000, int(round(ms * 20.0)))), want)

    """A 报告 P1-2 / P1-4：电机侧限幅真的下发、--force-unverified 真的降刚度。"""

    def test_apply_protection_sends_three_frames_per_motor(self):
        bus = MotorBus("loopback")
        bus.open()
        try:
            n = bus.apply_protection(torque_nm=20.0, speed_rads=20.0, can_timeout_ms=0)
        finally:
            bus.close()
        self.assertEqual(n, 48)  # 16 电机 x 3 帧

    def test_apply_protection_skips_none(self):
        bus = MotorBus("loopback")
        bus.open()
        try:
            self.assertEqual(bus.apply_protection(), 0)
        finally:
            bus.close()

    def test_kp_cap_bounds_run_kp(self):
        # 第 9 轮：StepResult 现在如实报"实际发出的 kp"，所以必须真开总线
        # （未开总线 write 返回 0 → 会正确报 hold/kp=0，不再是旧行为）。
        bus = MotorBus("loopback")
        bus.open()
        bus.enable_all()
        try:
            loop = ControlLoop(load_contract(), OnePolicy(), bus, StaticImu(),
                               soft_start=False, kp_cap=10.0)
            loop._phase, loop._phase_t = "run", 0.0
            r = loop.step()
        finally:
            bus.stop_all()
            bus.close()
        self.assertAlmostEqual(r.kp_leg, 10.0, places=6)

    def test_kp_cap_none_keeps_contract_kp(self):
        bus = MotorBus("loopback")
        bus.open()
        bus.enable_all()
        try:
            loop = ControlLoop(load_contract(), OnePolicy(), bus, StaticImu(),
                               soft_start=False)
            loop._phase, loop._phase_t = "run", 0.0
            r = loop.step()
        finally:
            bus.stop_all()
            bus.close()
        self.assertAlmostEqual(r.kp_leg, 50.0, places=6)


class T10_MixedMotors(unittest.TestCase):
    """12×RS03 腿 + 4×RS02 轮：逐台量程，不能张冠李戴。"""

    def test_motor_models_follow_calibration(self):
        c = load_contract()
        calib = Calibration.load(TEMPLATE)
        models = calib.motor_models(c.joint_order, c.leg_joint_names)
        self.assertEqual(len(models), 16)
        self.assertEqual(models[:12], ["rs-03"] * 12)
        self.assertEqual(models[12:], ["rs-02"] * 4)

    def test_bus_accepts_per_motor_limits(self):
        from rs03_frame import RS02, RS03
        bus = MotorBus("loopback", limits=[RS03] * 12 + [RS02] * 4)
        bus.open()
        try:
            # 逐台表必须真的落到对应电机上（只测"能跑"会漏掉张冠李戴）
            self.assertIs(bus._limits[0], RS03)
            self.assertIs(bus._limits[13], RS02)
            self.assertIs(bus._fakes[0].motors[bus.ids[14]].limits, RS02)
            self.assertIs(bus._fakes[0].motors[bus.ids[3]].limits, RS03)
            # 轮目标 3 rad/s：用 RS02 表编码、RS02 表解码，读回必须量纲正确
            bus.enable_all()
            vel = [0.0] * 12 + [3.0] * 4
            kd = [0.0] * 12 + [2.0] * 4
            # 第 4 轮：假电机改成"每次 pump 只积分一次"，收敛变慢，步数放到 200
            for _ in range(200):
                bus.write([0.0] * 16, vel, [0.0] * 16, kd)
                bus.read()
            last = bus.read()
            for i in (12, 13, 14, 15):
                self.assertAlmostEqual(last.vel[i], 3.0, delta=0.5)
        finally:
            bus.close()

    def test_bus_rejects_wrong_length_limits(self):
        from rs03_frame import RS03
        with self.assertRaises(ValueError):
            MotorBus("loopback", limits=[RS03] * 12)

    def test_bus_default_all_rs03(self):
        bus = MotorBus("loopback")
        self.assertEqual(len(bus._limits), 16)
        self.assertTrue(all(lb is bus._limits[0] for lb in bus._limits))

    def test_calibration_rejects_unknown_model(self):
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        raw["motors"][0]["model"] = "rs-99"
        with self.assertRaises(CalibrationError):
            Calibration(raw, "badmodel.yaml")

    def test_protection_wheel_torque_list(self):
        bus = MotorBus("loopback")
        bus.open()
        try:
            torques = [20.0] * 12 + [15.0] * 4
            n = bus.apply_protection(torque_nm=torques, speed_rads=12.0, can_timeout_ms=0)
            self.assertEqual(n, 48)
        finally:
            bus.close()

    def test_protection_list_must_be_16(self):
        bus = MotorBus("loopback")
        bus.open()
        try:
            with self.assertRaises(ValueError):
                bus.apply_protection(torque_nm=[20.0] * 12)
        finally:
            bus.close()

    def test_protection_list_none_rejected(self):
        bus = MotorBus("loopback")
        bus.open()
        try:
            bad = [20.0] * 15 + [None]
            with self.assertRaises(ValueError):
                bus.apply_protection(torque_nm=bad)
        finally:
            bus.close()


class T11_Round1A(unittest.TestCase):
    """A 报告（完整性）第 1 轮回归：production 路径与门禁。"""

    def _c(self):
        return load_contract()

    def _pairs(self):
        return list(self._c().joint_pairs())

    def test_build_protection_splits_wheels(self):
        from protection import build_protection

        tq, sp, to, need = build_protection(
            {"torque_nm": 20.0, "wheel_torque_nm": 15.0, "speed_rads": 12.0},
            self._pairs(), 500,
        )
        self.assertEqual(tq[:12], [20.0] * 12)
        self.assertEqual(tq[12:], [15.0] * 4)
        self.assertEqual((sp, to, need), (12.0, 500, 48))

    def test_build_protection_rejects_wheel_only(self):
        from protection import build_protection

        with self.assertRaises(ValueError):
            build_protection({"wheel_torque_nm": 15.0}, self._pairs(), 0)

    def test_build_protection_rejects_bad_list(self):
        from protection import build_protection

        with self.assertRaises(ValueError):
            build_protection({"torque_nm": [20.0] * 12}, self._pairs(), 0)

    def test_mixed_models_skip_encoding_blocker(self):
        c = self._c()
        calib = Calibration.load(TEMPLATE)
        models = calib.motor_models(c.joint_order, c.leg_joint_names)
        mixed = " ".join(calib.blockers(c.joint_order, c.leg_joint_names, models=models))
        same = " ".join(calib.blockers(c.joint_order, c.leg_joint_names))
        self.assertNotIn("encoding_verified", mixed)
        self.assertIn("encoding_verified", same)

    def test_wheel_30_proves_per_motor_table(self):
        # 误用 RS03 表时 30 rad/s 会被钳到 20；RS02 表才能到 30
        from rs03_frame import RS02, RS03

        bus = MotorBus("loopback", limits=[RS03] * 12 + [RS02] * 4)
        bus.open()
        try:
            bus.enable_all()
            vel = [0.0] * 12 + [30.0] * 4
            kd = [0.0] * 12 + [3.0] * 4
            for _ in range(80):
                bus.write([0.0] * 16, vel, [0.0] * 16, kd)
                bus.read()
            last = bus.read()
            for i in (12, 13, 14, 15):
                self.assertGreater(last.vel[i], 25.0)
        finally:
            bus.close()

    def test_rs02_wheel_requires_wheel_torque(self):
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        raw["limits"]["protection"].pop("wheel_torque_nm")
        with self.assertRaises(CalibrationError):
            Calibration(raw, "noprot.yaml")

    def test_rs02_only_on_wheels(self):
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        raw["motors"][0]["model"] = "rs-02"
        with self.assertRaises(CalibrationError):
            Calibration(raw, "badleg.yaml")

    def test_protection_verified_is_top_level(self):
        raw = yaml.safe_load(open(TEMPLATE, encoding="utf-8"))
        self.assertIn("protection_verified", raw["limits"])
        self.assertNotIn("protection_verified", raw["limits"]["protection"])


class T14_MultiBus(unittest.TestCase):
    """v0.9.0：16 个关节分布在 can1 + can2 两条总线上（每条线各自 1..8，ID 可跨线重复）。"""

    def _bus(self):
        ids = [5, 6, 7, 1, 2, 3, 5, 6, 7, 1, 2, 3, 8, 4, 8, 4]
        bus_of = [0] * 6 + [1] * 6 + [0, 0, 1, 1]
        return MotorBus(["loopback:can1", "loopback:can2"], ids=ids, bus_of=bus_of)

    def test_all_16_feedback_across_two_buses(self):
        bus = self._bus()
        bus.open()
        try:
            self.assertEqual(bus.bus_count(), 2)
            self.assertEqual(bus.enable_all(), 16)
            reading = bus.read()
            for _ in range(20):
                if all(reading.fresh):
                    break
                bus.write([0.0] * 16, [0.0] * 16, [0.0] * 16, [0.0] * 16)
                reading = bus.read()
            self.assertTrue(all(reading.fresh), reading.fresh)
            self.assertIn("2 条总线", bus.stats())
        finally:
            bus.close()

    def test_multi_spec_requires_bus_of(self):
        with self.assertRaises(ValueError):
            MotorBus(["loopback:a", "loopback:b"])

    def test_bus_of_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            MotorBus(["loopback:a", "loopback:b"], bus_of=[0] * 15 + [2])

    def test_same_id_within_one_bus_gets_synthetic(self):
        # 同一条 loopback 线内 id 撞号：自动改造成仿真唯一 id，16 台仍都能反馈
        bus = MotorBus("loopback", ids=[1] * 16)
        bus.open()
        try:
            self.assertEqual(len(set(bus.ids)), 16)
            bus.enable_all()
            reading = bus.read()
            for _ in range(20):
                if all(reading.fresh):
                    break
                bus.write([0.0] * 16, [0.0] * 16, [0.0] * 16, [0.0] * 16)
                reading = bus.read()
            self.assertTrue(all(reading.fresh), reading.fresh)
        finally:
            bus.close()

    def test_send_failure_counted_per_bus(self):
        bus = self._bus()
        bus.open()
        try:
            bus._transports[1].close()  # can2 断：只有 can2 上的 8 个关节发不出去
            sent = bus.write([0.0] * 16, [0.0] * 16, [0.0] * 16, [0.0] * 16)
            self.assertEqual(sent, 8)
            self.assertEqual(bus._tx_errors, 8)
        finally:
            bus.close()

    def test_parse_buses_and_calibration_bus_map(self):
        from run_demo import parse_buses

        self.assertEqual(parse_buses("loopback"), [("loopback", "loopback")])
        self.assertEqual([n for n, _ in parse_buses("socketcan:can1,socketcan:can2")],
                         ["can1", "can2"])
        self.assertEqual([n for n, _ in parse_buses("can1=dm:COM3,can2=dm:COM5")],
                         ["can1", "can2"])
        c = Contract.load(default_contract_path())
        calib = Calibration.load(TEMPLATE)
        self.assertEqual(calib.bus_map(c.joint_order, c.leg_joint_names),
                         ["can1"] * 6 + ["can2"] * 6 + ["can1", "can1", "can2", "can2"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
