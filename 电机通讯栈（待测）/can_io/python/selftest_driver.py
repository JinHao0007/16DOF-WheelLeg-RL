"""驱动层自检：事务 + 参数门面，全部在 loopback + 假电机上跑，不需要硬件。

    python selftest_driver.py
"""

from __future__ import annotations

import threading
import time

from fake_motors_v2 import ParamFakeBus
from rs03_driver import RS03Driver, RS03Timeout, make_transport
from rs03_frame import Param
from transport.loopback import make_pair

TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


# ------------------------------------------------------------- 公共装置
class Bench:
    def __enter__(self):
        apps, peer = make_pair()
        self.bus = ParamFakeBus(peer, [1, 2])
        self._stop = threading.Event()

        def pump():
            while not self._stop.is_set():
                self.bus.pump()
                time.sleep(0.001)

        self._th = threading.Thread(target=pump, daemon=True)
        self._th.start()
        apps.open()
        peer.open()
        self.tr = apps
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._th.join(timeout=1)
        self.tr.close()


@test
def t_make_transport_loopback():
    tr = make_transport("loopback")
    assert tr is not None and hasattr(tr, "send")


@test
def t_enable_sets_fake_state():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        d.enable()
        time.sleep(0.02)
        b.bus.pump()
        assert b.bus.motors[1].enabled is True


@test
def t_write_mit_reaches_target():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        d.enable()
        for _ in range(20):
            d.write_mit(0.3, 0.0, kp=5.0, kd=1.0)
            b.bus.pump()
            time.sleep(0.002)
        assert abs(b.bus.motors[1].pos_cmd - 0.3) < 1e-3, b.bus.motors[1].pos_cmd


@test
def t_read_feedback_decodes_position():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        d.write_mit(0.0, 0.0, kp=0.0, kd=0.0)
        b.bus.pump()
        fb = d.read_feedback(timeout=0.2)
        assert fb.motor_id == 1
        assert abs(fb.pos) < 0.05


@test
def t_read_param_mech_pos():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        pv = d.read_param(Param.MECH_POS)
        assert pv.index == Param.MECH_POS
        assert abs(pv.as_f32()) < 0.05


@test
def t_read_param_u32_default_zero():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        assert d.read_param_u32(Param.CAN_TIMEOUT) == 0


@test
def t_write_param_u32_roundtrip():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        d.write_param_u32(Param.CAN_TIMEOUT, 20000)
        assert d.read_param_u32(Param.CAN_TIMEOUT) == 20000
        assert b.bus.motors[1].params[Param.CAN_TIMEOUT] == 20000.0


@test
def t_write_param_f32_roundtrip():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        d.write_param_f32(Param.LIMIT_TORQUE, 12.5)
        assert abs(d.read_param_f32(Param.LIMIT_TORQUE) - 12.5) < 1e-5


@test
def t_apply_protection_three_items():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        n = d.apply_protection(12.0, 20.0, 500)
        assert n == 3
        assert d.read_param_u32(Param.CAN_TIMEOUT) == 10000   # 500ms * 20 tick/ms
        assert abs(d.read_param_f32(Param.LIMIT_SPEED) - 20.0) < 1e-5


@test
def t_apply_protection_zero_timeout_disables():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        d.apply_protection(can_timeout_ms=0)
        assert d.read_param_u32(Param.CAN_TIMEOUT) == 0


@test
def t_read_version():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        assert d.read_version() == 0x00020200


@test
def t_timeout_on_wrong_id():
    with Bench() as b:
        d = RS03Driver(b.tr, 9, timeout=0.05, retries=1)
        t0 = time.monotonic()
        try:
            d.read_param(Param.MECH_POS)
            raise AssertionError("电机 9 不该有应答")
        except RS03Timeout:
            pass
        assert time.monotonic() - t0 < 0.5


@test
def t_set_zero_does_not_crash():
    with Bench() as b:
        d = RS03Driver(b.tr, 1)
        d.set_zero()
        b.bus.pump()
        time.sleep(0.02)
        assert b.bus.motors[1].zero_offset is not None


@test
def t_cli_scan_loopback():
    import rs03_cli

    rc = rs03_cli.main(["--transport", "loopback", "scan", "--ids", "1", "2"])
    assert rc == 0, rc


@test
def t_cli_info_loopback():
    import rs03_cli

    rc = rs03_cli.main(["--transport", "loopback", "--id", "1", "info"])
    assert rc == 0, rc


def main() -> int:
    failed = []
    t0 = time.monotonic()
    for fn in TESTS:
        try:
            fn()
            print("  [PASS] %s" % fn.__name__[2:])
        except Exception as exc:  # noqa: BLE001
            failed.append((fn.__name__, exc))
            print("  [FAIL] %s：%s" % (fn.__name__[2:], exc))
    dt = time.monotonic() - t0
    print("\n%d/%d 通过，用时 %.2f s" % (len(TESTS) - len(failed), len(TESTS), dt))
    if failed:
        for name, exc in failed:
            print("  - %s: %r" % (name, exc))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
