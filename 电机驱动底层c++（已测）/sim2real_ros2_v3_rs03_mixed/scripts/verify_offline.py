#!/usr/bin/env python3
"""Zero-dependency offline verifier for sim2real_ros2_v3_rs03_mixed.

Runs on Windows (`py -3`) or Linux (`python3`) to verify:
  1. robstride_protocol.hpp defines exact RS03 & RS02 limits and golden encode vectors
  2. deployment_contract.hpp matches 12x RS03 legs + 4x RS02 wheels and exact bus/ID map
  3. hardware_bridge_node.cpp has NO stale hardcoded RS02 MIT limits (44.0 / 17.0 / 500.0 / 1.22)
  4. runtime.yaml & deployment_contract.yaml include the mixed RS03/RS02 configuration
  5. motor_bench_tester.cpp & test_robstride_protocol.cpp share robstride_protocol.hpp
  6. build_and_test.sh uses pure Linux LF endings (no CRLF)
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FAILED = 0


def check(cond: bool, msg: str) -> None:
    global FAILED
    if cond:
        print(f"[PASS] {msg}")
    else:
        print(f"[FAIL] {msg}")
        FAILED += 1


def float_to_u16(x: float, x_min: float, x_max: float) -> int:
    if not math.isfinite(x):
        return float_to_u16(0.0, x_min, x_max) if (x_min < 0.0 < x_max) else 0
    clamped = max(x_min, min(x_max, x))
    # Match C++ std::lround (round half away from zero) for non-negative values
    return max(0, min(65535, int(math.floor((clamped - x_min) / (x_max - x_min) * 65535.0 + 0.5))))


def main() -> int:
    proto = (ROOT / "src/sim2real_common/include/sim2real_common/robstride_protocol.hpp").read_text(encoding="utf-8")
    contract = (ROOT / "src/sim2real_common/include/sim2real_common/deployment_contract.hpp").read_text(encoding="utf-8")
    hw_hpp = (ROOT / "src/sim2real_hw/include/sim2real_hw/hardware_bridge_node.hpp").read_text(encoding="utf-8")
    hw_cpp = (ROOT / "src/sim2real_hw/src/hardware_bridge_node.cpp").read_text(encoding="utf-8")
    runtime_yaml = (ROOT / "src/sim2real_bringup/config/runtime.yaml").read_text(encoding="utf-8")
    contract_yaml = (ROOT / "src/sim2real_bringup/config/deployment_contract.yaml").read_text(encoding="utf-8")
    tester = (ROOT / "src/sim2real_hw/src/motor_bench_tester.cpp").read_text(encoding="utf-8")
    utest = (ROOT / "src/sim2real_hw/test/test_robstride_protocol.cpp").read_text(encoding="utf-8")
    u346_hpp = (ROOT / "src/sim2real_common/include/sim2real_common/u346_policy_contract.hpp").read_text(encoding="utf-8")
    u346_test = (ROOT / "src/sim2real_hw/test/test_u346_contract.cpp").read_text(encoding="utf-8")
    rt_hpp = (ROOT / "src/sim2real_runtime/include/sim2real_runtime/policy_runtime_node.hpp").read_text(encoding="utf-8")
    rt_cpp = (ROOT / "src/sim2real_runtime/src/policy_runtime_node.cpp").read_text(encoding="utf-8")
    hscan_py_bytes = (ROOT / "src/sim2real_runtime/src/mid360_height_scan_node.py").read_bytes()
    hscan_py = hscan_py_bytes.decode("utf-8")
    cmake = (ROOT / "src/sim2real_hw/CMakeLists.txt").read_text(encoding="utf-8")
    sh_bytes = (ROOT / "scripts/build_and_test.sh").read_bytes()
    sh_text = sh_bytes.decode("utf-8")

    # 1. RS03 & RS02 protocol constants
    check("12.57," in proto and "20.0," in proto and "60.0," in proto and "5000.0," in proto and "100.0," in proto and "2.36f," in proto,
          "robstride_protocol.hpp contains exact RS03 limits (12.57 / 20 / 60 / 5000 / 100 / Kt=2.36)")
    check("4.0 * kPi," in proto and "44.0," in proto and "17.0," in proto and "500.0," in proto and "5.0," in proto and "1.22f," in proto,
          "robstride_protocol.hpp contains exact RS02 limits (4*pi / 44 / 17 / 500 / 5 / Kt=1.22)")
    check("std::isfinite(x)" in proto, "robstride_protocol.hpp guards floatToUint16 against NaN/Inf")
    check("extractMotorId" in proto and "(ext_id >> 8) & 0xFFu" in proto,
          "robstride_protocol.hpp extracts RX motor_id from Bit15~8")
    check("encodeEnableFrame" in proto and "f.data.fill(0);" in proto,
          "robstride_protocol.hpp Type 3 ENABLE payload is all zeros")

    # Golden vector math sanity check (matches test_robstride_protocol.cpp)
    check(float_to_u16(50.0, 0.0, 5000.0) == 655, "Golden vector RS03 Kp=50 -> 655")
    check(float_to_u16(1.5, 0.0, 100.0) == 983, "Golden vector RS03 Kd=1.5 -> 983")
    check(float_to_u16(50.0, 0.0, 500.0) == 6554, "Golden vector RS02 Kp=50 -> 6554")
    check(float_to_u16(1.5, 0.0, 5.0) == 19661, "Golden vector RS02 Kd=1.5 -> 19661")

    # 2. DeploymentContract 16-motor map
    m_models = re.search(r"kMotorModelMap\s*=\s*\{([^}]*)\}", contract, re.S)
    models = re.findall(r"MotorModel::(RS0[23])", m_models.group(1)) if m_models else []
    check(models == ["RS03"] * 12 + ["RS02"] * 4,
          f"deployment_contract.hpp kMotorModelMap == 12xRS03 + 4xRS02 (got {len(models)})")

    m_bus = re.search(r"kCanBusMap\s*=\s*\{([^}]*)\}", contract, re.S)
    buses = [int(x) for x in re.findall(r"\b([12])\b", re.sub(r"//.*", "", m_bus.group(1)))] if m_bus else []
    check(buses == [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 2],
          f"deployment_contract.hpp kCanBusMap matches exact layout (got {buses})")

    m_id = re.search(r"kCanIdMap\s*=\s*\{([^}]*)\}", contract, re.S)
    ids = [int(x) for x in re.findall(r"\b([1-8])\b", re.sub(r"//.*", "", m_id.group(1)))] if m_id else []
    check(ids == [1, 2, 3, 5, 6, 7, 1, 2, 3, 5, 6, 7, 4, 8, 4, 8],
          f"deployment_contract.hpp kCanIdMap matches exact layout (got {ids})")

    # 3. hardware_bridge_node uses shared header & has NO stale hardcoded RS02 MIT limits
    check("robstride_protocol.hpp" in hw_hpp and "robstride_protocol.hpp" in hw_cpp,
          "hardware_bridge_node includes shared robstride_protocol.hpp")
    check("decodeFeedbackFrame" in hw_cpp and "encodeOperationFrame" in hw_cpp and "decodeParamResponseFrame" in hw_cpp,
          "hardware_bridge_node delegates encode/decode to shared robstride_protocol.hpp")
    check("PARAM_VBUS_701C" in hw_cpp and "PARAM_VBUS_3007" in hw_cpp,
          "hardware_bridge_node supports both 0x701C and 0x3007 VBUS registers")
    check("P_LIMIT = 4.0 * M_PI" not in hw_cpp and "V_LIMIT = 44.0" not in hw_cpp and "KP_LIMIT = 500.0" not in hw_cpp,
          "hardware_bridge_node.cpp has no stale hardcoded RS02 MIT limits")
    check("kTorqueConstantNmPerArms = 1.22f" not in hw_cpp and "kt_nm_per_arms" in hw_cpp,
          "hardware_bridge_node.cpp uses per-model Kt instead of hardcoded 1.22f")
    check("writeLimit(fd, motors_[index].id, PARAM_TORQUE_LIMIT, 17.0f)" not in hw_cpp,
          "hardware_bridge_node.cpp no longer hardcodes 17.0f torque limit for RS03 legs")
    check("double pos_raw = (static_cast<double>(p_u16) / 32767.0 - 1.0)" not in hw_cpp,
          "hardware_bridge_node.cpp no longer uses hardcoded RS02 feedback decode")
    # Ensure every call to writeOperationFrame passes motors_[i].model
    write_op_calls = re.findall(r"writeOperationFrame\([^)]+\)", hw_cpp)
    check(len(write_op_calls) >= 2 and all("motors_[i].model" in c for c in write_op_calls if "int fd" not in c),
          f"all writeOperationFrame calls pass motors_[i].model ({len(write_op_calls)} matches)")
    # Ensure every call to estimateCurrentArms passes index
    est_calls = re.findall(r"estimateCurrentArms\([^)]+\)", hw_cpp)
    check(len(est_calls) >= 2 and all("index," in c for c in est_calls if "float torque_nm" not in c or "std::size_t index" in c),
          f"all estimateCurrentArms calls pass index ({len(est_calls)} matches)")
    # Ensure no dangling PARAM_VBUS without suffix
    check(len(re.findall(r"\bPARAM_VBUS\b", hw_cpp)) == 0,
          "no dangling old PARAM_VBUS references in hardware_bridge_node.cpp")
    # Ensure no dangling old diagnostic member names
    old_members = ["motor_bus_undervoltage_v_", "motor_current_warn_arms_", "motor_current_peak_arms_",
                   "motor_torque_warn_nm_", "motor_torque_peak_nm_"]
    dangling = [m for m in old_members if re.search(rf"(?<!leg_)(?<!wheel_)\b{m}\b", hw_cpp)]
    check(not dangling, f"no dangling unprefixed diagnostic members in hardware_bridge_node.cpp ({dangling})")

    # 4. YAML configs
    for key in ["leg_kp:", "leg_kd:", "wheel_kd:", "leg_velocity_limit_rads:", "leg_torque_limit_nm:",
                "wheel_velocity_limit_rads:", "wheel_torque_limit_nm:", "leg_motor_bus_undervoltage_v:",
                "wheel_motor_bus_undervoltage_v:"]:
        check(key in runtime_yaml, f"runtime.yaml contains {key}")
    check("motor_model_map:" in contract_yaml and '"RS03"' in contract_yaml and '"RS02"' in contract_yaml,
          "deployment_contract.yaml documents motor_model_map")

    # 5. Bench tester, unit test & CMake
    check("robstride_protocol.hpp" in tester and "deployment_contract.hpp" in tester,
          "motor_bench_tester.cpp shares robstride_protocol.hpp and deployment_contract.hpp")
    check("robstride_protocol.hpp" in utest and "deployment_contract.hpp" in utest,
          "test_robstride_protocol.cpp tests robstride_protocol.hpp and deployment_contract.hpp")
    check("sim2real_motor_tester" in cmake and "test_robstride_protocol" in cmake,
          "sim2real_hw/CMakeLists.txt builds sim2real_motor_tester and test_robstride_protocol")

    # 6. LF line endings on shell script & Mid-360 height_scan node
    check(b"\r" not in sh_bytes, "scripts/build_and_test.sh has pure LF line endings (no CRLF)")
    check(b"\r" not in hscan_py_bytes, "mid360_height_scan_node.py has pure LF line endings (no CRLF)")

    # 7. U-346-Load-v3 (346-dim) + A-16-v2 + Livox Mid-360 checks
    check("kU346ObsDim = 346" in u346_hpp and "kSliceHeightScan = 53" in u346_hpp and
          "kSliceMotorTorque = 326" in u346_hpp and "kSliceWheelSpeedTarget = 342" in u346_hpp,
          "u346_policy_contract.hpp defines exact U-346-Load-v3 slices (53 / 326 / 342 / 346)")
    check("kHeightRows = 13" in u346_hpp and "kHeightCols = 21" in u346_hpp and "0.08f" in u346_hpp,
          "u346_policy_contract.hpp defines 13x21 @ 0.08m height_scan geometry")
    check("kPolicyToHwIndexFrFirst" in u346_hpp and "A16ActionProcessor" in u346_hpp and "MotorTorqueLoadFilter" in u346_hpp,
          "u346_policy_contract.hpp defines FR/FL/RL/RR mapping, A16ActionProcessor, MotorTorqueLoadFilter")
    check("kObsDim = kU346ObsDim" in contract and "kObsDim = 53" not in contract,
          "deployment_contract.hpp upgrades kObsDim to 346 (no stale 53)")
    check("obs_dim: 346" in contract_yaml and "U-346-Load-v3" in contract_yaml and "obs_dim: 53" not in contract_yaml,
          "deployment_contract.yaml declares obs_dim: 346 (U-346-Load-v3)")
    check("std::array<float, 53>" not in rt_hpp and "std::array<float, 53>" not in rt_cpp and
          "input_dims.d[1] != 53" not in rt_cpp and "input_shape_ = {1, 53}" not in rt_cpp,
          "policy_runtime_node has zero hardcoded 53-dim observation assumptions")
    check("height_scan_topic_" in rt_cpp and "a16_processor_" in rt_cpp and "torque_load_filter_" in rt_cpp,
          "policy_runtime_node wires /perception/height_scan, A16ActionProcessor, and MotorTorqueLoadFilter")
    check("imu_accel_in_g" in hw_cpp and "imu_extrinsic_rpy_deg" in hw_cpp,
          "hardware_bridge_node supports Mid-360 imu_accel_in_g and imu_extrinsic_rpy_deg")
    for key in ['imu_topic: "/livox/imu"', 'lidar_topic: "/livox/lidar"', 'height_scan_topic: "/perception/height_scan"',
                'height_scan_fallback_flat:', 'policy_joint_order:', 'motor_torque_normalizers:']:
        check(key in runtime_yaml, f"runtime.yaml contains {key}")
    check("ROWS = 13" in hscan_py and "COLS = 21" in hscan_py and "RESOLUTION_M = 0.08" in hscan_py,
          "mid360_height_scan_node.py implements 13x21 @ 0.08m height_scan")
    check("test_u346_contract" in cmake and "test_u346_contract" in sh_text and "testA16ActionProcessor" in u346_test,
          "test_u346_contract.cpp is wired in CMakeLists.txt and build_and_test.sh")

    print("")
    if FAILED == 0:
        print("ALL OFFLINE CHECKS PASSED!")
        return 0
    print(f"FAILED: {FAILED} check(s)")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
