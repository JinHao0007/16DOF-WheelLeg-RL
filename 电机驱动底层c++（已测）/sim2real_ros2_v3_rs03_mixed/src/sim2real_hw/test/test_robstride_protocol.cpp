#include "sim2real_common/deployment_contract.hpp"
#include "sim2real_common/robstride_protocol.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

using namespace sim2real_common;

namespace
{

int g_failed = 0;

void check(bool cond, const char * msg)
{
  if (!cond) {
    std::printf("[FAIL] %s\n", msg);
    ++g_failed;
  }
}

bool near(double a, double b, double tol)
{
  return std::fabs(a - b) <= tol;
}

void testContractMapping()
{
  // Expected: bus 1 (front) FL=1..4, FR=5..8; bus 2 (rear) RL=1..4, RR=5..8
  const std::array<int, 16> expect_bus = {
    1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2,
    1, 1, 2, 2
  };
  const std::array<int, 16> expect_id = {
    1, 2, 3, 5, 6, 7,
    1, 2, 3, 5, 6, 7,
    4, 8, 4, 8
  };

  for (std::size_t i = 0; i < 16; ++i) {
    check(DeploymentContract::kCanBusMap[i] == expect_bus[i], "kCanBusMap mismatch");
    check(DeploymentContract::kCanIdMap[i] == expect_id[i], "kCanIdMap mismatch");
    if (i < 12) {
      check(DeploymentContract::kMotorModelMap[i] == MotorModel::RS03, "leg motor must be RS03");
    } else {
      check(DeploymentContract::kMotorModelMap[i] == MotorModel::RS02, "wheel motor must be RS02");
    }
  }
  std::printf("[PASS] testContractMapping (12x RS03 legs + 4x RS02 wheels)\n");
}

void testLimitsAndGoldenVectors()
{
  // Datasheet constants
  check(near(kRs03Limits.p_max, 12.57, 1e-6), "RS03 p_max == 12.57");
  check(near(kRs03Limits.v_max, 20.0, 1e-6), "RS03 v_max == 20.0");
  check(near(kRs03Limits.t_max, 60.0, 1e-6), "RS03 t_max == 60.0");
  check(near(kRs03Limits.kp_max, 5000.0, 1e-6), "RS03 kp_max == 5000.0");
  check(near(kRs03Limits.kd_max, 100.0, 1e-6), "RS03 kd_max == 100.0");
  check(near(kRs03Limits.kt_nm_per_arms, 2.36, 1e-5), "RS03 kt == 2.36");

  check(near(kRs02Limits.p_max, 4.0 * kPi, 1e-9), "RS02 p_max == 4*pi");
  check(near(kRs02Limits.v_max, 44.0, 1e-6), "RS02 v_max == 44.0");
  check(near(kRs02Limits.t_max, 17.0, 1e-6), "RS02 t_max == 17.0");
  check(near(kRs02Limits.kp_max, 500.0, 1e-6), "RS02 kp_max == 500.0");
  check(near(kRs02Limits.kd_max, 5.0, 1e-6), "RS02 kd_max == 5.0");
  check(near(kRs02Limits.kt_nm_per_arms, 1.22, 1e-5), "RS02 kt == 1.22");

  // Golden vectors proving RS03 and RS02 encode Kp=50 and Kd=1.5 differently
  const RawCanFrame f03 = encodeOperationFrame(1, kRs03Limits, 0.5, 0.0, 50.0, 1.5, 3.0);
  const RawCanFrame f02 = encodeOperationFrame(4, kRs02Limits, 0.5, 0.0, 50.0, 1.5, 3.0);

  const std::uint16_t kp03 = unpackU16Be(&f03.data[4]);
  const std::uint16_t kd03 = unpackU16Be(&f03.data[6]);
  const std::uint16_t kp02 = unpackU16Be(&f02.data[4]);
  const std::uint16_t kd02 = unpackU16Be(&f02.data[6]);

  check(kp03 == 655u, "RS03 Kp=50 must encode to 655");
  check(kd03 == 983u, "RS03 Kd=1.5 must encode to 983");
  check(kp02 == 6554u, "RS02 Kp=50 must encode to 6554");
  check(kd02 == 19661u, "RS02 Kd=1.5 must encode to 19661");

  check(extractCommType(f03.ext_id) == kCommOperationControl, "MIT comm type == 1");
  check((f03.ext_id & 0xFFu) == 1u, "RS03 TX target ID == 1");
  check((f02.ext_id & 0xFFu) == 4u, "RS02 TX target ID == 4");

  std::printf(
    "[PASS] testLimitsAndGoldenVectors (Kp=50 -> RS03:%u vs RS02:%u, Kd=1.5 -> RS03:%u vs RS02:%u)\n",
    kp03, kp02, kd03, kd02);
}

void testFeedbackDecodeBitLayout()
{
  // Build Type 2 RX frame: comm=2, mode=2, faults=0x05, motor_id=7 (Bit15~8), host_id=0xFD (Bit7~0)
  const std::uint32_t ext_id =
    (2u << 24) | (2u << 22) | (0x05u << 16) | (7u << 8) | static_cast<std::uint32_t>(kHostId);
  std::array<std::uint8_t, 8> data{};
  packU16Be(&data[0], floatToUint16(1.23, -kRs03Limits.p_max, kRs03Limits.p_max));
  packU16Be(&data[2], floatToUint16(-4.5, -kRs03Limits.v_max, kRs03Limits.v_max));
  packU16Be(&data[4], floatToUint16(12.0, -kRs03Limits.t_max, kRs03Limits.t_max));
  packU16Be(&data[6], 365u);  // 36.5 degC

  FeedbackFrame fb{};
  check(decodeFeedbackFrame(ext_id, data, kRs03Limits, fb), "decodeFeedbackFrame RS03 ok");
  check(fb.motor_id == 7u, "RX feedback motor_id must come from Bit15~8 (7, not 0xFD)");
  check(fb.host_id == kHostId, "RX feedback host_id must come from Bit7~0 (0xFD)");
  check(fb.mode == 2u, "RX feedback mode == 2");
  check(fb.fault_bits == 0x05u, "RX feedback fault_bits == 0x05");
  check(near(fb.pos_rad, 1.23, 0.001), "RS03 feedback pos roundtrip");
  check(near(fb.vel_rads, -4.5, 0.002), "RS03 feedback vel roundtrip");
  check(near(fb.torque_nm, 12.0, 0.005), "RS03 feedback torque roundtrip");
  check(near(fb.temp_c, 36.5, 0.01), "RS03 feedback temp == 36.5C");

  // Same raw bytes decoded as RS02 must differ proportionally (verifies model-specific decode)
  FeedbackFrame fb02{};
  check(decodeFeedbackFrame(ext_id, data, kRs02Limits, fb02), "decodeFeedbackFrame RS02 ok");
  check(std::fabs(fb02.torque_nm - fb.torque_nm) > 5.0, "RS02 vs RS03 torque decode differs");
  check(!decodeFeedbackFrame((17u << 24) | (7u << 8) | kHostId, data, kRs03Limits, fb),
        "decodeFeedbackFrame must reject non-Type2");
  std::printf("[PASS] testFeedbackDecodeBitLayout\n");
}

void testParamAndCommandFrames()
{
  // Type 3 ENABLE payload must be all zeros, Bit15~8 = 0xFD
  const RawCanFrame en = encodeEnableFrame(3);
  check(extractCommType(en.ext_id) == kCommEnable, "ENABLE comm == 3");
  check(((en.ext_id >> 8) & 0xFFu) == kHostId, "ENABLE host_id == 0xFD");
  check((en.ext_id & 0xFFu) == 3u, "ENABLE target_id == 3");
  for (auto b : en.data) {
    check(b == 0u, "ENABLE payload must be all 0");
  }

  // Type 4 DISABLE clear_fault=true -> data[0]=1
  const RawCanFrame dis = encodeDisableFrame(5, true);
  check(extractCommType(dis.ext_id) == kCommDisable, "DISABLE comm == 4");
  check(((dis.ext_id >> 8) & 0xFFu) == kHostId, "DISABLE host_id == 0xFD");
  check(dis.data[0] == 1u, "DISABLE clear_fault sets data[0]=1");

  // Type 18 WRITE float
  const RawCanFrame wf = encodeWriteParamFloatFrame(2, kParamTorqueLimit, 3.0f);
  check(extractCommType(wf.ext_id) == kCommWriteParam, "WRITE_PARAM comm == 18");
  check(wf.data[0] == 0x0Bu && wf.data[1] == 0x70u, "0x700B little endian");
  float v = 0.0f;
  std::memcpy(&v, &wf.data[4], sizeof(float));
  check(near(v, 3.0, 1e-6), "WRITE float payload == 3.0f");

  // Type 18 WRITE u32 (0x7028 CAN_TIMEOUT = 10000 ticks = 500 ms)
  const RawCanFrame wu = encodeWriteParamU32Frame(2, kParamCanTimeout, 10000u);
  check(wu.data[0] == 0x28u && wu.data[1] == 0x70u, "0x7028 little endian");
  const std::uint32_t decoded_u32 =
    static_cast<std::uint32_t>(wu.data[4]) |
    (static_cast<std::uint32_t>(wu.data[5]) << 8) |
    (static_cast<std::uint32_t>(wu.data[6]) << 16) |
    (static_cast<std::uint32_t>(wu.data[7]) << 24);
  check(decoded_u32 == 10000u, "WRITE u32 payload == 10000");

  // Type 17 READ response decode
  const std::uint32_t rx_id =
    (kCommReadParam << 24) | (0x00u << 16) | (6u << 8) | static_cast<std::uint32_t>(kHostId);
  std::array<std::uint8_t, 8> rdata{};
  rdata[0] = 0x1Cu;
  rdata[1] = 0x70u;
  const float vbus = 24.35f;
  std::memcpy(&rdata[4], &vbus, sizeof(float));
  ParamResponseFrame pr{};
  check(decodeParamResponseFrame(rx_id, rdata, pr), "decodeParamResponseFrame ok");
  check(isParamReadOk(pr), "Type 17 status=0x00 must be OK");
  check(pr.motor_id == 6u, "Type 17 motor_id from Bit15~8");
  check(pr.param_id == kParamVbus701C, "Type 17 param_id == 0x701C");
  check(near(pr.asFloat(), 24.35, 1e-4), "Type 17 float VBUS == 24.35");

  const std::uint32_t rx_fail_id = rx_id | (0x01u << 16);
  ParamResponseFrame pr_fail{};
  check(decodeParamResponseFrame(rx_fail_id, rdata, pr_fail), "decodeParamResponseFrame fail frame ok");
  check(!isParamReadOk(pr_fail), "Type 17 status=0x01 must be rejected");

  check(mapType2FaultBitsToFaultCode(0u) == 0u, "Type 2 fault_bits=0 maps to 0");
  check(mapType2FaultBitsToFaultCode((1u << 0) | (1u << 4)) == ((1u << 2) | (1u << 14)),
        "Type 2 undervoltage+stall map to 0x3022 bits 2 and 14");

  std::printf("[PASS] testParamAndCommandFrames\n");
}

void testClampingAndNanSafety()
{
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  const RawCanFrame fnan = encodeOperationFrame(1, kRs03Limits, nan, inf, nan, -inf, nan);
  check(unpackU16Be(&fnan.data[0]) == 32768u, "NaN pos maps to safe center (~0)");
  check(unpackU16Be(&fnan.data[2]) == 32768u, "Inf vel maps to safe center (~0)");
  check(unpackU16Be(&fnan.data[4]) == 0u, "NaN kp maps to safe 0");
  check(unpackU16Be(&fnan.data[6]) == 0u, "NegInf kd maps to safe 0");
  check(((fnan.ext_id >> 8) & 0xFFFFu) == 32768u, "NaN torque maps to safe center (~0)");

  // Out-of-range clamp
  const RawCanFrame fbig = encodeOperationFrame(1, kRs03Limits, 999.0, -999.0, 99999.0, 9999.0, 999.0);
  check(unpackU16Be(&fbig.data[0]) == 65535u, "pos clamps to +max");
  check(unpackU16Be(&fbig.data[2]) == 0u, "vel clamps to -max");
  check(unpackU16Be(&fbig.data[4]) == 65535u, "kp clamps to max");
  check(unpackU16Be(&fbig.data[6]) == 65535u, "kd clamps to max");
  check(((fbig.ext_id >> 8) & 0xFFFFu) == 65535u, "torque clamps to +max");

  std::printf("[PASS] testClampingAndNanSafety\n");
}

}  // namespace

int main()
{
  testContractMapping();
  testLimitsAndGoldenVectors();
  testFeedbackDecodeBitLayout();
  testParamAndCommandFrames();
  testClampingAndNanSafety();

  if (g_failed == 0) {
    std::printf("\nALL ROBSTRIDE PROTOCOL TESTS PASSED!\n");
    return 0;
  }
  std::printf("\nFAILED: %d assertion(s)\n", g_failed);
  return 1;
}
