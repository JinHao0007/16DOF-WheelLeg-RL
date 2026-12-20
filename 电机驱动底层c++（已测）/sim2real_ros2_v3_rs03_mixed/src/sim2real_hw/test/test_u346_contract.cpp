#include "sim2real_common/deployment_contract.hpp"
#include "sim2real_common/u346_policy_contract.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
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

bool near(float a, float b, float tol = 1.0e-5f)
{
  return std::fabs(a - b) <= tol;
}

void testSlicesAndGeometry()
{
  check(DeploymentContract::kObsDim == 346u, "DeploymentContract::kObsDim == 346");
  check(DeploymentContract::kHeightScanDim == 273u, "DeploymentContract::kHeightScanDim == 273");
  check(DeploymentContract::kActionDim == 16u, "DeploymentContract::kActionDim == 16");
  check(kSliceBaseAngVel == 0u, "base_ang_vel starts at 0");
  check(kSliceProjectedGravity == 3u, "projected_gravity starts at 3");
  check(kSliceCommand == 6u, "command starts at 6");
  check(kSliceJointPos == 9u, "joint_pos starts at 9");
  check(kSliceJointVel == 21u, "joint_vel starts at 21");
  check(kSliceWheelVel == 33u, "wheel_vel starts at 33");
  check(kSliceLastActions == 37u, "last_actions starts at 37");
  check(kSliceHeightScan == 53u, "height_scan starts at 53");
  check(kSliceMotorTorque == 326u, "motor_torque starts at 326");
  check(kSliceWheelSpeedTarget == 342u, "wheel_speed_target starts at 342");
  check(kSliceWheelSpeedTarget + 4u == kU346ObsDim, "slices sum cleanly to 346");

  check(heightFlatIndex(0, 0) == 0u, "heightFlatIndex(0,0) == 0");
  check(heightFlatIndex(0, 20) == 20u, "heightFlatIndex(0,20) == 20 (x contiguous)");
  check(heightFlatIndex(1, 0) == 21u, "heightFlatIndex(1,0) == 21");
  check(heightFlatIndex(12, 20) == 272u, "heightFlatIndex(12,20) == 272");
  std::printf("[PASS] testSlicesAndGeometry (U-346-Load-v3, 13x21@8cm)\n");
}

void testPolicyHardwarePermutation()
{
  // FR <-> FL leg & wheel swap must be self-inverse
  for (std::size_t i = 0; i < 16; ++i) {
    const std::size_t hw = kPolicyToHwIndexFrFirst[i];
    check(hw < 16u, "mapped index in range");
    check(kPolicyToHwIndexFrFirst[hw] == i, "FR<->FL permutation must be self-inverse");
  }
  check(kPolicyToHwIndexFrFirst[0] == 3u && kPolicyToHwIndexFrFirst[3] == 0u, "FR_hip <-> FL_hip");
  check(kPolicyToHwIndexFrFirst[12] == 13u && kPolicyToHwIndexFrFirst[13] == 12u, "FR_wheel <-> FL_wheel");
  check(kPolicyToHwIndexFrFirst[6] == 6u && kPolicyToHwIndexFrFirst[14] == 14u, "RL unchanged");
  check(kPolicyToHwIndexFrFirst[9] == 9u && kPolicyToHwIndexFrFirst[15] == 15u, "RR unchanged");
  std::printf("[PASS] testPolicyHardwarePermutation (FR/FL/RL/RR <-> FL/FR/RL/RR)\n");
}

void testA16ActionProcessor()
{
  A16ActionProcessor proc;
  const float expect_alpha_leg = 1.0f - std::exp(-2.0f * kU346PiF * 5.0f * 0.02f);
  const float expect_alpha_wheel = 1.0f - std::exp(-2.0f * kU346PiF * 15.0f * 0.02f);
  check(near(proc.alpha()[0], expect_alpha_leg, 1e-5f), "A-16 leg alpha matches 5Hz @ 50Hz");
  check(near(proc.alpha()[12], expect_alpha_wheel, 1e-5f), "A-16 wheel alpha matches 15Hz @ 50Hz");

  // Step 1: raw = 1.0 on joint 0 (hip_scale=0.125, ref=0) and wheel 12 (wheel_scale=10.0)
  std::array<float, 16> raw{};
  raw[0] = 1.0f;
  raw[12] = 1.0f;
  std::array<float, 16> out{};
  check(proc.process(raw, out), "step 1 finite");
  check(near(out[0], 0.0f + 0.125f * expect_alpha_leg * 1.0f, 1e-5f), "step 1 leg two-tap FIR");
  check(near(out[12], 10.0f * expect_alpha_wheel * 1.0f, 1e-4f), "step 1 wheel two-tap FIR");

  // Step 2: same raw = 1.0 -> filtered = alpha*1 + (1-alpha)*1 = 1.0
  check(proc.process(raw, out), "step 2 finite");
  check(near(out[0], 0.125f, 1e-5f), "step 2 leg steady-state reaches 0.125");
  check(near(out[12], 10.0f, 1e-4f), "step 2 wheel steady-state reaches 10.0");
  check(near(proc.lastWheelTargets()[0], 10.0f, 1e-4f), "lastWheelTargets[0] == 10.0");

  // Oversized wheel raw = 99.0 must clamp to +-20 rad/s
  raw[12] = 99.0f;
  check(proc.process(raw, out), "step 3 clip finite");
  check(proc.process(raw, out), "step 4 clip finite");
  check(near(out[12], 20.0f, 1e-4f), "wheel target clamps at +20.0 rad/s");

  // NaN input must be rejected without corrupting target
  std::array<float, 16> bad = raw;
  bad[3] = std::numeric_limits<float>::quiet_NaN();
  std::array<float, 16> prev_out = out;
  check(!proc.process(bad, out), "NaN raw action must be rejected");
  check(near(out[12], prev_out[12], 1e-5f), "target preserved on NaN rejection");
  std::printf("[PASS] testA16ActionProcessor (two-tap FIR, bounds clip, NaN guard)\n");
}

void testMotorTorqueLoadFilter()
{
  MotorTorqueLoadFilter flt;
  const float expect_alpha = 1.0f - std::exp(-2.0f * kU346PiF * 8.0f * 0.02f);
  check(near(flt.alpha(), expect_alpha, 1e-5f), "8Hz torque LPF alpha @ 50Hz");

  // Before first step, normalized output must be zero
  const auto z = flt.currentNormalized();
  for (float v : z) {
    check(near(v, 0.0f), "pre-step torque obs is zero");
  }

  // Step 1 with 60 Nm on leg 0 and 19 Nm on wheel 12
  std::array<float, 16> tau{};
  tau[0] = 60.0f;
  tau[12] = 19.0f;
  const auto n1 = flt.update(tau);
  check(near(n1[0], expect_alpha, 1e-5f), "step 1 leg torque normalized == alpha");
  check(near(n1[12], expect_alpha, 1e-5f), "step 1 wheel torque normalized == alpha");

  // Huge torque clamps to +-1.0
  tau[0] = 500.0f;
  tau[12] = -500.0f;
  const auto n2 = flt.update(tau);
  check(near(n2[0], 1.0f), "positive torque clamps to +1.0");
  check(near(n2[12], -1.0f), "negative torque clamps to -1.0");
  std::printf("[PASS] testMotorTorqueLoadFilter (8Hz LPF + normalizer + clamp)\n");
}

}  // namespace

int main()
{
  testSlicesAndGeometry();
  testPolicyHardwarePermutation();
  testA16ActionProcessor();
  testMotorTorqueLoadFilter();

  if (g_failed == 0) {
    std::printf("\nALL U-346-LOAD-V3 CONTRACT TESTS PASSED!\n");
    return 0;
  }
  std::printf("\nFAILED: %d check(s)\n", g_failed);
  return 1;
}
