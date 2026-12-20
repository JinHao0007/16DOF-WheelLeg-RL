#pragma once

#include <array>
#include <cstddef>

#include "sim2real_common/robstride_protocol.hpp"
#include "sim2real_common/u346_policy_contract.hpp"

namespace sim2real_common
{

struct DeploymentContract
{
  static constexpr std::size_t kObsDim = kU346ObsDim;  // 346 (U-346-Load-v3)
  static constexpr std::size_t kHeightScanDim = sim2real_common::kHeightScanDim;  // 273 (13x21 @ 8cm)
  static constexpr std::size_t kActionDim = kU346ActionDim;  // 16 (A-16-v2)
  static constexpr std::size_t kLegJointCount = 12;
  static constexpr std::size_t kWheelCount = 4;
  static constexpr double kPolicyHz = 50.0;
  static constexpr double kMotorHz = 200.0;
  static constexpr double kStatusHz = 10.0;

  static constexpr std::array<int, 4> kWheelIndices = {12, 13, 14, 15};
  static constexpr float kLegKp = 50.0f;
  static constexpr float kLegKd = 1.5f;
  static constexpr float kLegHoldKp = kLegKp;
  static constexpr float kLegHoldKd = kLegKd;
  static constexpr float kWheelKd = 1.0f;

  static constexpr std::array<int, 16> kCanBusMap = {
    1, 1, 1, // fl legs
    1, 1, 1, // fr legs
    2, 2, 2, // rl legs
    2, 2, 2, // rr legs
    1, 1, 2, 2 // wheels: fl, fr, rl, rr
  };

  static constexpr std::array<int, 16> kCanIdMap = {
    1, 2, 3, // fl legs
    5, 6, 7, // fr legs
    1, 2, 3, // rl legs
    5, 6, 7, // rr legs
    4, 8, 4, 8 // wheels: fl, fr, rl, rr
  };

  // Mixed motor configuration: 12x RS03 legs (indices 0..11) + 4x RS02 wheels (indices 12..15)
  static constexpr std::array<MotorModel, 16> kMotorModelMap = {
    MotorModel::RS03, MotorModel::RS03, MotorModel::RS03, // fl legs
    MotorModel::RS03, MotorModel::RS03, MotorModel::RS03, // fr legs
    MotorModel::RS03, MotorModel::RS03, MotorModel::RS03, // rl legs
    MotorModel::RS03, MotorModel::RS03, MotorModel::RS03, // rr legs
    MotorModel::RS02, MotorModel::RS02, MotorModel::RS02, MotorModel::RS02 // wheels: fl, fr, rl, rr
  };

  static constexpr std::array<float, 16> kDirectionMap = {
    -1.0f, -1.0f, -1.0f, // fl
    -1.0f,  1.0f,  1.0f, // fr
     1.0f, -1.0f, -1.0f, // rl
     1.0f,  1.0f,  1.0f, // rr
    -1.0f,  1.0f, -1.0f,  1.0f  // wheels
  };

  static constexpr std::array<float, 16> kZeroOffsetMap = {
     0.003f,  0.030f,  0.028f, // fl
     0.004f,  0.038f,  0.011f, // fr
     0.019f, -0.034f,  0.025f, // rl
    -0.001f,  0.039f,  0.018f, // rr
     0.000f,  0.000f,  0.000f,  0.000f  // wheels
  };

  static constexpr std::array<float, 16> kActionScale = {
    0.125f, 0.25f, 0.25f,
    0.125f, 0.25f, 0.25f,
    0.125f, 0.25f, 0.25f,
    0.125f, 0.25f, 0.25f,
    10.0f, 10.0f, 10.0f, 10.0f
  };

  // Default standing reference in hardware order (FL, FR, RL, RR; A-16-v2 symmetric 0 / +-45 deg / -+90 deg)
  static constexpr std::array<float, 16> kDefaultDofPos = {
    0.0f,  0.78539816f, -1.57079633f,
    0.0f,  0.78539816f, -1.57079633f,
    0.0f, -0.78539816f,  1.57079633f,
    0.0f, -0.78539816f,  1.57079633f,
    0.0f,  0.0f,         0.0f,  0.0f
  };
};

static constexpr std::array<const char *, 16> kJointLabels = {
  "fl_hip_abduction",
  "fl_hip_pitch",
  "fl_knee",
  "fr_hip_abduction",
  "fr_hip_pitch",
  "fr_knee",
  "rl_hip_abduction",
  "rl_hip_pitch",
  "rl_knee",
  "rr_hip_abduction",
  "rr_hip_pitch",
  "rr_knee",
  "fl_wheel",
  "fr_wheel",
  "rl_wheel",
  "rr_wheel"
};

}  // namespace sim2real_common
