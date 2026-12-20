#pragma once

/**
 * @file u346_policy_contract.hpp
 * @brief Single-source-of-truth U-346-Load-v3 observation & A-16-v2 action contract.
 *
 * Pure C++17 header (zero ROS2 dependency) matching:
 *   - 16DOF-WheelLeg-RL (beifen): 共用策略接口/docs/维度精简说明-370到346-1213.md
 *   - wheelleg_unified (spec.py / actions.py / observations.py)
 *   - wheelleg_motor_load_v2 (spec.py / core.py / observations.py)
 *   - perception/frame.py & perception/encode.py (13x21 @ 8cm height_scan)
 *
 * U-346-Load-v3 Actor Observation Layout (346 floats @ 50 Hz):
 *   [  0,   3) base_ang_vel        (3)   imu_gyro * 0.25
 *   [  3,   6) projected_gravity   (3)   body-frame unit gravity
 *   [  6,   9) command             (3)   (vx, vy, wz)
 *   [  9,  21) joint_pos           (12)  leg angle - reference_rad  (policy order)
 *   [ 21,  33) joint_vel           (12)  leg vel * 0.05             (policy order)
 *   [ 33,  37) wheel_vel           (4)   wheel vel * 0.05           (policy order)
 *   [ 37,  53) actions             (16)  previous raw 16D action    (policy order)
 *   [ 53, 326) height_scan         (273) 13x21 @ 8cm, clip [-1, 1], x-contiguous
 *   [326, 342) motor_torque        (16)  8Hz LPF torque / normalizer, clip [-1, 1]
 *   [342, 346) wheel_speed_target  (4)   previous applied wheel target / 20.0
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace sim2real_common
{

inline constexpr const char * kObsSpecId = "U-346-Load-v3";
inline constexpr const char * kActionSpecId = "A-16-v2";
inline constexpr const char * kHeightLayoutId = "hscan13x21x0.08+yaw+clip1+v1";

inline constexpr std::size_t kU346ObsDim = 346;
inline constexpr std::size_t kU346ActionDim = 16;
inline constexpr float kU346ControlHz = 50.0f;
inline constexpr float kU346ControlDt = 0.02f;
inline constexpr float kU346PiF = 3.14159265358979323846f;

// Observation slices (U-346-Load-v3)
inline constexpr std::size_t kSliceBaseAngVel = 0;         // dim 3
inline constexpr std::size_t kSliceProjectedGravity = 3;   // dim 3
inline constexpr std::size_t kSliceCommand = 6;            // dim 3
inline constexpr std::size_t kSliceJointPos = 9;           // dim 12
inline constexpr std::size_t kSliceJointVel = 21;          // dim 12
inline constexpr std::size_t kSliceWheelVel = 33;          // dim 4
inline constexpr std::size_t kSliceLastActions = 37;       // dim 16
inline constexpr std::size_t kSliceHeightScan = 53;        // dim 273
inline constexpr std::size_t kSliceMotorTorque = 326;      // dim 16
inline constexpr std::size_t kSliceWheelSpeedTarget = 342; // dim 4

inline constexpr float kObsAngVelScale = 0.25f;
inline constexpr float kObsJointVelScale = 0.05f;
inline constexpr float kObsWheelVelScale = 0.05f;
inline constexpr float kWheelSpeedTargetNormalizer = 20.0f;
inline constexpr float kMotorTorqueFilterHz = 8.0f;
inline constexpr float kActionLegCutoffHz = 5.0f;
inline constexpr float kActionWheelCutoffHz = 15.0f;

// Height scan grid geometry (perception/frame.py)
inline constexpr std::size_t kHeightRows = 13;
inline constexpr std::size_t kHeightCols = 21;
inline constexpr std::size_t kHeightScanDim = kHeightRows * kHeightCols;  // 273
inline constexpr float kHeightResolutionM = 0.08f;
inline constexpr float kHeightXMin = -0.80f;
inline constexpr float kHeightXMax = 0.80f;
inline constexpr float kHeightYMin = -0.50f;
inline constexpr float kHeightYMax = 0.46f;
inline constexpr float kHeightClipMin = -1.0f;
inline constexpr float kHeightClipMax = 1.0f;
inline constexpr float kHeightMissSentinel = 5.0f;

inline constexpr std::size_t heightFlatIndex(std::size_t row, std::size_t col)
{
  return row * kHeightCols + col;
}

// Joint-order permutation between policy order and hardware order:
//   Hardware order (sim2real_hw): FL(0..2), FR(3..5), RL(6..8), RR(9..11), FL_w(12), FR_w(13), RL_w(14), RR_w(15)
//   A-16-v2 policy order:         FR(0..2), FL(3..5), RL(6..8), RR(9..11), FR_w(12), FL_w(13), RL_w(14), RR_w(15)
// Note: swapping FL <-> FR is self-inverse (policy_to_hw == hw_to_policy).
inline constexpr std::array<std::size_t, 16> kPolicyToHwIndexFrFirst = {
  3, 4, 5,   // FR legs -> hw 3..5
  0, 1, 2,   // FL legs -> hw 0..2
  6, 7, 8,   // RL legs -> hw 6..8
  9, 10, 11, // RR legs -> hw 9..11
  13, 12, 14, 15 // FR_w, FL_w, RL_w, RR_w -> hw 13, 12, 14, 15
};

inline constexpr std::array<std::size_t, 16> kPolicyToHwIndexFlFirst = {
  0, 1, 2,
  3, 4, 5,
  6, 7, 8,
  9, 10, 11,
  12, 13, 14, 15
};

// Default A-16-v2 constants (in policy order: FR, FL, RL, RR)
inline constexpr std::array<float, 16> kA16DefaultRefPolicy = {
  0.0f,  0.78539816f, -1.57079633f, // FR (0, +45 deg, -90 deg)
  0.0f,  0.78539816f, -1.57079633f, // FL (0, +45 deg, -90 deg)
  0.0f, -0.78539816f,  1.57079633f, // RL (0, -45 deg, +90 deg)
  0.0f, -0.78539816f,  1.57079633f, // RR (0, -45 deg, +90 deg)
  0.0f,  0.0f,         0.0f,  0.0f  // wheels
};

inline constexpr std::array<float, 16> kA16DefaultScalePolicy = {
  0.125f, 0.25f, 0.25f,
  0.125f, 0.25f, 0.25f,
  0.125f, 0.25f, 0.25f,
  0.125f, 0.25f, 0.25f,
  10.0f,  10.0f, 10.0f, 10.0f
};

inline constexpr std::array<float, 16> kA16BoundsLoPolicy = {
  -0.9f, -1.2f, -2.7f,  // FR
  -0.7f, -1.2f, -2.7f,  // FL
  -0.7f, -1.5f,  1.21f, // RL
  -0.9f, -1.5f,  1.21f, // RR
  -20.0f, -20.0f, -20.0f, -20.0f // wheels
};

inline constexpr std::array<float, 16> kA16BoundsHiPolicy = {
  0.7f,  1.5f, -1.21f, // FR
  0.9f,  1.5f, -1.21f, // FL
  0.9f,  1.2f,  2.7f,  // RL
  0.7f,  1.2f,  2.7f,  // RR
  20.0f, 20.0f, 20.0f, 20.0f // wheels
};

inline constexpr std::array<float, 16> kDefaultTorqueNormalizersPolicy = {
  60.0f, 60.0f, 60.0f,
  60.0f, 60.0f, 60.0f,
  60.0f, 60.0f, 60.0f,
  60.0f, 60.0f, 60.0f,
  19.0f, 19.0f, 19.0f, 19.0f
};

/**
 * @brief Exact C++ mirror of wheelleg_unified.actions.ActionProcessor (A-16-v2, eval delay=0).
 *
 * Pipeline:
 *   1. Finite check
 *   2. Raw physical-equivalent clip: clamp(raw, (lo - ref) / scale, (hi - ref) / scale)
 *   3. Two-tap FIR on clipped raw action (previous clipped raw, NOT previous filtered):
 *        filtered = alpha * clipped + (1 - alpha) * prev_clipped
 *        alpha = 1 - exp(-2 * pi * cutoff_hz * dt)
 *   4. Scale + reference + target clip: clamp(ref + scale * filtered, lo, hi)
 */
class A16ActionProcessor
{
public:
  A16ActionProcessor()
  {
    configure(
      kA16DefaultRefPolicy,
      kA16DefaultScalePolicy,
      kA16BoundsLoPolicy,
      kA16BoundsHiPolicy,
      kActionLegCutoffHz,
      kActionWheelCutoffHz,
      kU346ControlDt,
      true);
  }

  void configure(
    const std::array<float, 16> & reference,
    const std::array<float, 16> & scale,
    const std::array<float, 16> & bounds_lo,
    const std::array<float, 16> & bounds_hi,
    float leg_cutoff_hz = kActionLegCutoffHz,
    float wheel_cutoff_hz = kActionWheelCutoffHz,
    float dt = kU346ControlDt,
    bool apply_leg_bounds = true)
  {
    reference_ = reference;
    scale_ = scale;
    bounds_lo_ = bounds_lo;
    bounds_hi_ = bounds_hi;
    apply_leg_bounds_ = apply_leg_bounds;

    const float leg_alpha =
      (leg_cutoff_hz > 0.0f) ? (1.0f - std::exp(-2.0f * kU346PiF * leg_cutoff_hz * dt)) : 1.0f;
    const float wheel_alpha =
      (wheel_cutoff_hz > 0.0f) ? (1.0f - std::exp(-2.0f * kU346PiF * wheel_cutoff_hz * dt)) : 1.0f;
    for (std::size_t i = 0; i < 12; ++i) {
      alpha_[i] = std::clamp(leg_alpha, 0.0f, 1.0f);
    }
    for (std::size_t i = 12; i < 16; ++i) {
      alpha_[i] = std::clamp(wheel_alpha, 0.0f, 1.0f);
    }
    reset();
  }

  void setReference(const std::array<float, 16> & reference)
  {
    reference_ = reference;
    for (std::size_t i = 12; i < 16; ++i) {
      reference_[i] = 0.0f;
    }
  }

  void reset()
  {
    prev_clipped_.fill(0.0f);
    raw_.fill(0.0f);
    target_ = reference_;
    for (std::size_t i = 12; i < 16; ++i) {
      target_[i] = 0.0f;
    }
  }

  bool process(const std::array<float, 16> & raw_action, std::array<float, 16> & out_target)
  {
    for (float v : raw_action) {
      if (!std::isfinite(v)) {
        out_target = target_;
        return false;
      }
    }

    raw_ = raw_action;
    for (std::size_t i = 0; i < 16; ++i) {
      const float s = (std::abs(scale_[i]) > 1.0e-6f) ? scale_[i] : 1.0f;
      float clipped = raw_action[i];
      if (i >= 12 || apply_leg_bounds_) {
        const float lo_raw = (bounds_lo_[i] - reference_[i]) / s;
        const float hi_raw = (bounds_hi_[i] - reference_[i]) / s;
        clipped = std::clamp(raw_action[i], std::min(lo_raw, hi_raw), std::max(lo_raw, hi_raw));
      }
      const float filtered = alpha_[i] * clipped + (1.0f - alpha_[i]) * prev_clipped_[i];
      prev_clipped_[i] = clipped;

      float t = reference_[i] + s * filtered;
      if (i >= 12 || apply_leg_bounds_) {
        t = std::clamp(t, bounds_lo_[i], bounds_hi_[i]);
      }
      target_[i] = t;
    }

    out_target = target_;
    return true;
  }

  std::array<float, 4> lastWheelTargets() const
  {
    return {target_[12], target_[13], target_[14], target_[15]};
  }

  const std::array<float, 16> & alpha() const { return alpha_; }
  const std::array<float, 16> & lastTarget() const { return target_; }

private:
  std::array<float, 16> reference_{};
  std::array<float, 16> scale_{};
  std::array<float, 16> bounds_lo_{};
  std::array<float, 16> bounds_hi_{};
  std::array<float, 16> alpha_{};
  std::array<float, 16> prev_clipped_{};
  std::array<float, 16> raw_{};
  std::array<float, 16> target_{};
  bool apply_leg_bounds_{true};
};

/**
 * @brief Exact C++ mirror of wheelleg_motor_load_v2.core.MotorLoadEncoder torque LPF.
 *
 * Recursive 8 Hz low-pass filter at 50 Hz:
 *   alpha = 1 - exp(-2 * pi * cutoff_hz * dt)
 *   filtered[i] += alpha * (torque[i] - filtered[i])
 *   obs[i] = clamp(filtered[i] / normalizers[i], -1.0, 1.0)
 */
class MotorTorqueLoadFilter
{
public:
  MotorTorqueLoadFilter()
  {
    configure(kDefaultTorqueNormalizersPolicy, kMotorTorqueFilterHz, kU346ControlDt);
  }

  void configure(
    const std::array<float, 16> & normalizers,
    float cutoff_hz = kMotorTorqueFilterHz,
    float dt = kU346ControlDt)
  {
    for (std::size_t i = 0; i < 16; ++i) {
      normalizers_[i] = (std::isfinite(normalizers[i]) && normalizers[i] > 1.0e-3f)
        ? normalizers[i]
        : kDefaultTorqueNormalizersPolicy[i];
    }
    alpha_ = (cutoff_hz > 0.0f)
      ? std::clamp(1.0f - std::exp(-2.0f * kU346PiF * cutoff_hz * dt), 0.0f, 1.0f)
      : 1.0f;
    reset();
  }

  void reset()
  {
    filtered_torque_.fill(0.0f);
    has_stepped_ = false;
  }

  std::array<float, 16> update(const std::array<float, 16> & torque_policy_order)
  {
    for (std::size_t i = 0; i < 16; ++i) {
      const float t = std::isfinite(torque_policy_order[i]) ? torque_policy_order[i] : 0.0f;
      filtered_torque_[i] += alpha_ * (t - filtered_torque_[i]);
    }
    has_stepped_ = true;
    return currentNormalized();
  }

  std::array<float, 16> currentNormalized() const
  {
    std::array<float, 16> out{};
    if (!has_stepped_) {
      return out;
    }
    for (std::size_t i = 0; i < 16; ++i) {
      out[i] = std::clamp(filtered_torque_[i] / normalizers_[i], -1.0f, 1.0f);
    }
    return out;
  }

  float alpha() const { return alpha_; }
  bool hasStepped() const { return has_stepped_; }

private:
  std::array<float, 16> normalizers_{};
  std::array<float, 16> filtered_torque_{};
  float alpha_{0.634f};
  bool has_stepped_{false};
};

}  // namespace sim2real_common
