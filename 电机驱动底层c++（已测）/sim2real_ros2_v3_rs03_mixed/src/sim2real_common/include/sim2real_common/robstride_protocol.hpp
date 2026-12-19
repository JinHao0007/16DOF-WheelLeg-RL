#pragma once

/**
 * @file robstride_protocol.hpp
 * @brief Single-source-of-truth RobStride RS02 / RS03 29-bit extended CAN protocol.
 *
 * Pure C++17 header (zero ROS2 or Linux socket dependencies) so it can be shared
 * identically by:
 *   1. sim2real_hw_node       (ROS2 hardware bridge)
 *   2. sim2real_motor_tester  (standalone Linux SocketCAN bare-motor bench tester)
 *   3. test_robstride_protocol (portable C++17 unit test)
 *
 * Protocol verified against:
 *   - RobStride RS03 User Manual v1.1 (2026-04-10, pp. 31-37)
 *   - Existing RS02 implementation in sim2real_ros2_v3 hardware_bridge_node.cpp
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace sim2real_common
{

inline constexpr double kPi = 3.14159265358979323846;

enum class MotorModel : std::uint8_t
{
  RS02 = 2,
  RS03 = 3
};

struct MotorLimits
{
  double p_max;           // rad (symmetric: [-p_max, +p_max])
  double v_max;           // rad/s (symmetric: [-v_max, +v_max])
  double t_max;           // N*m (symmetric: [-t_max, +t_max])
  double kp_max;          // [0, kp_max]
  double kd_max;          // [0, kd_max]
  float kt_nm_per_arms;   // Torque constant for current estimation (N*m / Arms)
  float rated_voltage_v;  // Nominal rated bus voltage
  float min_voltage_v;    // Minimum working voltage (RS03: 24V per manual; bench allows down to 18V)
  float max_voltage_v;    // Maximum allowed voltage
};

// RS02 limits (wheels): P +-4*pi rad, V +-44 rad/s, T +-17 N*m, Kp 0..500, Kd 0..5, Kt 1.22
inline constexpr MotorLimits kRs02Limits{
  4.0 * kPi,
  44.0,
  17.0,
  500.0,
  5.0,
  1.22f,
  24.0f,
  18.0f,
  28.0f
};

// RS03 limits (legs): P +-12.57 rad, V +-20 rad/s, T +-60 N*m, Kp 0..5000, Kd 0..100, Kt 2.36
inline constexpr MotorLimits kRs03Limits{
  12.57,
  20.0,
  60.0,
  5000.0,
  100.0,
  2.36f,
  48.0f,
  24.0f,
  60.0f
};

inline constexpr const MotorLimits & getMotorLimits(MotorModel model)
{
  return (model == MotorModel::RS03) ? kRs03Limits : kRs02Limits;
}

inline constexpr const char * motorModelName(MotorModel model)
{
  return (model == MotorModel::RS03) ? "RS03" : "RS02";
}

// -----------------------------------------------------------------------------
// RobStride 29-bit extended CAN protocol constants
// -----------------------------------------------------------------------------
inline constexpr std::uint32_t kCanEffMask29 = 0x1FFFFFFFu;
inline constexpr std::uint8_t kHostId = 0xFD;

inline constexpr std::uint32_t kCommGetDeviceId = 0;       // Type 0: query UID / device ID
inline constexpr std::uint32_t kCommOperationControl = 1;  // Type 1: MIT control command
inline constexpr std::uint32_t kCommFeedback = 2;          // Type 2: motor feedback
inline constexpr std::uint32_t kCommEnable = 3;            // Type 3: enable motor
inline constexpr std::uint32_t kCommDisable = 4;           // Type 4: stop/disable (data[0]=1 clears fault)
inline constexpr std::uint32_t kCommSetZero = 6;           // Type 6: set mechanical zero
inline constexpr std::uint32_t kCommReadParam = 17;        // Type 17 (0x11): read parameter
inline constexpr std::uint32_t kCommWriteParam = 18;       // Type 18 (0x12): write parameter
inline constexpr std::uint32_t kCommFaultFeedback = 21;    // Type 21 (0x15): active fault feedback frame

// Common parameter indices (0x70xx runtime table + 0x30xx legacy RS02 diagnostics)
inline constexpr std::uint16_t kParamRunMode = 0x7005;       // uint8: 0=MIT operation control
inline constexpr std::uint16_t kParamTorqueLimit = 0x700B;   // float: torque limit (N*m)
inline constexpr std::uint16_t kParamVelocityLimit = 0x7017; // float: velocity limit (rad/s)
inline constexpr std::uint16_t kParamMechPos = 0x7019;       // float: mechanical position (rad)
inline constexpr std::uint16_t kParamVbus701C = 0x701C;      // float: bus voltage (official 0x70xx table)
inline constexpr std::uint16_t kParamCanTimeout = 0x7028;    // uint32: 1 tick = 50 us (20000 = 1s, 0 = disabled)
inline constexpr std::uint16_t kParamZeroSta = 0x7029;       // uint8: 0=[0, 2pi), 1=[-pi, +pi]

inline constexpr std::uint16_t kParamVbus3007 = 0x3007;      // float: bus voltage (legacy RS02)
inline constexpr std::uint16_t kParamDrvFault = 0x3022;      // uint16: driver fault code
inline constexpr std::uint16_t kParamDrvFaultDetail1 = 0x3024;
inline constexpr std::uint16_t kParamDrvFaultDetail2 = 0x3025;

// -----------------------------------------------------------------------------
// Frame structs
// -----------------------------------------------------------------------------
struct RawCanFrame
{
  std::uint32_t ext_id{0};  // 29-bit extended ID (without Linux CAN_EFF_FLAG)
  std::array<std::uint8_t, 8> data{};
  std::uint8_t dlc{8};
};

struct FeedbackFrame
{
  std::uint8_t motor_id{0};   // Extracted from Bit15~8
  std::uint8_t host_id{0};    // Extracted from Bit7~0
  std::uint8_t fault_bits{0}; // Extracted from Bit21~16
  std::uint8_t mode{0};       // Extracted from Bit23~22
  double pos_rad{0.0};
  double vel_rads{0.0};
  double torque_nm{0.0};
  double temp_c{0.0};
};

struct ParamResponseFrame
{
  std::uint8_t motor_id{0};   // Extracted from Bit15~8
  std::uint8_t host_id{0};    // Extracted from Bit7~0
  std::uint8_t status{0};     // Bit23~16: 0x00=ok, 0x01=fail
  std::uint16_t param_id{0};  // Little-endian data[0..1]
  std::array<std::uint8_t, 4> value_bytes{};  // data[4..7]

  float asFloat() const
  {
    float v = 0.0f;
    std::memcpy(&v, value_bytes.data(), sizeof(float));
    return v;
  }

  std::uint32_t asU32() const
  {
    return static_cast<std::uint32_t>(value_bytes[0]) |
           (static_cast<std::uint32_t>(value_bytes[1]) << 8) |
           (static_cast<std::uint32_t>(value_bytes[2]) << 16) |
           (static_cast<std::uint32_t>(value_bytes[3]) << 24);
  }

  std::uint16_t asU16() const
  {
    return static_cast<std::uint16_t>(
      static_cast<std::uint16_t>(value_bytes[0]) |
      (static_cast<std::uint16_t>(value_bytes[1]) << 8));
  }

  std::uint8_t asU8() const
  {
    return value_bytes[0];
  }
};

// -----------------------------------------------------------------------------
// Bit helpers & scaling (full 16-bit 0..65535 mapping with NaN/Inf guards)
// -----------------------------------------------------------------------------
inline void packU16Be(std::uint8_t * buf, std::uint16_t val)
{
  buf[0] = static_cast<std::uint8_t>((val >> 8) & 0xFFu);
  buf[1] = static_cast<std::uint8_t>(val & 0xFFu);
}

inline std::uint16_t unpackU16Be(const std::uint8_t * buf)
{
  return static_cast<std::uint16_t>(
    (static_cast<std::uint16_t>(buf[0]) << 8) |
    static_cast<std::uint16_t>(buf[1]));
}

inline std::uint16_t floatToUint16(double x, double x_min, double x_max)
{
  if (!(x_max > x_min)) {
    return 0u;
  }
  if (!std::isfinite(x)) {
    // Fail safe: NaN/Inf maps to 0.0 for signed ranges or x_min (0) for unsigned gains
    x = (x_min < 0.0 && x_max > 0.0) ? 0.0 : x_min;
  }
  const double clamped = std::clamp(x, x_min, x_max);
  const double norm = (clamped - x_min) / (x_max - x_min);
  const long rounded = std::lround(norm * 65535.0);
  if (rounded <= 0L) {
    return 0u;
  }
  if (rounded >= 65535L) {
    return 65535u;
  }
  return static_cast<std::uint16_t>(rounded);
}

inline double uint16ToFloat(std::uint16_t raw, double x_min, double x_max)
{
  return (static_cast<double>(raw) / 65535.0) * (x_max - x_min) + x_min;
}

inline std::uint32_t buildExtId(std::uint32_t comm_type, std::uint32_t data2, std::uint8_t target_id)
{
  return ((comm_type & 0x1Fu) << 24) |
         ((data2 & 0xFFFFu) << 8) |
         static_cast<std::uint32_t>(target_id);
}

inline std::uint32_t extractCommType(std::uint32_t ext_id)
{
  return (ext_id >> 24) & 0x1Fu;
}

inline std::uint8_t extractMotorId(std::uint32_t ext_id)
{
  // In RobStride RX frames (Type 2, Type 17, Type 21, Type 0),
  // Bit15~8 is the motor CAN ID and Bit7~0 is the host ID (0xFD).
  return static_cast<std::uint8_t>((ext_id >> 8) & 0xFFu);
}

// -----------------------------------------------------------------------------
// Frame encoders (TX)
// -----------------------------------------------------------------------------
inline RawCanFrame encodeGetDeviceIdFrame(std::uint8_t motor_id, std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommGetDeviceId, host_id, motor_id);
  f.data.fill(0);
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeEnableFrame(std::uint8_t motor_id, std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommEnable, host_id, motor_id);
  f.data.fill(0);  // Per RS03 manual p.32: Type 3 payload is all 0x00
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeDisableFrame(
  std::uint8_t motor_id,
  bool clear_fault = false,
  std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommDisable, host_id, motor_id);
  f.data.fill(0);
  f.data[0] = clear_fault ? 1u : 0u;
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeSetZeroFrame(std::uint8_t motor_id, std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommSetZero, host_id, motor_id);
  f.data.fill(0);
  f.data[0] = 1u;
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeReadParamFrame(
  std::uint8_t motor_id,
  std::uint16_t param_id,
  std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommReadParam, host_id, motor_id);
  f.data.fill(0);
  f.data[0] = static_cast<std::uint8_t>(param_id & 0xFFu);
  f.data[1] = static_cast<std::uint8_t>((param_id >> 8) & 0xFFu);
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeWriteParamFloatFrame(
  std::uint8_t motor_id,
  std::uint16_t param_id,
  float value,
  std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommWriteParam, host_id, motor_id);
  f.data.fill(0);
  f.data[0] = static_cast<std::uint8_t>(param_id & 0xFFu);
  f.data[1] = static_cast<std::uint8_t>((param_id >> 8) & 0xFFu);
  std::memcpy(&f.data[4], &value, sizeof(float));
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeWriteParamU32Frame(
  std::uint8_t motor_id,
  std::uint16_t param_id,
  std::uint32_t value,
  std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommWriteParam, host_id, motor_id);
  f.data.fill(0);
  f.data[0] = static_cast<std::uint8_t>(param_id & 0xFFu);
  f.data[1] = static_cast<std::uint8_t>((param_id >> 8) & 0xFFu);
  f.data[4] = static_cast<std::uint8_t>(value & 0xFFu);
  f.data[5] = static_cast<std::uint8_t>((value >> 8) & 0xFFu);
  f.data[6] = static_cast<std::uint8_t>((value >> 16) & 0xFFu);
  f.data[7] = static_cast<std::uint8_t>((value >> 24) & 0xFFu);
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeWriteParamU8Frame(
  std::uint8_t motor_id,
  std::uint16_t param_id,
  std::uint8_t value,
  std::uint8_t host_id = kHostId)
{
  RawCanFrame f;
  f.ext_id = buildExtId(kCommWriteParam, host_id, motor_id);
  f.data.fill(0);
  f.data[0] = static_cast<std::uint8_t>(param_id & 0xFFu);
  f.data[1] = static_cast<std::uint8_t>((param_id >> 8) & 0xFFu);
  f.data[4] = value;
  f.dlc = 8;
  return f;
}

inline RawCanFrame encodeOperationFrame(
  std::uint8_t motor_id,
  const MotorLimits & limits,
  double pos_rad,
  double vel_rads,
  double kp,
  double kd,
  double torque_nm)
{
  const std::uint16_t pos_u16 = floatToUint16(pos_rad, -limits.p_max, limits.p_max);
  const std::uint16_t vel_u16 = floatToUint16(vel_rads, -limits.v_max, limits.v_max);
  const std::uint16_t kp_u16 = floatToUint16(kp, 0.0, limits.kp_max);
  const std::uint16_t kd_u16 = floatToUint16(kd, 0.0, limits.kd_max);
  const std::uint16_t torque_u16 = floatToUint16(torque_nm, -limits.t_max, limits.t_max);

  RawCanFrame f;
  f.ext_id = buildExtId(kCommOperationControl, torque_u16, motor_id);
  packU16Be(&f.data[0], pos_u16);
  packU16Be(&f.data[2], vel_u16);
  packU16Be(&f.data[4], kp_u16);
  packU16Be(&f.data[6], kd_u16);
  f.dlc = 8;
  return f;
}

// -----------------------------------------------------------------------------
// Frame decoders (RX)
// -----------------------------------------------------------------------------
inline bool decodeFeedbackFrame(
  std::uint32_t ext_id,
  const std::array<std::uint8_t, 8> & data,
  const MotorLimits & limits,
  FeedbackFrame & out)
{
  const std::uint32_t masked_id = ext_id & kCanEffMask29;
  if (extractCommType(masked_id) != kCommFeedback) {
    return false;
  }

  const std::uint16_t pos_u16 = unpackU16Be(&data[0]);
  const std::uint16_t vel_u16 = unpackU16Be(&data[2]);
  const std::uint16_t tau_u16 = unpackU16Be(&data[4]);
  const std::uint16_t temp_u16 = unpackU16Be(&data[6]);

  out.motor_id = extractMotorId(masked_id);
  out.host_id = static_cast<std::uint8_t>(masked_id & 0xFFu);
  out.fault_bits = static_cast<std::uint8_t>((masked_id >> 16) & 0x3Fu);
  out.mode = static_cast<std::uint8_t>((masked_id >> 22) & 0x03u);
  out.pos_rad = uint16ToFloat(pos_u16, -limits.p_max, limits.p_max);
  out.vel_rads = uint16ToFloat(vel_u16, -limits.v_max, limits.v_max);
  out.torque_nm = uint16ToFloat(tau_u16, -limits.t_max, limits.t_max);
  out.temp_c = static_cast<double>(temp_u16) * 0.1;
  return true;
}

inline bool decodeParamResponseFrame(
  std::uint32_t ext_id,
  const std::array<std::uint8_t, 8> & data,
  ParamResponseFrame & out)
{
  const std::uint32_t masked_id = ext_id & kCanEffMask29;
  if (extractCommType(masked_id) != kCommReadParam) {
    return false;
  }

  out.motor_id = extractMotorId(masked_id);
  out.host_id = static_cast<std::uint8_t>(masked_id & 0xFFu);
  out.status = static_cast<std::uint8_t>((masked_id >> 16) & 0xFFu);
  out.param_id = static_cast<std::uint16_t>(
    static_cast<std::uint16_t>(data[0]) |
    (static_cast<std::uint16_t>(data[1]) << 8));
  out.value_bytes = {data[4], data[5], data[6], data[7]};
  return true;
}

inline constexpr bool isParamReadOk(const ParamResponseFrame & resp)
{
  return resp.status == 0u;
}

// Map Type 2 Bit21~16 6-bit fault summary into Type 21 / 0x3022 fault bit layout:
//   bit0 (Bit16): undervoltage         -> bit2  (bus_undervoltage)
//   bit1 (Bit17): 3-phase overcurrent  -> bit1 | bit4 (driver_chip_fault | phase_overcurrent)
//   bit2 (Bit18): overtemperature      -> bit0  (overtemperature)
//   bit3 (Bit19): magnetic encoder err -> bit9  (encoder_or_pos_init_fault)
//   bit4 (Bit20): stall / overload     -> bit14 (stall_or_overload)
//   bit5 (Bit21): uncalibrated         -> bit7  (encoder_not_calibrated)
inline constexpr std::uint16_t mapType2FaultBitsToFaultCode(std::uint8_t fault_bits)
{
  std::uint16_t code = 0u;
  if (fault_bits & (1u << 0)) { code |= (1u << 2); }
  if (fault_bits & (1u << 1)) { code |= (1u << 1) | (1u << 4); }
  if (fault_bits & (1u << 2)) { code |= (1u << 0); }
  if (fault_bits & (1u << 3)) { code |= (1u << 9); }
  if (fault_bits & (1u << 4)) { code |= (1u << 14); }
  if (fault_bits & (1u << 5)) { code |= (1u << 7); }
  return code;
}

}  // namespace sim2real_common
