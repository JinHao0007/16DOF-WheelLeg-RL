#include "can_io/rs03_frame.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace rc {
namespace {

uint16_t ClampU16(double v) {
  if (v <= 0.0) return 0;
  if (v >= static_cast<double>(kU16Max)) return kU16Max;
  return static_cast<uint16_t>(v);  // 截断，与 Python int() 一致
}

}  // namespace

uint16_t EncodeHalf(double x, double half_range) {
  if (half_range <= 0.0) return kU16Mid;
  if (!std::isfinite(x)) return kU16Mid;  // NaN/Inf -> 0，与 Python 侧一致
  double ratio = x / half_range;
  ratio = std::max(-1.0, std::min(1.0, ratio));
  return ClampU16((ratio + 1.0) * static_cast<double>(kU16Mid));
}

double DecodeHalf(uint16_t raw, double half_range) {
  return (static_cast<double>(raw) / static_cast<double>(kU16Mid) - 1.0) * half_range;
}

uint16_t EncodeUnit(double x, double full_range) {
  if (full_range <= 0.0) return 0;
  if (!std::isfinite(x)) return 0;  // NaN/Inf -> 0，与 Python 侧一致
  double ratio = x / full_range;
  ratio = std::max(0.0, std::min(1.0, ratio));
  return ClampU16(ratio * static_cast<double>(kU16Max));
}

double DecodeUnit(uint16_t raw, double full_range) {
  return static_cast<double>(raw) / static_cast<double>(kU16Max) * full_range;
}

uint32_t BuildExtId(uint8_t comm_type, uint16_t data2, uint8_t motor_id) {
  return ((static_cast<uint32_t>(comm_type) & 0x1Fu) << 24) |
         ((static_cast<uint32_t>(data2) & 0xFFFFu) << 8) |
         (static_cast<uint32_t>(motor_id) & 0xFFu);
}

void ParseExtId(uint32_t ext_id, uint8_t& comm_type, uint16_t& data2, uint8_t& motor_id) {
  comm_type = static_cast<uint8_t>((ext_id >> 24) & 0x1Fu);
  data2 = static_cast<uint16_t>((ext_id >> 8) & 0xFFFFu);
  motor_id = static_cast<uint8_t>(ext_id & 0xFFu);
}

MitCommand EncodeMit(double pos, double vel, double kp, double kd, double tau,
                     uint8_t motor_id, const Limits& limits) {
  MitCommand cmd;
  const uint16_t pos_u = EncodeHalf(pos, limits.pos);
  const uint16_t vel_u = EncodeHalf(vel, limits.vel);
  const uint16_t kp_u = EncodeUnit(kp, limits.kp);
  const uint16_t kd_u = EncodeUnit(kd, limits.kd);
  const uint16_t tau_u = EncodeHalf(tau, limits.torque);

  cmd.data[0] = static_cast<uint8_t>(pos_u >> 8);
  cmd.data[1] = static_cast<uint8_t>(pos_u & 0xFF);
  cmd.data[2] = static_cast<uint8_t>(vel_u >> 8);
  cmd.data[3] = static_cast<uint8_t>(vel_u & 0xFF);
  cmd.data[4] = static_cast<uint8_t>(kp_u >> 8);
  cmd.data[5] = static_cast<uint8_t>(kp_u & 0xFF);
  cmd.data[6] = static_cast<uint8_t>(kd_u >> 8);
  cmd.data[7] = static_cast<uint8_t>(kd_u & 0xFF);
  cmd.ext_id = BuildExtId(kCommOperationControl, tau_u, motor_id);
  return cmd;
}

Feedback DecodeFeedback(uint32_t ext_id, const std::array<uint8_t, kDlc>& data,
                        const Limits& limits) {
  const uint16_t pos_u = static_cast<uint16_t>((data[0] << 8) | data[1]);
  const uint16_t vel_u = static_cast<uint16_t>((data[2] << 8) | data[3]);
  const uint16_t tau_u = static_cast<uint16_t>((data[4] << 8) | data[5]);
  const uint16_t temp_u = static_cast<uint16_t>((data[6] << 8) | data[7]);

  Feedback fb;
  fb.motor_id = static_cast<uint8_t>(ext_id & 0xFFu);
  fb.mode = static_cast<uint8_t>((ext_id >> 22) & 0x03u);
  fb.faults = static_cast<uint8_t>((ext_id >> 16) & 0x3Fu);
  fb.pos = DecodeHalf(pos_u, limits.pos);
  fb.vel = DecodeHalf(vel_u, limits.vel);
  fb.torque = DecodeHalf(tau_u, limits.torque);
  fb.temperature = static_cast<double>(temp_u) * 0.1;
  return fb;
}

namespace {

MitCommand SimpleCommand(uint8_t comm_type, uint8_t motor_id, uint8_t b0, uint16_t data2 = 0) {
  MitCommand cmd;
  cmd.ext_id = BuildExtId(comm_type, data2, motor_id);
  cmd.data.fill(0);
  cmd.data[0] = b0;
  return cmd;
}

}  // namespace

MitCommand EncodeEnable(uint8_t motor_id, bool clear_fault) {
  return SimpleCommand(kCommEnable, motor_id, clear_fault ? 1 : 0);
}

MitCommand EncodeStop(uint8_t motor_id, bool clear_fault) {
  return SimpleCommand(kCommStop, motor_id, clear_fault ? 1 : 0);
}

MitCommand EncodeSetZero(uint8_t motor_id) {
  return SimpleCommand(kCommSetZero, motor_id, 1);
}

MitCommand EncodeSetCanId(uint8_t motor_id, uint8_t new_id) {
  return SimpleCommand(kCommSetCanId, motor_id, 0, new_id);
}

MitCommand EncodeReadParam(uint8_t motor_id, uint16_t index) {
  MitCommand cmd;
  cmd.ext_id = BuildExtId(kCommReadParam, 0, motor_id);
  cmd.data.fill(0);
  // 索引小端（手册 P63 示例 memcpy(&tx_data[0], &index, 2)）
  cmd.data[0] = static_cast<uint8_t>(index & 0xFF);
  cmd.data[1] = static_cast<uint8_t>(index >> 8);
  return cmd;
}

MitCommand EncodeWriteParamF32(uint8_t motor_id, uint16_t index, float value) {
  MitCommand cmd;
  cmd.ext_id = BuildExtId(kCommWriteParam, 0, motor_id);
  cmd.data.fill(0);
  cmd.data[0] = static_cast<uint8_t>(index & 0xFF);
  cmd.data[1] = static_cast<uint8_t>(index >> 8);
  uint32_t raw = 0;
  std::memcpy(&raw, &value, sizeof(raw));  // 小端机上传小端（手册 P64）
  cmd.data[4] = static_cast<uint8_t>(raw & 0xFF);
  cmd.data[5] = static_cast<uint8_t>((raw >> 8) & 0xFF);
  cmd.data[6] = static_cast<uint8_t>((raw >> 16) & 0xFF);
  cmd.data[7] = static_cast<uint8_t>((raw >> 24) & 0xFF);
  return cmd;
}

MitCommand EncodeWriteParamU8(uint8_t motor_id, uint16_t index, uint8_t value) {
  MitCommand cmd;
  cmd.ext_id = BuildExtId(kCommWriteParam, 0, motor_id);
  cmd.data.fill(0);
  cmd.data[0] = static_cast<uint8_t>(index & 0xFF);
  cmd.data[1] = static_cast<uint8_t>(index >> 8);
  cmd.data[4] = value;
  return cmd;
}

// Type 22：把参数写入 Flash（Type 18 的写入断电即丢，要靠它保存）。
// save_slot = 1..8，对应 8 个参数槽位。
// Type 18 写 uint32 参数（0x7028 CAN_TIMEOUT：1 tick = 50 us，20000 = 1 s，0 = 禁用）。
// 老款固件/早期代码只写了 data[4] 单字节，等于把 100 ms 写成 5 tick = 0.25 ms。
MitCommand EncodeWriteParamU32(uint8_t motor_id, uint16_t index, uint32_t value) {
  MitCommand cmd;
  cmd.ext_id = BuildExtId(kCommWriteParam, 0, motor_id);
  cmd.data.fill(0);
  cmd.data[0] = static_cast<uint8_t>(index & 0xFF);
  cmd.data[1] = static_cast<uint8_t>(index >> 8);
  cmd.data[4] = static_cast<uint8_t>(value & 0xFF);
  cmd.data[5] = static_cast<uint8_t>((value >> 8) & 0xFF);
  cmd.data[6] = static_cast<uint8_t>((value >> 16) & 0xFF);
  cmd.data[7] = static_cast<uint8_t>((value >> 24) & 0xFF);
  return cmd;
}
MitCommand EncodeSaveParam(uint8_t motor_id, uint8_t save_slot) {
  return SimpleCommand(kCommSaveParam, motor_id, save_slot == 0 ? 1 : save_slot);
}

// Type 23：改波特率。index: 1=1M 2=500K 3=250K 4=125K。
// 注意：改完立刻生效，之后必须用新波特率通信，否则失联。
MitCommand EncodeSetBaudrate(uint8_t motor_id, uint8_t baud_index) {
  return SimpleCommand(kCommSetBaudrate, motor_id, baud_index);
}

// Type 4 的特例：进参数模式（Byte1 = 0xC4），响应 Byte2 = 0x56，Byte3..6 = 版本号。
MitCommand EncodeReadVersion(uint8_t motor_id) {
  MitCommand cmd;
  cmd.ext_id = BuildExtId(kCommStop, 0, motor_id);
  cmd.data.fill(0);
  cmd.data[1] = 0xC4;
  return cmd;
}

uint32_t DecodeVersion(const std::array<uint8_t, kDlc>& data) {
  return (static_cast<uint32_t>(data[3]) << 24) |
         (static_cast<uint32_t>(data[4]) << 16) |
         (static_cast<uint32_t>(data[5]) << 8) |
         static_cast<uint32_t>(data[6]);
}

FaultFrame DecodeFault(uint32_t ext_id, const std::array<uint8_t, kDlc>& data) {
  FaultFrame f;
  f.motor_id = static_cast<uint8_t>(ext_id & 0xFFu);
  f.mode = static_cast<uint8_t>((ext_id >> 22) & 0x03u);
  f.fault_type = static_cast<uint8_t>((ext_id >> 16) & 0x3Fu);
  f.fault_bits = (static_cast<uint32_t>(data[0]) << 24) |
                 (static_cast<uint32_t>(data[1]) << 16) |
                 (static_cast<uint32_t>(data[2]) << 8) |
                 static_cast<uint32_t>(data[3]);
  f.warning_bits = (static_cast<uint32_t>(data[4]) << 24) |
                   (static_cast<uint32_t>(data[5]) << 16) |
                   (static_cast<uint32_t>(data[6]) << 8) |
                   static_cast<uint32_t>(data[7]);
  return f;
}

}  // namespace rc
