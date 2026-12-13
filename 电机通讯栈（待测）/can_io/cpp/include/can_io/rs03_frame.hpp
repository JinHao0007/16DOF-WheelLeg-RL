// RS03 帧层：29 位扩展 ID + MIT 编解码 + 全部命令/反馈/故障帧。
//
// 与 Python 侧 rs03_frame.py 逐字段等价（同一组量程、同一套截断规则、
// 同一份回归用例）。两者输出必须逐位一致——这是迁移的"对拍"基础。
//
// 量程来自《RS03 用户手册 20261030》P42：
//     位置 ±4π = ±12.566 rad   速度 ±20 rad/s   力矩 ±60 N·m
//     Kp 0~5000                Kd 0~100
//
// 帧层不持有任何 IO、不 sleep、不打日志——纯函数，可单测、可逐行翻译。
#ifndef CAN_IO_RS03_FRAME_HPP
#define CAN_IO_RS03_FRAME_HPP

#include <array>
#include <cstdint>

namespace rc {

constexpr int kDlc = 8;
constexpr double kPosLimit4Pi = 12.566370614359172;
constexpr uint16_t kU16Max = 65535;
constexpr uint16_t kU16Mid = 32767;
constexpr uint8_t kHostId = 0xFD;  // 主机（USB-CAN 侧）地址

// 通信类型（扩展 ID 的 bit28..24）
enum CommType : uint8_t {
  kCommOperationControl = 1,
  kCommFeedback = 2,
  kCommEnable = 3,
  kCommStop = 4,
  kCommSetZero = 6,
  kCommSetCanId = 7,
  kCommReadParam = 17,
  kCommWriteParam = 18,
  kCommFault = 21,
  kCommSaveParam = 22,
  kCommSetBaudrate = 23,
};

// 运控模式（写参数 0x7005）
enum RunMode : uint8_t {
  kModeOperation = 0,
  kModePositionPp = 1,
  kModeVelocity = 2,
  kModeCurrent = 3,
  kModeCsp = 5,
};

// 参数索引（见手册 P24 / P30）
namespace param {
constexpr uint16_t kRunMode = 0x7005;
constexpr uint16_t kLimitTorque = 0x700B;
constexpr uint16_t kLimitSpeed = 0x7017;
constexpr uint16_t kLimitCurrent = 0x7018;
constexpr uint16_t kMechPos = 0x7019;
constexpr uint16_t kMechVel = 0x701B;
constexpr uint16_t kVbus = 0x701C;
constexpr uint16_t kCanTimeout = 0x7028;
constexpr uint16_t kZeroSta = 0x7029;
constexpr uint16_t kEpsCanTime = 0x7026;
}  // namespace param

// 一台电机的物理量程（编码/解码共用）
struct Limits {
  double pos;
  double vel;
  double torque;
  double kp;
  double kd;
};

inline constexpr Limits kRs03{kPosLimit4Pi, 20.0, 60.0, 5000.0, 100.0};
inline constexpr Limits kRs02{kPosLimit4Pi, 44.0, 17.0, 500.0, 5.0};  // 仅回归对拍

struct MitCommand {
  uint32_t ext_id{0};
  std::array<uint8_t, kDlc> data{};
};

struct Feedback {
  uint8_t motor_id{0};
  double pos{0.0};
  double vel{0.0};
  double torque{0.0};
  double temperature{0.0};
  uint8_t mode{0};
  uint8_t faults{0};
};

// 故障帧（Type 21）：32 位故障位 + 32 位警告位。
// 位序按手册 P52 定义，字节序以真机回读为准（先按大端解析，便于对拍）。
struct FaultFrame {
  uint8_t motor_id{0};
  uint8_t mode{0};
  uint8_t fault_type{0};
  uint32_t fault_bits{0};
  uint32_t warning_bits{0};
};

// ---------------------------------------------------------------- 编解码原语
// 物理值 → u16，截断（与 Python int() 及 v3 的 (uint16_t) 强转一致）。
uint16_t EncodeHalf(double x, double half_range);
double DecodeHalf(uint16_t raw, double half_range);
uint16_t EncodeUnit(double x, double full_range);
double DecodeUnit(uint16_t raw, double full_range);

// ------------------------------------------------------------------ ID 组装
uint32_t BuildExtId(uint8_t comm_type, uint16_t data2, uint8_t motor_id);
void ParseExtId(uint32_t ext_id, uint8_t& comm_type, uint16_t& data2, uint8_t& motor_id);

// -------------------------------------------------------------------- 命令帧
MitCommand EncodeMit(double pos, double vel, double kp, double kd, double tau,
                     uint8_t motor_id, const Limits& limits = kRs03);
Feedback DecodeFeedback(uint32_t ext_id, const std::array<uint8_t, kDlc>& data,
                        const Limits& limits = kRs03);
FaultFrame DecodeFault(uint32_t ext_id, const std::array<uint8_t, kDlc>& data);

MitCommand EncodeEnable(uint8_t motor_id, bool clear_fault = true);
MitCommand EncodeStop(uint8_t motor_id, bool clear_fault = true);
MitCommand EncodeSetZero(uint8_t motor_id);
MitCommand EncodeSetCanId(uint8_t motor_id, uint8_t new_id);
MitCommand EncodeReadParam(uint8_t motor_id, uint16_t index);
MitCommand EncodeWriteParamF32(uint8_t motor_id, uint16_t index, float value);
MitCommand EncodeWriteParamU8(uint8_t motor_id, uint16_t index, uint8_t value);
MitCommand EncodeWriteParamU32(uint8_t motor_id, uint16_t index, uint32_t value);
MitCommand EncodeSaveParam(uint8_t motor_id, uint8_t save_slot = 1);
MitCommand EncodeSetBaudrate(uint8_t motor_id, uint8_t baud_index);
MitCommand EncodeReadVersion(uint8_t motor_id);
uint32_t DecodeVersion(const std::array<uint8_t, kDlc>& data);

}  // namespace rc

#endif  // CAN_IO_RS03_FRAME_HPP
