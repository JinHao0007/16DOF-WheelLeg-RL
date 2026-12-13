// CAN 传输层接口。
//
// 与 Python 侧 transport/base.py 一一对应：业务代码只认这五个方法。
// 差异（SocketCAN / 达妙串口 / 内存回环）全部关在实现里，
// 换适配器 = 换一个 MakeXxx()，业务零改动。
#ifndef CAN_IO_CAN_TRANSPORT_HPP
#define CAN_IO_CAN_TRANSPORT_HPP

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "can_io/rs03_frame.hpp"

namespace rc {

struct CanFrame {
  uint32_t ext_id{0};
  std::array<uint8_t, kDlc> data{};
};

// 收发计数。用来回答"总线上到底丢没丢帧"，是上真机的第一个观测量。
struct Stats {
  uint64_t tx{0};         // 成功发出的帧
  uint64_t rx{0};         // 收到的扩展帧
  uint64_t tx_failed{0};  // 发送失败（典型：TX 队列满 / 适配器掉线）
  uint64_t rx_batches{0}; // Recv 调用次数
};

class CanTransport {
 public:
  virtual ~CanTransport() = default;

  virtual bool Open() = 0;
  virtual void Close() = 0;
  // 发送一帧；返回 false 表示没发出去（不抛异常）
  virtual bool Send(const CanFrame& frame) = 0;
  // 取走当前所有帧（非阻塞），返回帧数
  virtual int Recv(std::vector<CanFrame>& out) = 0;
  virtual bool is_open() const = 0;
  virtual std::string description() const = 0;
  // 最近一次失败原因（便于日志）
  virtual std::string last_error() const { return {}; }
  // 计数（默认实现不统计；WithStats() 的包装器会统计）
  virtual const Stats& stats() const {
    static const Stats kEmpty{};
    return kEmpty;
  }
  virtual void ResetStats() {}
};

std::unique_ptr<CanTransport> MakeSocketCan(const std::string& ifname, int bitrate = 1000000);
std::unique_ptr<CanTransport> MakeDmSerial(const std::string& port, int can_bitrate = 1000000);
std::unique_ptr<CanTransport> MakeLoopback(const std::string& name);

// 返回一对互连的回环（业务端, 设备端），用于无硬件自测
void MakeLoopbackPair(std::unique_ptr<CanTransport>& app, std::unique_ptr<CanTransport>& dev);

// spec 形如 "socketcan:can0" / "dm:/dev/ttyACM0" / "loopback"
std::unique_ptr<CanTransport> MakeTransport(const std::string& spec, int bitrate = 1000000);

// 给任意传输加计数：WithStats(MakeTransport("socketcan:can0"))
// 装饰器模式——不改任何实现类，换适配器也不影响统计。
std::unique_ptr<CanTransport> WithStats(std::unique_ptr<CanTransport> inner);

}  // namespace rc

#endif  // CAN_IO_CAN_TRANSPORT_HPP
