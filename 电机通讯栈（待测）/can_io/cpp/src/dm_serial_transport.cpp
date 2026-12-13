#include "can_io/can_transport.hpp"

#include <cerrno>
#include <cstring>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <termios.h>
#include <unistd.h>
#endif

namespace rc {
namespace {

constexpr uint8_t kSendHeader0 = 0x55;
constexpr uint8_t kSendHeader1 = 0xAA;
constexpr int kSendFrameLen = 30;
constexpr uint8_t kRecvHeader = 0xAA;
constexpr uint8_t kRecvTail = 0x55;
constexpr int kRecvFrameLen = 16;

int BaudrateIndex(int can_bitrate) {
  switch (can_bitrate) {
    case 1000000: return 0;
    case 800000: return 1;
    case 666667: return 2;
    case 500000: return 3;
    case 250000: return 4;
    case 125000: return 5;
    default: return -1;
  }
}

class DmSerialTransport : public CanTransport {
 public:
  DmSerialTransport(std::string port, int can_bitrate, bool request_feedback = true)
      : port_(std::move(port)), can_bitrate_(can_bitrate), request_feedback_(request_feedback) {}
  ~DmSerialTransport() override { Close(); }

  bool Open() override {
#ifdef __linux__
    const int idx = BaudrateIndex(can_bitrate_);
    if (idx < 0) {
      last_error_ = "不支持的 CAN 波特率：" + std::to_string(can_bitrate_);
      return false;
    }
    fd_ = ::open(port_.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
    if (fd_ < 0) {
      last_error_ = "打开串口 " + port_ + " 失败：" + std::strerror(errno);
      return false;
    }
    struct termios tio;
    if (::tcgetattr(fd_, &tio) == 0) {
      ::cfmakeraw(&tio);
      tio.c_cflag |= (CLOCAL | CREAD);
      tio.c_cc[VMIN] = 0;
      tio.c_cc[VTIME] = 0;
#ifdef B921600
      ::cfsetispeed(&tio, B921600);
      ::cfsetospeed(&tio, B921600);
#else
      last_error_ = "系统 termios 不支持 921600 波特率";
      Close();
      return false;
#endif
      ::tcsetattr(fd_, TCSANOW, &tio);
    }
    buf_.clear();
    SetCanBaudrate(idx);
    return true;
#else
    last_error_ = "达妙串口传输只在 Linux 上实现（Jetson 目标）";
    return false;
#endif
  }

  void Close() override {
#ifdef __linux__
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
#endif
  }

  bool is_open() const override { return fd_ >= 0; }

  std::string description() const override {
    return "dm:" + port_ + "@" + std::to_string(can_bitrate_ / 1000) + "k";
  }

  std::string last_error() const override { return last_error_; }

  bool Send(const CanFrame& frame) override {
#ifdef __linux__
    if (fd_ < 0) return false;
    uint8_t buf[kSendFrameLen] = {0};
    buf[0] = kSendHeader0;
    buf[1] = kSendHeader1;
    buf[2] = 0x1E;
    buf[3] = request_feedback_ ? 0x01 : 0x03;
    // [4..8) 发送次数 = 1，[8..12) 间隔 10 ms（小端）
    buf[4] = 1; buf[5] = 0; buf[6] = 0; buf[7] = 0;
    buf[8] = 10; buf[9] = 0; buf[10] = 0; buf[11] = 0;
    buf[12] = 1;  // 扩展帧
    buf[13] = static_cast<uint8_t>(frame.ext_id & 0xFF);
    buf[14] = static_cast<uint8_t>((frame.ext_id >> 8) & 0xFF);
    buf[15] = static_cast<uint8_t>((frame.ext_id >> 16) & 0xFF);
    buf[16] = static_cast<uint8_t>((frame.ext_id >> 24) & 0xFF);
    buf[17] = 0;  // 非远程帧
    buf[18] = kDlc;
    std::memcpy(&buf[21], frame.data.data(), kDlc);
    buf[29] = 0;  // CRC 占位
    const ssize_t n = ::write(fd_, buf, kSendFrameLen);
    return n == kSendFrameLen;
#else
    (void)frame;
    return false;
#endif
  }

  int Recv(std::vector<CanFrame>& out) override {
#ifdef __linux__
    if (fd_ < 0) return 0;
    uint8_t tmp[512];
    for (;;) {
      const ssize_t n = ::read(fd_, tmp, sizeof(tmp));
      if (n > 0) {
        buf_.insert(buf_.end(), tmp, tmp + n);
        continue;  // 再读一次，直到没数据
      }
      break;
    }
    int count = 0;
    while (true) {
      CanFrame frame;
      if (!PopFrame(frame)) break;
      out.push_back(frame);
      ++count;
    }
    return count;
#else
    (void)out;
    return 0;
#endif
  }

 private:
#ifdef __linux__
  void SetCanBaudrate(int index) {
    uint8_t cmd[5] = {0x55, 0x05, static_cast<uint8_t>(index & 0xFF), 0xAA, 0x55};
    (void)::write(fd_, cmd, sizeof(cmd));
    ::usleep(100 * 1000);  // 厂商要求等 100 ms 生效
  }
#endif

  bool PopFrame(CanFrame& frame) {
    while (buf_.size() >= static_cast<size_t>(kRecvFrameLen)) {
      // 找帧头
      size_t idx = 0;
      bool found = false;
      for (size_t i = 0; i < buf_.size(); ++i) {
        if (buf_[i] == kRecvHeader) {
          idx = i;
          found = true;
          break;
        }
      }
      if (!found) {
        buf_.clear();
        return false;
      }
      if (idx > 0) {
        buf_.erase(buf_.begin(), buf_.begin() + static_cast<long>(idx));
        if (buf_.size() < static_cast<size_t>(kRecvFrameLen)) return false;
      }
      if (buf_[kRecvFrameLen - 1] != kRecvTail) {
        buf_.pop_front();  // 假帧头
        continue;
      }
      std::array<uint8_t, kRecvFrameLen> raw{};
      for (int i = 0; i < kRecvFrameLen; ++i) raw[i] = buf_[static_cast<size_t>(i)];
      buf_.erase(buf_.begin(), buf_.begin() + kRecvFrameLen);

      const uint8_t fmt = raw[2];
      const int data_len = fmt & 0x3F;
      const bool ide = ((fmt >> 6) & 0x01) != 0;
      if (!ide) continue;  // 只关心扩展帧

      const uint32_t can_id = static_cast<uint32_t>(raw[3]) |
                              (static_cast<uint32_t>(raw[4]) << 8) |
                              (static_cast<uint32_t>(raw[5]) << 16) |
                              (static_cast<uint32_t>(raw[6]) << 24);
      const int len = (data_len > kDlc) ? kDlc : data_len;
      frame.ext_id = can_id & 0x1FFFFFFFu;
      frame.data.fill(0);
      for (int i = 0; i < len; ++i) frame.data[static_cast<size_t>(i)] = raw[static_cast<size_t>(7 + i)];
      return true;
    }
    return false;
  }

  std::string port_;
  int can_bitrate_;
  bool request_feedback_;
  int fd_{-1};
  std::deque<uint8_t> buf_;
  std::string last_error_;
};

}  // namespace

std::unique_ptr<CanTransport> MakeDmSerial(const std::string& port, int can_bitrate) {
  return std::make_unique<DmSerialTransport>(port, can_bitrate);
}

}  // namespace rc
