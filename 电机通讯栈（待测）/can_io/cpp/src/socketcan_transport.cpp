#include "can_io/can_transport.hpp"

#include <cerrno>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef __linux__
#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace rc {
namespace {

constexpr uint32_t kEffFlag = 0x80000000u;
constexpr uint32_t kRtrFlag = 0x40000000u;
constexpr uint32_t kErrFlag = 0x20000000u;
constexpr uint32_t kEffMask = 0x1FFFFFFFu;

std::string SetupHint(const std::string& dev) {
  return "SocketCAN 接口 " + dev +
         " 不可用。请先执行：\n"
         "  sudo ip link set " + dev + " type can bitrate 1000000\n"
         "  sudo ip link set " + dev + " up\n"
         "虚拟总线可改用：\n"
         "  sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && "
         "sudo ip link set vcan0 up";
}

class SocketCanTransport : public CanTransport {
 public:
  SocketCanTransport(std::string ifname, int bitrate)
      : ifname_(std::move(ifname)), bitrate_(bitrate) {}
  ~SocketCanTransport() override { Close(); }

  bool Open() override {
#ifdef __linux__
    fd_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
    if (fd_ < 0) {
      last_error_ = std::string("socket(PF_CAN) 失败：") + std::strerror(errno);
      return false;
    }
    struct ifreq ifr;
    std::memset(&ifr, 0, sizeof(ifr));
    std::strncpy(ifr.ifr_name, ifname_.c_str(), IFNAMSIZ - 1);
    if (::ioctl(fd_, SIOCGIFINDEX, &ifr) < 0) {
      last_error_ = SetupHint(ifname_);
      Close();
      return false;
    }
    struct sockaddr_can addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.can_family = AF_CAN;
    addr.can_ifindex = ifr.ifr_ifindex;
    if (::bind(fd_, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
      last_error_ = SetupHint(ifname_) + "\n底层错误：" + std::strerror(errno);
      Close();
      return false;
    }
    const int flags = ::fcntl(fd_, F_GETFL, 0);
    ::fcntl(fd_, F_SETFL, flags | O_NONBLOCK);
    return true;
#else
    last_error_ = "SocketCAN 只在 Linux 上可用（当前系统不是 Linux）";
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
    return "socketcan:" + ifname_ + "@" + std::to_string(bitrate_ / 1000) + "k";
  }

  std::string last_error() const override { return last_error_; }

  bool Send(const CanFrame& frame) override {
#ifdef __linux__
    if (fd_ < 0) return false;
    struct can_frame raw;
    std::memset(&raw, 0, sizeof(raw));
    raw.can_id = (frame.ext_id & kEffMask) | kEffFlag;
    raw.can_dlc = kDlc;
    std::memcpy(raw.data, frame.data.data(), kDlc);
    const ssize_t n = ::write(fd_, &raw, sizeof(raw));
    return n == static_cast<ssize_t>(sizeof(raw));
#else
    (void)frame;
    return false;
#endif
  }

  int Recv(std::vector<CanFrame>& out) override {
#ifdef __linux__
    if (fd_ < 0) return 0;
    int count = 0;
    for (int i = 0; i < 256; ++i) {
      struct can_frame raw;
      const ssize_t n = ::read(fd_, &raw, sizeof(raw));
      if (n < static_cast<ssize_t>(sizeof(raw))) break;
      if ((raw.can_id & kEffFlag) == 0) continue;                 // 只要扩展帧
      if (raw.can_id & (kRtrFlag | kErrFlag)) continue;           // 忽略远程帧/错误帧
      CanFrame frame;
      frame.ext_id = raw.can_id & kEffMask;
      const int dlc = (raw.can_dlc > kDlc) ? kDlc : raw.can_dlc;
      std::memset(frame.data.data(), 0, kDlc);
      std::memcpy(frame.data.data(), raw.data, dlc);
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
  std::string ifname_;
  int bitrate_;
  int fd_{-1};
  std::string last_error_;
};

}  // namespace

std::unique_ptr<CanTransport> MakeSocketCan(const std::string& ifname, int bitrate) {
  return std::make_unique<SocketCanTransport>(ifname, bitrate);
}

}  // namespace rc
