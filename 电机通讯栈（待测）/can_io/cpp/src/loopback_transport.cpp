// 内存回环传输 + 传输层工厂。
//
// 用途：没有硬件（甚至在 Windows 上）也能跑通"发帧 → 假电机应答 → 收帧"。
// 语义与真总线一致：A 端 Send 的帧出现在 B 端 Recv 里，反之亦然。
#include "can_io/can_transport.hpp"

#include <deque>
#include <memory>
#include <string>
#include <vector>

namespace rc {
namespace {

struct LoopbackQueue {
  std::deque<CanFrame> frames;
};

class LoopbackTransport : public CanTransport {
 public:
  LoopbackTransport(std::string name, std::shared_ptr<LoopbackQueue> inbox,
                    std::shared_ptr<LoopbackQueue> peer_inbox)
      : name_(std::move(name)), inbox_(std::move(inbox)), peer_(std::move(peer_inbox)) {}

  bool Open() override {
    open_ = true;
    return true;
  }

  void Close() override {
    open_ = false;
    if (inbox_) inbox_->frames.clear();
  }

  bool is_open() const override { return open_; }

  std::string description() const override { return name_; }

  bool Send(const CanFrame& frame) override {
    if (!open_ || !peer_) return false;
    peer_->frames.push_back(frame);
    return true;
  }

  int Recv(std::vector<CanFrame>& out) override {
    if (!open_ || !inbox_) return 0;
    int count = 0;
    while (!inbox_->frames.empty()) {
      out.push_back(inbox_->frames.front());
      inbox_->frames.pop_front();
      ++count;
    }
    return count;
  }

 private:
  std::string name_;
  std::shared_ptr<LoopbackQueue> inbox_;
  std::shared_ptr<LoopbackQueue> peer_;
  bool open_{false};
};

}  // namespace

std::unique_ptr<CanTransport> MakeLoopback(const std::string& name) {
  auto inbox = std::make_shared<LoopbackQueue>();
  return std::make_unique<LoopbackTransport>(name, inbox, inbox);  // 自环
}

void MakeLoopbackPair(std::unique_ptr<CanTransport>& app, std::unique_ptr<CanTransport>& dev) {
  auto app_inbox = std::make_shared<LoopbackQueue>();
  auto dev_inbox = std::make_shared<LoopbackQueue>();
  app = std::make_unique<LoopbackTransport>("loopback:app", app_inbox, dev_inbox);
  dev = std::make_unique<LoopbackTransport>("loopback:dev", dev_inbox, app_inbox);
}

std::unique_ptr<CanTransport> MakeTransport(const std::string& spec, int bitrate) {
  const size_t colon = spec.find(':');
  std::string kind = (colon == std::string::npos) ? spec : spec.substr(0, colon);
  std::string arg = (colon == std::string::npos) ? std::string() : spec.substr(colon + 1);

  if (kind == "socketcan" || kind == "sc") {
    return MakeSocketCan(arg.empty() ? "can0" : arg, bitrate);
  }
  if (kind == "dm" || kind == "serial") {
    return MakeDmSerial(arg, bitrate);
  }
  if (kind == "loopback" || kind == "lb" || kind.empty()) {
    return MakeLoopback(arg.empty() ? "loopback:self" : "loopback:" + arg);
  }
  return nullptr;  // 未知类型由调用方报错
}

}  // namespace rc
