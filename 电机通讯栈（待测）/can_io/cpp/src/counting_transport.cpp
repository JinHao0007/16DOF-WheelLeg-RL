// 计数装饰器：WithStats(inner) 给任意传输加收发统计。
//
// 为什么用装饰器而不是在每个实现里加计数：
//   1. 实现类（SocketCAN / 达妙 / 回环）保持"只做一件事"；
//   2. 将来换第三种适配器，统计自动跟着走；
//   3. 回环测试也能验证统计逻辑本身。
#include "can_io/can_transport.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace rc {
namespace {

class CountingTransport : public CanTransport {
 public:
  explicit CountingTransport(std::unique_ptr<CanTransport> inner) : inner_(std::move(inner)) {}

  bool Open() override { return inner_ != nullptr && inner_->Open(); }
  void Close() override {
    if (inner_) inner_->Close();
  }

  bool Send(const CanFrame& frame) override {
    const bool ok = (inner_ != nullptr) && inner_->Send(frame);
    if (ok) {
      ++stats_.tx;
    } else {
      ++stats_.tx_failed;
    }
    return ok;
  }

  int Recv(std::vector<CanFrame>& out) override {
    if (!inner_) return 0;
    ++stats_.rx_batches;
    const int n = inner_->Recv(out);
    if (n > 0) stats_.rx += static_cast<uint64_t>(n);
    return n;
  }

  bool is_open() const override { return inner_ != nullptr && inner_->is_open(); }

  std::string description() const override {
    return inner_ ? "stats[" + inner_->description() + "]" : "stats[none]";
  }

  std::string last_error() const override { return inner_ ? inner_->last_error() : std::string(); }

  const Stats& stats() const override { return stats_; }
  void ResetStats() override { stats_ = Stats{}; }

 private:
  std::unique_ptr<CanTransport> inner_;
  Stats stats_;
};

}  // namespace

std::unique_ptr<CanTransport> WithStats(std::unique_ptr<CanTransport> inner) {
  if (!inner) return nullptr;
  return std::make_unique<CountingTransport>(std::move(inner));
}

}  // namespace rc
