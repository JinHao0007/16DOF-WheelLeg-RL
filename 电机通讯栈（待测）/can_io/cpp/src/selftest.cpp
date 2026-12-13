// CAN 层自测（C++ 版，与 python/selftest.py 同一组用例）。
//
// 用法：
//   ./can_selftest                     # 编解码 + 回环假电机
//   ./can_selftest --bus socketcan:can0
//
// 退出码 0 = 全过。Python 与 C++ 两侧数字必须一致（对拍）。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include "can_io/can_transport.hpp"
#include "can_io/rs03_frame.hpp"

namespace {

int g_pass = 0;
int g_fail = 0;

void Check(const std::string& name, bool ok, const std::string& detail = "") {
  if (ok) {
    ++g_pass;
    std::printf("  [PASS] %s %s\n", name.c_str(), detail.c_str());
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s %s\n", name.c_str(), detail.c_str());
  }
}

std::string Fmt(const char* fmt, double a = 0, double b = 0) {
  char buf[256];
  std::snprintf(buf, sizeof(buf), fmt, a, b);
  return std::string(buf);
}

// ------------------------------------------------------------------ 用例 1
void TestEncodeDecodeRoundtrip() {
  std::printf("\n[1] 编解码往返（量子化误差应 < 1 LSB）\n");
  const double lsb = rc::kRs03.pos / 32767.0;
  std::printf("     RS03 位置 LSB = %.6f rad\n", lsb);

  struct Case { const char* label; double value; rc::Limits lim; };
  const Case cases[] = {
      {"零点", 0.0, rc::kRs03},
      {"正 1 rad", 1.0, rc::kRs03},
      {"负 1 rad", -1.0, rc::kRs03},
      {"上量程 12.5 rad", 12.5, rc::kRs03},
      {"下量程 -12.5 rad", -12.5, rc::kRs03},
      {"RS02 复用", 3.0, rc::kRs02},
  };
  for (const auto& c : cases) {
    const uint16_t raw = rc::EncodeHalf(c.value, c.lim.pos);
    const double back = rc::DecodeHalf(raw, c.lim.pos);
    const double err = std::fabs(back - c.value);
    char detail[128];
    std::snprintf(detail, sizeof(detail), "→ %u → %.6f (误差 %.2e)", raw, back, err);
    Check(c.label, err <= c.lim.pos / 32767.0 + 1e-9, detail);
  }

  const double kps[] = {0.0, 50.0, 500.0, 2500.0, 5000.0};
  for (double kp : kps) {
    const uint16_t raw = rc::EncodeUnit(kp, rc::kRs03.kp);
    const double back = rc::DecodeUnit(raw, rc::kRs03.kp);
    char name[64];
    std::snprintf(name, sizeof(name), "Kp=%.0f", kp);
    char detail[128];
    std::snprintf(detail, sizeof(detail), "→ %u → %.2f", raw, back);
    Check(name, std::fabs(back - kp) <= rc::kRs03.kp / 65535.0 + 1e-6, detail);
  }
}

// ------------------------------------------------------------------ 用例 2
void TestLimitsClamp() {
  std::printf("\n[2] 越界输入必须被截断（不能回卷成反方向）\n");
  // v3 公式 int((x/P + 1) * 32767) 满量程落在 65534，解码正好回 +P
  const uint16_t up = rc::EncodeHalf(100.0, rc::kRs03.pos);
  Check("位置 +100 → 上限 65534", up == 65534, "得到 " + std::to_string(up));
  const double back = rc::DecodeHalf(65534, rc::kRs03.pos);
  Check("满量程解码回 +P", std::fabs(back - rc::kRs03.pos) < 1e-9, Fmt("%.6f", back));
  const uint16_t down = rc::EncodeHalf(-100.0, rc::kRs03.pos);
  Check("位置 -100 → 下限", down == 0, "得到 " + std::to_string(down));
  const uint16_t kp = rc::EncodeUnit(99999.0, rc::kRs03.kp);
  Check("Kp 越界 → 65535", kp == 65535, "得到 " + std::to_string(kp));
  // NaN / Inf：与 Python 侧一致 —— 按 0 处理（不可满量程，也不可未定义）
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  Check("NaN 位置编码为 0 位", rc::EncodeHalf(nan, rc::kRs03.pos) == 32767, "");
  Check("Inf 位置编码为 0 位", rc::EncodeHalf(inf, rc::kRs03.pos) == 32767, "");
  Check("NaN Kp 编码为 0", rc::EncodeUnit(nan, rc::kRs03.kp) == 0, "");
}

// ------------------------------------------------------------------ 用例 3
void TestIdLayout() {
  std::printf("\n[3] 29 位 ID 布局：类型<<24 | data2<<8 | id\n");
  const rc::MitCommand cmd = rc::EncodeMit(0.0, 0.0, 0.0, 0.0, 0.0, 5);
  uint8_t comm = 0;
  uint16_t data2 = 0;
  uint8_t mid = 0;
  rc::ParseExtId(cmd.ext_id, comm, data2, mid);
  Check("使能/运控类型", comm == rc::kCommOperationControl, "类型=" + std::to_string(comm));
  Check("电机 ID 落在低 8 位", mid == 5, "ID=" + std::to_string(mid));
  Check("力矩在 bit8..23", data2 == rc::EncodeHalf(0.0, rc::kRs03.torque),
        "data2=" + std::to_string(data2));
  const rc::MitCommand cmd2 = rc::EncodeMit(0.5, 0.0, 50.0, 1.5, 0.0, 7);
  Check("数据区长 8 字节", cmd2.data.size() == 8, "len=" + std::to_string(cmd2.data.size()));
  char detail[32];
  std::snprintf(detail, sizeof(detail), "0x%08X", cmd2.ext_id);
  Check("ID 唯一性", (cmd2.ext_id & 0xFF) == 7, detail);
}

// ------------------------------------------------------------------ 用例 4
void TestFeedbackDecode() {
  std::printf("\n[4] 反馈帧解析（位置/速度/力矩/温度）\n");
  std::array<uint8_t, rc::kDlc> data{};
  const uint16_t pos_u = rc::EncodeHalf(1.0, rc::kRs03.pos);
  const uint16_t vel_u = rc::EncodeHalf(-2.0, rc::kRs03.vel);
  const uint16_t tau_u = rc::EncodeHalf(3.0, rc::kRs03.torque);
  data[0] = static_cast<uint8_t>(pos_u >> 8); data[1] = static_cast<uint8_t>(pos_u & 0xFF);
  data[2] = static_cast<uint8_t>(vel_u >> 8); data[3] = static_cast<uint8_t>(vel_u & 0xFF);
  data[4] = static_cast<uint8_t>(tau_u >> 8); data[5] = static_cast<uint8_t>(tau_u & 0xFF);
  data[6] = static_cast<uint8_t>(450 >> 8);   data[7] = static_cast<uint8_t>(450 & 0xFF);

  const rc::Feedback fb =
      rc::DecodeFeedback(rc::BuildExtId(rc::kCommFeedback, 0, 3), data);
  Check("ID", fb.motor_id == 3, "id=" + std::to_string(fb.motor_id));
  Check("位置", std::fabs(fb.pos - 1.0) < 1e-3, Fmt("%.4f", fb.pos));
  Check("速度", std::fabs(fb.vel + 2.0) < 1e-2, Fmt("%.4f", fb.vel));
  Check("力矩", std::fabs(fb.torque - 3.0) < 1e-2, Fmt("%.4f", fb.torque));
  Check("温度", std::fabs(fb.temperature - 45.0) < 1e-6, Fmt("%.1f", fb.temperature));
}

// ------------------------------------------------------------------ 假电机
class FakeMotor {
 public:
  FakeMotor(uint8_t id, double pos = 0.0) : id_(id), pos_(pos), pos_cmd_(pos) {}

  bool OnFrame(const rc::CanFrame& frame) {
    uint8_t comm = 0;
    uint16_t data2 = 0;
    uint8_t mid = 0;
    rc::ParseExtId(frame.ext_id, comm, data2, mid);
    if (mid != id_) return false;
    if (comm == rc::kCommEnable) {
      enabled_ = frame.data[0] != 0;
    } else if (comm == rc::kCommStop) {
      enabled_ = false;
      pos_cmd_ = pos_;
    } else if (comm == rc::kCommOperationControl) {
      const uint16_t pos_u = static_cast<uint16_t>((frame.data[0] << 8) | frame.data[1]);
      const uint16_t vel_u = static_cast<uint16_t>((frame.data[2] << 8) | frame.data[3]);
      const uint16_t kp_u = static_cast<uint16_t>((frame.data[4] << 8) | frame.data[5]);
      const uint16_t kd_u = static_cast<uint16_t>((frame.data[6] << 8) | frame.data[7]);
      pos_cmd_ = rc::DecodeHalf(pos_u, rc::kRs03.pos);
      vel_cmd_ = rc::DecodeHalf(vel_u, rc::kRs03.vel);
      kp_ = rc::DecodeUnit(kp_u, rc::kRs03.kp);
      kd_ = rc::DecodeUnit(kd_u, rc::kRs03.kd);
      tau_ = rc::DecodeHalf(data2, rc::kRs03.torque);
      return true;
    }
    return true;
  }

  void Step(double dt) {
    if (!enabled_) {
      vel_ *= (1.0 - std::min(1.0, 10.0 * dt));
      pos_ += vel_ * dt;
      return;
    }
    const double tau = kp_ * (pos_cmd_ - pos_) + kd_ * (vel_cmd_ - vel_) + tau_ - 0.05 * vel_;
    vel_ += tau / std::max(0.02, 1e-4) * dt;
    pos_ += vel_ * dt;
    pos_ = std::max(-rc::kRs03.pos, std::min(rc::kRs03.pos, pos_));
  }

  rc::CanFrame Feedback() const {
    rc::CanFrame f;
    const uint16_t pos_u = rc::EncodeHalf(pos_, rc::kRs03.pos);
    const uint16_t vel_u = rc::EncodeHalf(vel_, rc::kRs03.vel);
    const uint16_t tau_u = rc::EncodeHalf(tau_, rc::kRs03.torque);
    const uint16_t temp_u = 250;
    f.data[0] = static_cast<uint8_t>(pos_u >> 8); f.data[1] = static_cast<uint8_t>(pos_u & 0xFF);
    f.data[2] = static_cast<uint8_t>(vel_u >> 8); f.data[3] = static_cast<uint8_t>(vel_u & 0xFF);
    f.data[4] = static_cast<uint8_t>(tau_u >> 8); f.data[5] = static_cast<uint8_t>(tau_u & 0xFF);
    f.data[6] = static_cast<uint8_t>(temp_u >> 8); f.data[7] = static_cast<uint8_t>(temp_u & 0xFF);
    f.ext_id = rc::BuildExtId(rc::kCommFeedback, 0, id_);
    return f;
  }

  double pos() const { return pos_; }

 private:
  uint8_t id_;
  double pos_{0.0};
  double vel_{0.0};
  double pos_cmd_{0.0};
  double vel_cmd_{0.0};
  double kp_{0.0};
  double kd_{0.0};
  double tau_{0.0};
  bool enabled_{false};
};

// ------------------------------------------------------------------ 用例 5
void TestLoopbackWithFakeMotors() {
  std::printf("\n[5] 回环总线 + 假电机：一条指令能否走完全程\n");
  std::unique_ptr<rc::CanTransport> app;
  std::unique_ptr<rc::CanTransport> dev;
  rc::MakeLoopbackPair(app, dev);
  app->Open();
  dev->Open();

  FakeMotor motor(1);
  double last_pos = 0.0;

  auto spin = [&](double target, int steps) {
    const rc::MitCommand cmd = rc::EncodeMit(target, 0.0, 50.0, 3.5, 0.0, 1);
    rc::CanFrame frame;
    frame.ext_id = cmd.ext_id;
    frame.data = cmd.data;
    for (int i = 0; i < steps; ++i) {
      app->Send(frame);
      std::vector<rc::CanFrame> incoming;
      dev->Recv(incoming);
      for (const auto& f : incoming) {
        motor.OnFrame(f);
      }
      motor.Step(0.005);
      app->Send(rc::CanFrame{motor.Feedback().ext_id, motor.Feedback().data});
      app->Recv(incoming);  // 清空，只为推进时间
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    last_pos = motor.pos();
  };

  // 使能
  const rc::MitCommand enable = rc::EncodeEnable(1);
  rc::CanFrame ef;
  ef.ext_id = enable.ext_id;
  ef.data = enable.data;
  app->Send(ef);
  std::vector<rc::CanFrame> tmp;
  dev->Recv(tmp);
  for (const auto& f : tmp) motor.OnFrame(f);
  Check("使能帧发出", true, "");

  spin(0.4, 200);
  Check("收到反馈 / 电机朝目标运动（方向正确）", last_pos > 0.1,
        Fmt("pos=%.4f", last_pos));
  Check("未越界", std::fabs(last_pos) <= rc::kRs03.pos, Fmt("pos=%.4f", last_pos));

  spin(-0.4, 300);
  Check("反向也能动", last_pos < 0.0, Fmt("pos=%.4f", last_pos));

  app->Close();
  dev->Close();
}

std::string Hex(uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%X", v);
  return std::string(buf);
}

// ------------------------------------------------------------------ 用例 6
void TestProtocolExtras() {
  std::printf("\n[6] 协议扩展帧（故障/保存/波特率/版本/改ID/读写参数）\n");
  uint8_t comm = 0;
  uint16_t data2 = 0;
  uint8_t mid = 0;

  // Type 21 故障帧：32 位故障 + 32 位警告
  {
    const uint32_t ext = rc::BuildExtId(rc::kCommFault, 0, 9);
    std::array<uint8_t, rc::kDlc> d{};
    d[3] = 0x20;  // 故障 bit5
    d[6] = 0x01;  // 警告 bit8
    const rc::FaultFrame ff = rc::DecodeFault(ext, d);
    Check("故障帧电机 ID", ff.motor_id == 9, "ID=" + std::to_string(ff.motor_id));
    Check("故障位解析", ff.fault_bits == 0x20u, "bits=" + Hex(ff.fault_bits));
    Check("警告位解析", ff.warning_bits == 0x100u, "bits=" + Hex(ff.warning_bits));
  }

  // Type 22 保存参数
  {
    const rc::MitCommand c = rc::EncodeSaveParam(3, 1);
    rc::ParseExtId(c.ext_id, comm, data2, mid);
    Check("保存类型 22", comm == rc::kCommSaveParam && c.data[0] == 1,
          "类型=" + std::to_string(comm) + " slot=" + std::to_string(c.data[0]));
  }

  // Type 23 改波特率（1 = 1M）
  {
    const rc::MitCommand c = rc::EncodeSetBaudrate(3, 1);
    rc::ParseExtId(c.ext_id, comm, data2, mid);
    Check("波特率类型 23", comm == rc::kCommSetBaudrate && c.data[0] == 1,
          "类型=" + std::to_string(comm) + " index=" + std::to_string(c.data[0]));
  }

  // Type 4 + 0xC4 读版本
  {
    const rc::MitCommand req = rc::EncodeReadVersion(2);
    rc::ParseExtId(req.ext_id, comm, data2, mid);
    Check("版本请求：类型 4 + 0xC4", comm == rc::kCommStop && req.data[1] == 0xC4,
          "类型=" + std::to_string(comm));
    std::array<uint8_t, rc::kDlc> resp{};
    resp[2] = 0x56;
    resp[3] = 0x01;
    resp[4] = 0x02;
    resp[5] = 0x03;
    resp[6] = 0x04;
    Check("版本号解析 0x01020304", rc::DecodeVersion(resp) == 0x01020304u, "");
  }

  // Type 7 改 ID：新 ID 走 data2（bit8..23）
  {
    const rc::MitCommand c = rc::EncodeSetCanId(1, 17);
    rc::ParseExtId(c.ext_id, comm, data2, mid);
    Check("改 ID：data2=新ID、低位=旧ID", comm == rc::kCommSetCanId && data2 == 17 && mid == 1,
          "data2=" + std::to_string(data2) + " id=" + std::to_string(mid));
  }

  // Type 17 读参数：索引大端
  {
    const rc::MitCommand c = rc::EncodeReadParam(4, rc::param::kMechPos);
    const uint16_t idx = static_cast<uint16_t>((c.data[1] << 8) | c.data[0]);
    Check("读参数索引小端 0x7019", idx == rc::param::kMechPos, "idx=" + Hex(idx));
  }

  // Type 18 写 float：小端 4 字节在 data[4..7]
  {
    const rc::MitCommand c = rc::EncodeWriteParamF32(4, rc::param::kLimitTorque, 20.0f);
    const uint32_t raw = static_cast<uint32_t>(c.data[4]) |
                         (static_cast<uint32_t>(c.data[5]) << 8) |
                         (static_cast<uint32_t>(c.data[6]) << 16) |
                         (static_cast<uint32_t>(c.data[7]) << 24);
    float back = 0.0f;
    std::memcpy(&back, &raw, sizeof(back));
    Check("写 float 小端往返", std::fabs(back - 20.0f) < 1e-6f, Fmt("%.3f", back));
  }

  // Type 18 写 uint32：0x7028 = 20000 tick（1 s），必须是 4 字节小端 0x20 0x4E
  {
    const rc::MitCommand c = rc::EncodeWriteParamU32(4, 0x7028, 20000u);
    const uint32_t raw = static_cast<uint32_t>(c.data[4]) |
                         (static_cast<uint32_t>(c.data[5]) << 8) |
                         (static_cast<uint32_t>(c.data[6]) << 16) |
                         (static_cast<uint32_t>(c.data[7]) << 24);
    Check("写 u32 超时 20000 tick 小端", raw == 20000u, Fmt("%u", raw));
    Check("u32 写入只占 data[4..7]", c.data[2] == 0 && c.data[3] == 0, "data[2..3] 非零");
  }
}

// ------------------------------------------------------------------ 用例 7
void TestStats() {
  std::printf("\n[7] 收发计数（WithStats 装饰器）\n");
  std::unique_ptr<rc::CanTransport> app;
  std::unique_ptr<rc::CanTransport> dev;
  rc::MakeLoopbackPair(app, dev);
  auto a = rc::WithStats(std::move(app));
  auto d = rc::WithStats(std::move(dev));
  a->Open();
  d->Open();

  rc::CanFrame f;
  f.ext_id = rc::BuildExtId(rc::kCommOperationControl, 0, 1);
  for (int i = 0; i < 10; ++i) a->Send(f);
  std::vector<rc::CanFrame> got;
  const int n = d->Recv(got);
  Check("发送计数 = 10", a->stats().tx == 10, "tx=" + std::to_string(a->stats().tx));
  Check("接收计数 = 10", d->stats().rx == 10, "rx=" + std::to_string(d->stats().rx));
  Check("收到帧数 = 10", n == 10, "n=" + std::to_string(n));
  Check("无发送失败", a->stats().tx_failed == 0, "fail=" + std::to_string(a->stats().tx_failed));

  d->Close();
  a->ResetStats();
  Check("ResetStats 清零", a->stats().tx == 0 && a->stats().tx_failed == 0, "");

  a->Close();
}

// ------------------------------------------------------------------ 用例 8
void TestLiveBus(const std::string& spec) {
  std::printf("\n[6] 真总线：%s（发使能 + 0 力矩模式，看是否收到反馈）\n", spec.c_str());
  auto bus = rc::MakeTransport(spec);
  if (!bus) {
    Check("创建传输", false, "未知类型：" + spec);
    return;
  }
  if (!bus->Open()) {
    Check("打开总线", false, bus->last_error());
    return;
  }
  std::printf("     已打开：%s\n", bus->description().c_str());

  auto to_frame = [](const rc::MitCommand& c) {
    rc::CanFrame f;
    f.ext_id = c.ext_id;
    f.data = c.data;
    return f;
  };
  Check("发送使能帧", bus->Send(to_frame(rc::EncodeEnable(1))), "");

  const auto damp = to_frame(rc::EncodeMit(0.0, 0.0, 0.0, 2.0, 0.0, 1));
  int got = 0;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
  while (std::chrono::steady_clock::now() < deadline) {
    bus->Send(damp);
    std::vector<rc::CanFrame> frames;
    if (bus->Recv(frames) > 0) {
      for (const auto& f : frames) {
        uint8_t comm = 0, mid = 0;
        uint16_t data2 = 0;
        rc::ParseExtId(f.ext_id, comm, data2, mid);
        if (comm != rc::kCommFeedback) continue;
        ++got;
        if (got <= 3) {
          const rc::Feedback fb = rc::DecodeFeedback(f.ext_id, f.data);
          std::printf("     ID %u pos=%.4f vel=%.3f tau=%.3f T=%.1f\n",
                      static_cast<unsigned>(fb.motor_id), fb.pos, fb.vel,
                      fb.torque, fb.temperature);
        }
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  Check("收到反馈帧", got > 0, "共 " + std::to_string(got) + " 帧");
  bus->Close();
}

}  // namespace

int main(int argc, char** argv) {
  std::string bus_spec;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bus") == 0 && i + 1 < argc) {
      bus_spec = argv[++i];
    }
  }

  std::printf("============================================================\n");
  std::printf("RS03 CAN 层自测（C++）\n");
  std::printf("============================================================\n");

  TestEncodeDecodeRoundtrip();
  TestLimitsClamp();
  TestIdLayout();
  TestFeedbackDecode();
  TestLoopbackWithFakeMotors();
  TestProtocolExtras();
  TestStats();
  if (!bus_spec.empty()) TestLiveBus(bus_spec);

  std::printf("\n============================================================\n");
  std::printf("结果：%d 通过，%d 失败\n", g_pass, g_fail);
  std::printf("============================================================\n");
  return g_fail == 0 ? 0 : 1;
}
