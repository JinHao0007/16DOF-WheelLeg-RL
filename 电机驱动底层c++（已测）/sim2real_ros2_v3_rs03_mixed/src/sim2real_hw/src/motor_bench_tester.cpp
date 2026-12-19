/**
 * @file motor_bench_tester.cpp
 * @brief Standalone Linux SocketCAN bare-motor bench tester (NO ROS2 dependency).
 *
 * Directly shares the exact same C++ headers as sim2real_hw_node:
 *   - sim2real_common/robstride_protocol.hpp
 *   - sim2real_common/deployment_contract.hpp
 *
 * Designed for testing loose bare motors (12x RS03 legs + 4x RS02 wheels) on a desk
 * with a shared 24V / 6S LiPo supply (~22-25V).
 *
 * Safety defaults:
 *   - Dry-run (read-only) unless --yes is explicitly provided
 *   - Bare-motor torque limits: RS03 = 3.0 Nm, RS02 = 2.0 Nm
 *   - Bare-motor velocity limit: 4.0 rad/s
 *   - Motor-side CAN timeout (0x7028): 500 ms (10000 ticks), cleared on clean exit
 *   - Ctrl+C / SIGTERM sends Type 4 DISABLE x3 immediately
 */

#include "sim2real_common/deployment_contract.hpp"
#include "sim2real_common/robstride_protocol.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <errno.h>
#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>

using namespace sim2real_common;

namespace
{

std::atomic<bool> g_stop_requested{false};

void signalHandler(int)
{
  g_stop_requested.store(true);
}

bool sendRaw(int fd, const RawCanFrame & f)
{
  if (fd < 0) {
    return false;
  }
  struct can_frame cf{};
  cf.can_id = (f.ext_id & kCanEffMask29) | CAN_EFF_FLAG;
  cf.can_dlc = f.dlc;
  std::memcpy(cf.data, f.data.data(), f.dlc);
  const ssize_t n = ::write(fd, &cf, sizeof(cf));
  return n == static_cast<ssize_t>(sizeof(cf));
}

bool recvRaw(int fd, struct can_frame & out, int timeout_us)
{
  if (fd < 0) {
    return false;
  }
  if (timeout_us > 0) {
    fd_set rdfs;
    FD_ZERO(&rdfs);
    FD_SET(fd, &rdfs);
    struct timeval tv{};
    tv.tv_sec = timeout_us / 1000000;
    tv.tv_usec = timeout_us % 1000000;
    const int ret = ::select(fd + 1, &rdfs, nullptr, nullptr, &tv);
    if (ret <= 0) {
      return false;
    }
  }
  const ssize_t n = ::read(fd, &out, sizeof(out));
  return n == static_cast<ssize_t>(sizeof(out));
}

int openCanSocket(const std::string & ifname)
{
  const int fd = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (fd < 0) {
    std::fprintf(stderr, "[ERROR] socket(PF_CAN) failed for %s: %s\n", ifname.c_str(), std::strerror(errno));
    return -1;
  }
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    ::close(fd);
    return -1;
  }
  struct ifreq ifr{};
  std::strncpy(ifr.ifr_name, ifname.c_str(), IFNAMSIZ - 1);
  if (::ioctl(fd, SIOCGIFINDEX, &ifr) < 0) {
    std::fprintf(stderr, "[ERROR] ioctl(SIOCGIFINDEX) failed for %s: %s\n", ifname.c_str(), std::strerror(errno));
    ::close(fd);
    return -1;
  }
  struct sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (::bind(fd, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
    std::fprintf(stderr, "[ERROR] bind() failed for %s: %s\n", ifname.c_str(), std::strerror(errno));
    ::close(fd);
    return -1;
  }
  return fd;
}

void drainSocket(int fd)
{
  struct can_frame cf{};
  while (recvRaw(fd, cf, 0)) {
  }
}

std::vector<std::string> detectGsUsbInterfaces()
{
  std::vector<std::string> found;
  namespace fs = std::filesystem;
  const fs::path net_dir("/sys/class/net");
  if (!fs::exists(net_dir)) {
    return found;
  }
  for (const auto & entry : fs::directory_iterator(net_dir)) {
    const std::string name = entry.path().filename().string();
    if (name.rfind("can", 0) != 0) {
      continue;
    }
    const fs::path driver_link = entry.path() / "device" / "driver";
    std::error_code ec;
    if (fs::exists(driver_link, ec)) {
      const fs::path target = fs::read_symlink(driver_link, ec);
      if (!ec && target.filename().string() == "gs_usb") {
        found.push_back(name);
      }
    }
  }
  std::sort(found.begin(), found.end());
  return found;
}

std::string queryUidHex(int fd, std::uint8_t motor_id, int timeout_ms = 60)
{
  drainSocket(fd);
  if (!sendRaw(fd, encodeGetDeviceIdFrame(motor_id))) {
    return "";
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  struct can_frame cf{};
  while (std::chrono::steady_clock::now() < deadline) {
    if (!recvRaw(fd, cf, 5000)) {
      continue;
    }
    if (!(cf.can_id & CAN_EFF_FLAG)) {
      continue;
    }
    const std::uint32_t eid = cf.can_id & CAN_EFF_MASK;
    if (extractCommType(eid) == kCommGetDeviceId && extractMotorId(eid) == motor_id) {
      char buf[32];
      std::snprintf(
        buf, sizeof(buf), "%02x%02x%02x%02x%02x%02x%02x%02x",
        cf.data[0], cf.data[1], cf.data[2], cf.data[3],
        cf.data[4], cf.data[5], cf.data[6], cf.data[7]);
      return std::string(buf);
    }
  }
  return "";
}

bool readParamSync(int fd, std::uint8_t motor_id, std::uint16_t param_id, ParamResponseFrame & out, int timeout_ms = 80)
{
  drainSocket(fd);
  if (!sendRaw(fd, encodeReadParamFrame(motor_id, param_id))) {
    return false;
  }
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  struct can_frame cf{};
  while (std::chrono::steady_clock::now() < deadline) {
    if (!recvRaw(fd, cf, 5000)) {
      continue;
    }
    if (!(cf.can_id & CAN_EFF_FLAG)) {
      continue;
    }
    std::array<std::uint8_t, 8> raw{};
    std::memcpy(raw.data(), cf.data, 8);
    ParamResponseFrame pr{};
    if (decodeParamResponseFrame(cf.can_id & CAN_EFF_MASK, raw, pr) &&
        pr.motor_id == motor_id && pr.param_id == param_id)
    {
      if (!isParamReadOk(pr)) {
        return false;
      }
      out = pr;
      return true;
    }
  }
  return false;
}

bool readVbusSync(int fd, std::uint8_t motor_id, float & vbus_out, std::uint16_t & used_param)
{
  ParamResponseFrame pr{};
  if (readParamSync(fd, motor_id, kParamVbus701C, pr)) {
    const float v = pr.asFloat();
    if (std::isfinite(v) && v > 0.1f && v < 100.0f) {
      vbus_out = v;
      used_param = kParamVbus701C;
      return true;
    }
  }
  if (readParamSync(fd, motor_id, kParamVbus3007, pr)) {
    const float v = pr.asFloat();
    if (std::isfinite(v) && v > 0.1f && v < 100.0f) {
      vbus_out = v;
      used_param = kParamVbus3007;
      return true;
    }
  }
  return false;
}

void disableTriple(int fd, std::uint8_t motor_id, bool clear_fault = false)
{
  for (int i = 0; i < 3; ++i) {
    sendRaw(fd, encodeDisableFrame(motor_id, clear_fault));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

int findJointIndex(const std::string & name)
{
  for (std::size_t i = 0; i < 16; ++i) {
    if (name == kJointLabels[i]) {
      return static_cast<int>(i);
    }
  }
  return -1;
}

int findMappedIndex(int logical_bus, int motor_id)
{
  for (std::size_t i = 0; i < 16; ++i) {
    if (DeploymentContract::kCanBusMap[i] == logical_bus &&
        DeploymentContract::kCanIdMap[i] == motor_id)
    {
      return static_cast<int>(i);
    }
  }
  return -1;
}

struct CliOptions
{
  std::string can_if;
  std::string front_if;
  std::string rear_if;
  bool scan{false};
  bool scan_all{false};
  bool test_all{false};
  bool disable_all{false};
  bool yes{false};
  std::string test_joint;
  int test_index{-1};
  double leg_amp_rad{0.50};
  double leg_kp{5.0};
  double leg_kd{0.8};
  double wheel_vel_rads{2.0};
  double wheel_kd{0.5};
};

void printUsage(const char * prog)
{
  std::printf(
    "Usage: %s [options]\n"
    "\n"
    "Bus selection (auto-detects gs_usb if omitted):\n"
    "  --can-if <iface>      Single interface mode (e.g. can0) for single bare-motor test\n"
    "  --front <iface>       Override logical Bus 1 (front) interface\n"
    "  --rear <iface>        Override logical Bus 2 (rear) interface\n"
    "\n"
    "Modes:\n"
    "  --scan                Read-only scan IDs 1..8 (UID, VBUS, MECH_POS, zero_sta, FAULT)\n"
    "  --scan-all            Read-only scan IDs 1..127\n"
    "  --test-joint <name>   Test one joint by name (e.g. fl_hip_abduction, fl_wheel)\n"
    "  --test-index <0..15>  Test one joint by contract index\n"
    "  --test-all            Interactively test all 16 motors one by one\n"
    "  --disable-all         Send Type 4 DISABLE x3 to IDs 1..8\n"
    "\n"
    "Safety / tuning:\n"
    "  --yes                 Actually enable and drive motor (default is read-only dry-run!)\n"
    "  --leg-amp <rad>       RS03 swing amplitude (default 0.50, clamped <= 1.20)\n"
    "  --leg-kp <val>        RS03 kp (default 5.0, clamped <= 15.0)\n"
    "  --leg-kd <val>        RS03 kd (default 0.8, clamped <= 3.0)\n"
    "  --wheel-vel <rad/s>   RS02 target speed (default 2.0, clamped <= 6.0)\n"
    "  --wheel-kd <val>      RS02 kd (default 0.5, clamped <= 2.0)\n",
    prog);
}

void scanBus(const std::string & ifname, int logical_bus, int fd, int id_start, int id_end)
{
  std::printf("\n=== SCAN %s (logical bus %d, IDs %d..%d, READ-ONLY) ===\n",
              ifname.c_str(), logical_bus, id_start, id_end);
  std::printf("%-4s %-18s %-6s %-18s %-9s %-10s %-8s %-8s\n",
              "ID", "Mapped Joint", "Model", "UID", "VBUS(V)", "MECH(rad)", "zero_sta", "FAULT");
  std::printf("----------------------------------------------------------------------------------------\n");
  int count = 0;
  for (int id = id_start; id <= id_end; ++id) {
    if (g_stop_requested.load()) {
      break;
    }
    const std::string uid = queryUidHex(fd, static_cast<std::uint8_t>(id), id_end > 16 ? 25 : 60);
    if (uid.empty()) {
      continue;
    }
    ++count;
    float vbus = 0.0f;
    std::uint16_t vbus_param = 0;
    const bool has_vbus = readVbusSync(fd, static_cast<std::uint8_t>(id), vbus, vbus_param);

    ParamResponseFrame p_pos{}, p_zero{}, p_fault{};
    const bool has_pos = readParamSync(fd, static_cast<std::uint8_t>(id), kParamMechPos, p_pos);
    const bool has_zero = readParamSync(fd, static_cast<std::uint8_t>(id), kParamZeroSta, p_zero);
    const bool has_fault = readParamSync(fd, static_cast<std::uint8_t>(id), kParamDrvFault, p_fault);

    const int idx = findMappedIndex(logical_bus, id);
    const char * jname = (idx >= 0) ? kJointLabels[idx] : "(unmapped)";
    const char * model = (idx >= 0) ? motorModelName(DeploymentContract::kMotorModelMap[idx]) : "?";

    char vbus_str[16], pos_str[16], zero_str[16], fault_str[16];
    if (has_vbus) {
      std::snprintf(vbus_str, sizeof(vbus_str), "%.2f", vbus);
    } else {
      std::snprintf(vbus_str, sizeof(vbus_str), "N/A");
    }
    if (has_pos) {
      std::snprintf(pos_str, sizeof(pos_str), "%+.4f", p_pos.asFloat());
    } else {
      std::snprintf(pos_str, sizeof(pos_str), "N/A");
    }
    if (has_zero) {
      std::snprintf(zero_str, sizeof(zero_str), "%u", static_cast<unsigned>(p_zero.asU8()));
    } else {
      std::snprintf(zero_str, sizeof(zero_str), "N/A");
    }
    if (has_fault) {
      std::snprintf(fault_str, sizeof(fault_str), "0x%04X", static_cast<unsigned>(p_fault.asU16()));
    } else {
      std::snprintf(fault_str, sizeof(fault_str), "Type2");
    }

    std::printf("%-4d %-18s %-6s %-18s %-9s %-10s %-8s %-8s\n",
                id, jname, model, uid.c_str(), vbus_str, pos_str, zero_str, fault_str);
  }
  std::printf("Total responding on %s: %d\n", ifname.c_str(), count);
}

bool testSingleMotor(int fd, const std::string & ifname, int idx, const CliOptions & opt)
{
  const std::uint8_t mid = static_cast<std::uint8_t>(DeploymentContract::kCanIdMap[idx]);
  const MotorModel model = DeploymentContract::kMotorModelMap[idx];
  const MotorLimits & lim = getMotorLimits(model);
  const bool is_wheel = (idx >= 12);
  const double dir = static_cast<double>(DeploymentContract::kDirectionMap[idx]);

  const float tau_limit_hw = (model == MotorModel::RS03) ? 3.0f : 2.0f;
  const float vel_limit_hw = 4.0f;
  const float tau_abort_nm = (model == MotorModel::RS03) ? 3.5f : 2.5f;

  std::printf("\n====================================================================\n");
  std::printf("TEST [%d] %s | %s:%u | model=%s | dir=%+.0f\n",
              idx, kJointLabels[idx], ifname.c_str(), mid, motorModelName(model), dir);
  std::printf("Limits: P=+-%.2f V=+-%.1f T=+-%.1f Kp=0..%.0f Kd=0..%.1f Kt=%.2f\n",
              lim.p_max, lim.v_max, lim.t_max, lim.kp_max, lim.kd_max, lim.kt_nm_per_arms);

  // 1. Strictly read-only preflight
  const std::string uid = queryUidHex(fd, mid, 80);
  if (uid.empty()) {
    std::printf("[FAIL] Preflight: motor did NOT reply to Type 0 GET_DEVICE_ID\n");
    return false;
  }
  float vbus = 0.0f;
  std::uint16_t vbus_param = 0;
  const bool has_vbus = readVbusSync(fd, mid, vbus, vbus_param);
  ParamResponseFrame p_pos{}, p_zero{}, p_fault{};
  const bool has_pos = readParamSync(fd, mid, kParamMechPos, p_pos);
  const bool has_zero = readParamSync(fd, mid, kParamZeroSta, p_zero);
  const bool has_fault = readParamSync(fd, mid, kParamDrvFault, p_fault);

  std::printf("Preflight: UID=%s | VBUS=%s (0x%04X) | MECH_POS=%s | zero_sta=%s | FAULT=%s\n",
              uid.c_str(),
              has_vbus ? (std::to_string(vbus) + "V").c_str() : "N/A",
              vbus_param,
              has_pos ? std::to_string(p_pos.asFloat()).c_str() : "N/A",
              has_zero ? std::to_string(p_zero.asU8()).c_str() : "N/A",
              has_fault ? std::to_string(p_fault.asU16()).c_str() : "N/A(Type2)");

  if (has_vbus) {
    if (vbus < 18.0f) {
      std::printf("[FAIL] VBUS %.2fV is below safe 18.0V floor!\n", vbus);
      return false;
    }
    if (model == MotorModel::RS02 && vbus > 28.0f) {
      std::printf("[FAIL] DANGER! RS02 wheel VBUS %.2fV exceeds 28.0V max! Aborting!\n", vbus);
      return false;
    }
    if (model == MotorModel::RS03 && vbus > 60.0f) {
      std::printf("[FAIL] DANGER! RS03 VBUS %.2fV exceeds 60.0V max! Aborting!\n", vbus);
      return false;
    }
    if (model == MotorModel::RS03 && vbus < 24.0f) {
      std::printf("[WARN] RS03 running on %.2fV (<24V datasheet min). OK for unloaded desk test, may trip undervoltage under load.\n", vbus);
    }
  }
  if (has_fault && p_fault.asU16() != 0) {
    std::printf("[WARN] Motor has existing fault code 0x%04X\n", p_fault.asU16());
  }

  if (!opt.yes) {
    std::printf("[DRY-RUN] Read-only preflight PASSED. Re-run with --yes to enable and gently drive this motor.\n");
    return true;
  }

  // 2. Active bare-motor drive verification
  const double start_pos = has_pos ? static_cast<double>(p_pos.asFloat()) : 0.0;
  std::printf("Driving: hw_torque_lim=%.1f Nm, hw_vel_lim=%.1f rad/s, CAN_TIMEOUT=500 ms\n",
              tau_limit_hw, vel_limit_hw);
  if (!is_wheel) {
    std::printf("Leg plan: cosine swing %+.2f rad (raw) and return over 3.0s, kp=%.1f kd=%.2f\n",
                dir * opt.leg_amp_rad, opt.leg_kp, opt.leg_kd);
  } else {
    std::printf("Wheel plan: velocity ramp to %+.2f rad/s (raw) over 2.5s, kd=%.2f\n",
                dir * opt.wheel_vel_rads, opt.wheel_kd);
  }

  // Clear fault -> set MIT mode 0 -> enable -> write gentle limits -> set 500ms CAN timeout
  disableTriple(fd, mid, true);
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  sendRaw(fd, encodeWriteParamU8Frame(mid, kParamRunMode, 0u));
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
  sendRaw(fd, encodeEnableFrame(mid));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  sendRaw(fd, encodeWriteParamFloatFrame(mid, kParamVelocityLimit, vel_limit_hw));
  sendRaw(fd, encodeWriteParamFloatFrame(mid, kParamTorqueLimit, tau_limit_hw));
  sendRaw(fd, encodeWriteParamU32Frame(mid, kParamCanTimeout, 10000u));  // 500 ms
  drainSocket(fd);

  const double duration_s = is_wheel ? 2.5 : 3.0;
  const auto t0 = std::chrono::steady_clock::now();
  auto last_fb_time = t0;
  int fb_count = 0;
  double max_abs_delta = 0.0;
  double max_abs_vel = 0.0;
  double max_abs_tau = 0.0;
  double max_temp_c = 0.0;
  bool signed_ok = false;
  bool abort_fault = false;
  std::string abort_reason;

  while (!g_stop_requested.load()) {
    const auto now = std::chrono::steady_clock::now();
    const double t = std::chrono::duration<double>(now - t0).count();
    if (t >= duration_s) {
      break;
    }

    if (!is_wheel) {
      // Smooth cosine swing: 0 -> +amp -> 0
      const double phase = t / duration_s;
      const double s = 0.5 * (1.0 - std::cos(2.0 * kPi * phase));
      const double target_raw = start_pos + dir * opt.leg_amp_rad * s;
      const double kp_ramp = opt.leg_kp * std::min(1.0, t / 0.3);
      sendRaw(fd, encodeOperationFrame(mid, lim, target_raw, 0.0, kp_ramp, opt.leg_kd, 0.0));
    } else {
      // Smooth trapezoid: ramp up 0.6s, hold 1.3s, ramp down 0.6s
      double scale = 1.0;
      if (t < 0.6) {
        scale = t / 0.6;
      } else if (t > 1.9) {
        scale = std::max(0.0, (2.5 - t) / 0.6);
      }
      const double vel_raw = dir * opt.wheel_vel_rads * scale;
      sendRaw(fd, encodeOperationFrame(mid, lim, 0.0, vel_raw, 0.0, opt.wheel_kd, 0.0));
    }

    // Drain feedback frames for up to 10 ms (100 Hz control loop)
    struct can_frame cf{};
    const auto loop_end = now + std::chrono::milliseconds(10);
    while (std::chrono::steady_clock::now() < loop_end) {
      if (!recvRaw(fd, cf, 2000)) {
        continue;
      }
      if (!(cf.can_id & CAN_EFF_FLAG)) {
        continue;
      }
      std::array<std::uint8_t, 8> raw{};
      std::memcpy(raw.data(), cf.data, 8);
      FeedbackFrame fb{};
      if (decodeFeedbackFrame(cf.can_id & CAN_EFF_MASK, raw, lim, fb) && fb.motor_id == mid) {
        ++fb_count;
        last_fb_time = std::chrono::steady_clock::now();
        const double delta = fb.pos_rad - start_pos;
        max_abs_delta = std::max(max_abs_delta, std::fabs(delta));
        max_abs_vel = std::max(max_abs_vel, std::fabs(fb.vel_rads));
        max_abs_tau = std::max(max_abs_tau, std::fabs(fb.torque_nm));
        max_temp_c = std::max(max_temp_c, fb.temp_c);
        if (!is_wheel && (delta * dir) > 0.10) {
          signed_ok = true;
        }
        if (is_wheel && (fb.vel_rads * dir) > 0.50) {
          signed_ok = true;
        }
        if (fb.fault_bits != 0) {
          abort_fault = true;
          abort_reason = "Type 2 fault_bits=" + std::to_string(fb.fault_bits);
          break;
        }
        if (std::fabs(fb.torque_nm) > tau_abort_nm) {
          abort_fault = true;
          abort_reason = "torque exceeded watchdog (" + std::to_string(fb.torque_nm) + " Nm)";
          break;
        }
        if (fb.temp_c > 75.0) {
          abort_fault = true;
          abort_reason = "temperature exceeded 75C (" + std::to_string(fb.temp_c) + " C)";
          break;
        }
      }
    }

    if (abort_fault) {
      break;
    }
    const double fb_age = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_fb_time).count();
    if (t > 0.35 && fb_age > 0.30) {
      abort_fault = true;
      abort_reason = "feedback timeout > 0.30s";
      break;
    }
  }

  // Always disable motor x3 on exit
  disableTriple(fd, mid, false);
  if (!g_stop_requested.load() && !abort_fault) {
    // Restore CAN_TIMEOUT = 0 on clean exit
    sendRaw(fd, encodeWriteParamU32Frame(mid, kParamCanTimeout, 0u));
  }

  const bool passed =
    !g_stop_requested.load() &&
    !abort_fault &&
    fb_count >= 20 &&
    signed_ok &&
    (is_wheel ? (max_abs_vel >= 0.80) : (max_abs_delta >= 0.20));

  std::printf("Result: fb_count=%d | max|dpos|=%.3f rad | max|vel|=%.2f rad/s | max|tau|=%.2f Nm | maxT=%.1f C\n",
              fb_count, max_abs_delta, max_abs_vel, max_abs_tau, max_temp_c);
  if (g_stop_requested.load()) {
    std::printf("[ABORT] Interrupted by signal; motor disabled x3.\n");
    return false;
  }
  if (abort_fault) {
    std::printf("[FAIL] Watchdog aborted: %s\n", abort_reason.c_str());
    return false;
  }
  if (!passed) {
    std::printf("[FAIL] Tracking check failed (signed_ok=%d, fb_count=%d). Check power, ID, mode, or motor model!\n",
                signed_ok ? 1 : 0, fb_count);
    return false;
  }
  std::printf("[PASS] [%d] %s (%s) verified OK!\n", idx, kJointLabels[idx], motorModelName(model));
  return true;
}

}  // namespace

int main(int argc, char ** argv)
{
  std::signal(SIGINT, signalHandler);
  std::signal(SIGTERM, signalHandler);

  CliOptions opt;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return 0;
    } else if (arg == "--can-if" && i + 1 < argc) {
      opt.can_if = argv[++i];
    } else if (arg == "--front" && i + 1 < argc) {
      opt.front_if = argv[++i];
    } else if (arg == "--rear" && i + 1 < argc) {
      opt.rear_if = argv[++i];
    } else if (arg == "--scan") {
      opt.scan = true;
    } else if (arg == "--scan-all") {
      opt.scan = true;
      opt.scan_all = true;
    } else if (arg == "--test-all") {
      opt.test_all = true;
    } else if (arg == "--disable-all") {
      opt.disable_all = true;
    } else if (arg == "--yes") {
      opt.yes = true;
    } else if (arg == "--test-joint" && i + 1 < argc) {
      opt.test_joint = argv[++i];
    } else if (arg == "--test-index" && i + 1 < argc) {
      opt.test_index = std::atoi(argv[++i]);
    } else if (arg == "--leg-amp" && i + 1 < argc) {
      opt.leg_amp_rad = std::clamp(std::atof(argv[++i]), 0.10, 1.20);
    } else if (arg == "--leg-kp" && i + 1 < argc) {
      opt.leg_kp = std::clamp(std::atof(argv[++i]), 1.0, 15.0);
    } else if (arg == "--leg-kd" && i + 1 < argc) {
      opt.leg_kd = std::clamp(std::atof(argv[++i]), 0.1, 3.0);
    } else if (arg == "--wheel-vel" && i + 1 < argc) {
      opt.wheel_vel_rads = std::clamp(std::atof(argv[++i]), 0.5, 6.0);
    } else if (arg == "--wheel-kd" && i + 1 < argc) {
      opt.wheel_kd = std::clamp(std::atof(argv[++i]), 0.1, 2.0);
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      printUsage(argv[0]);
      return 2;
    }
  }

  if (!opt.scan && !opt.test_all && !opt.disable_all && opt.test_joint.empty() && opt.test_index < 0) {
    printUsage(argv[0]);
    return 2;
  }

  // Resolve CAN interfaces
  std::string bus1_name = opt.front_if;
  std::string bus2_name = opt.rear_if;
  bool single_if_mode = !opt.can_if.empty();
  if (single_if_mode) {
    bus1_name = opt.can_if;
    bus2_name = opt.can_if;
  } else if (bus1_name.empty() || bus2_name.empty()) {
    const auto gs = detectGsUsbInterfaces();
    if (gs.empty()) {
      std::fprintf(stderr, "[ERROR] No gs_usb CAN interface detected. Pass --can-if <iface> or bring up CAN first.\n");
      return 1;
    }
    if (gs.size() == 1) {
      bus1_name = bus1_name.empty() ? gs[0] : bus1_name;
      bus2_name = bus2_name.empty() ? gs[0] : bus2_name;
      single_if_mode = true;
      std::printf("[INFO] Detected 1 gs_usb interface: %s (single-bus mode)\n", gs[0].c_str());
    } else {
      bus1_name = bus1_name.empty() ? gs[0] : bus1_name;
      bus2_name = bus2_name.empty() ? gs[1] : bus2_name;
      std::printf("[INFO] Auto-detected gs_usb buses: bus1(front)=%s, bus2(rear)=%s\n",
                  bus1_name.c_str(), bus2_name.c_str());
    }
  }

  const int fd1 = openCanSocket(bus1_name);
  if (fd1 < 0) {
    return 1;
  }
  const int fd2 = (bus2_name == bus1_name) ? fd1 : openCanSocket(bus2_name);
  if (fd2 < 0) {
    ::close(fd1);
    return 1;
  }

  int exit_code = 0;

  if (opt.disable_all) {
    std::printf("Sending Type 4 DISABLE x3 to IDs 1..8...\n");
    for (std::uint8_t id = 1; id <= 8; ++id) {
      disableTriple(fd1, id, false);
      if (fd2 != fd1) {
        disableTriple(fd2, id, false);
      }
    }
    std::printf("Done.\n");
  } else if (opt.scan) {
    const int id_end = opt.scan_all ? 127 : 8;
    scanBus(bus1_name, 1, fd1, 1, id_end);
    if (fd2 != fd1) {
      scanBus(bus2_name, 2, fd2, 1, id_end);
    }
  } else if (opt.test_all) {
    int pass_count = 0;
    int fail_count = 0;
    for (int i = 0; i < 16; ++i) {
      if (g_stop_requested.load()) {
        break;
      }
      const int lbus = DeploymentContract::kCanBusMap[i];
      const int fd = (lbus == 1) ? fd1 : fd2;
      const std::string & iname = (lbus == 1) ? bus1_name : bus2_name;
      std::printf("\nNext: [%d] %s (bus=%d/%s, id=%d, model=%s). Press Enter to run (or 's' to skip, 'q' to quit): ",
                  i, kJointLabels[i], lbus, iname.c_str(),
                  DeploymentContract::kCanIdMap[i],
                  motorModelName(DeploymentContract::kMotorModelMap[i]));
      std::string line;
      if (!std::getline(std::cin, line)) {
        break;
      }
      if (line == "q" || line == "Q") {
        break;
      }
      if (line == "s" || line == "S") {
        continue;
      }
      if (testSingleMotor(fd, iname, i, opt)) {
        ++pass_count;
      } else {
        ++fail_count;
      }
    }
    std::printf("\n=== SUMMARY: PASS=%d, FAIL=%d ===\n", pass_count, fail_count);
    exit_code = (fail_count == 0) ? 0 : 1;
  } else {
    int idx = opt.test_index;
    if (!opt.test_joint.empty()) {
      idx = findJointIndex(opt.test_joint);
    }
    if (idx < 0 || idx >= 16) {
      std::fprintf(stderr, "[ERROR] Invalid joint name/index. Valid names:\n");
      for (int i = 0; i < 16; ++i) {
        std::fprintf(stderr, "  %2d: %s (bus=%d id=%d %s)\n",
                     i, kJointLabels[i],
                     DeploymentContract::kCanBusMap[i],
                     DeploymentContract::kCanIdMap[i],
                     motorModelName(DeploymentContract::kMotorModelMap[i]));
      }
      exit_code = 2;
    } else {
      const int lbus = DeploymentContract::kCanBusMap[idx];
      const int fd = (lbus == 1 || single_if_mode) ? fd1 : fd2;
      const std::string & iname = (lbus == 1 || single_if_mode) ? bus1_name : bus2_name;
      exit_code = testSingleMotor(fd, iname, idx, opt) ? 0 : 1;
    }
  }

  if (fd2 != fd1 && fd2 >= 0) {
    ::close(fd2);
  }
  ::close(fd1);
  return exit_code;
}
