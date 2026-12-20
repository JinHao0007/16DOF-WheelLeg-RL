#include "sim2real_hw/hardware_bridge_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstring>
#include <sstream>
#include <string>
#include <thread>

#include <sys/ioctl.h>
#include <sys/socket.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>

#include "rclcpp/executors/multi_threaded_executor.hpp"
#include "sim2real_common/deployment_contract.hpp"
#include "sim2real_common/robstride_protocol.hpp"

using namespace std::chrono_literals;

namespace sim2real_hw
{

// Protocol constants (single source of truth in sim2real_common/robstride_protocol.hpp)
const std::uint32_t COMM_ENABLE = sim2real_common::kCommEnable;
const std::uint32_t COMM_DISABLE = sim2real_common::kCommDisable;
const std::uint32_t COMM_WRITE_PARAMETER = sim2real_common::kCommWriteParam;
const std::uint32_t COMM_READ_PARAMETER = sim2real_common::kCommReadParam;
const std::uint32_t COMM_OPERATION_CONTROL = sim2real_common::kCommOperationControl;
const std::uint32_t COMM_SET_ZERO_POSITION = sim2real_common::kCommSetZero;
const std::uint16_t PARAM_MODE = sim2real_common::kParamRunMode;
const std::uint16_t PARAM_VELOCITY_LIMIT = sim2real_common::kParamVelocityLimit;
const std::uint16_t PARAM_TORQUE_LIMIT = sim2real_common::kParamTorqueLimit;
const std::uint16_t PARAM_CAN_TIMEOUT = sim2real_common::kParamCanTimeout;
const std::uint16_t PARAM_VBUS_701C = sim2real_common::kParamVbus701C;
const std::uint16_t PARAM_VBUS_3007 = sim2real_common::kParamVbus3007;
const std::uint16_t PARAM_DRV_FAULT = sim2real_common::kParamDrvFault;
const std::uint16_t PARAM_DRV_FAULT_DETAIL_1 = sim2real_common::kParamDrvFaultDetail1;
const std::uint16_t PARAM_DRV_FAULT_DETAIL_2 = sim2real_common::kParamDrvFaultDetail2;
const std::uint8_t HOST_ID = sim2real_common::kHostId;
constexpr int kMotorInitRetrySleepMs = 15;
constexpr int kMotorInitConfirmTimeoutMs = 120;
constexpr int kMotorRecoveryCooldownMs = 500;
constexpr std::uint32_t kMotorRecoveryTriggerStaleCount = 10;
constexpr std::uint32_t kMotorRecoveryAttemptLimit = 3;

inline float nearest_periodic(float val, float ref)
{
  float diff = val - ref;
  float wrapped = diff - 2.0f * static_cast<float>(M_PI) * std::floor((diff + static_cast<float>(M_PI)) / (2.0f * static_cast<float>(M_PI)));
  return ref + wrapped;
}

std::string extractJsonStringField(const std::string & payload, const std::string & key)
{
  const std::string needle = "\"" + key + "\":\"";
  const std::size_t start = payload.find(needle);
  if (start == std::string::npos) {
    return {};
  }

  const std::size_t value_start = start + needle.size();
  const std::size_t value_end = payload.find('"', value_start);
  if (value_end == std::string::npos) {
    return {};
  }

  return payload.substr(value_start, value_end - value_start);
}

std::string toLowerCopy(std::string value)
{
  std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return value;
}

HardwareBridgeNode::HardwareBridgeNode()
: Node("sim2real_hw_node")
{
  // 1. Declare and get parameters
  const std::string event_log_dir = declare_parameter<std::string>(
    "event_log_dir", "logs_v2_web");
  run_log_dir_ = event_log_dir;
  event_logger_.configure(event_log_dir, "sim2real_hw_events");
  target_timeout_ms_ = declare_parameter<double>("target_timeout_ms", 150.0);
  can0_name_ = declare_parameter<std::string>("can0_name", "can0");
  can1_name_ = declare_parameter<std::string>("can1_name", "can1");
  dry_run_ = declare_parameter<bool>("dry_run", true); // Default to dry-run for safety
  const std::vector<double> default_rough_pose(
    sim2real_common::DeploymentContract::kDefaultDofPos.begin(),
    sim2real_common::DeploymentContract::kDefaultDofPos.end());
  const std::vector<double> configured_rough_pose = declare_parameter<std::vector<double>>(
    "rough_default_dof_pos", default_rough_pose);
  if (configured_rough_pose.size() == rough_default_dof_pos_.size()) {
    for (std::size_t i = 0; i < rough_default_dof_pos_.size(); ++i) {
      rough_default_dof_pos_[i] = static_cast<float>(configured_rough_pose[i]);
    }
  } else {
    rough_default_dof_pos_ = sim2real_common::DeploymentContract::kDefaultDofPos;
    RCLCPP_WARN(
      get_logger(),
      "Parameter rough_default_dof_pos has %zu entries, expected 16. Falling back to deployment default pose.",
      configured_rough_pose.size());
  }
  active_default_dof_pos_ = rough_default_dof_pos_;
  const std::vector<double> default_crawl_pose = declare_parameter<std::vector<double>>(
    "crawl_default_dof_pos",
    std::vector<double>{
      0.2, 1.697, -2.650,
      -0.2, 1.697, -2.650,
      0.2, 1.697, -2.650,
      -0.2, 1.697, -2.650,
      0.0, 0.0, 0.0, 0.0
    });
  if (default_crawl_pose.size() == crawl_default_dof_pos_.size()) {
    for (std::size_t i = 0; i < crawl_default_dof_pos_.size(); ++i) {
      crawl_default_dof_pos_[i] = static_cast<float>(default_crawl_pose[i]);
    }
  } else {
    crawl_default_dof_pos_ = {
      0.2f, 1.697f, -2.650f,
      -0.2f, 1.697f, -2.650f,
      0.2f, 1.697f, -2.650f,
      -0.2f, 1.697f, -2.650f,
      0.0f, 0.0f, 0.0f, 0.0f
    };
    RCLCPP_WARN(
      get_logger(),
      "Parameter crawl_default_dof_pos has %zu entries, expected 16. Falling back to configured crawl pose.",
      default_crawl_pose.size());
  }
  const std::vector<double> default_wall_pose_param(
    rough_default_dof_pos_.begin(), rough_default_dof_pos_.end());
  const std::vector<double> default_wall_pose = declare_parameter<std::vector<double>>(
    "wall_default_dof_pos", default_wall_pose_param);
  if (default_wall_pose.size() == wall_default_dof_pos_.size()) {
    for (std::size_t i = 0; i < wall_default_dof_pos_.size(); ++i) {
      wall_default_dof_pos_[i] = static_cast<float>(default_wall_pose[i]);
    }
  } else {
    wall_default_dof_pos_ = rough_default_dof_pos_;
    RCLCPP_WARN(
      get_logger(),
      "Parameter wall_default_dof_pos has %zu entries, expected 16. Falling back to rough default pose.",
      default_wall_pose.size());
  }

  // Safety parameters
  safety_enabled_ = declare_parameter<bool>("safety_enabled", true);
  double max_target_offset = declare_parameter<double>("max_target_offset", 0.6);
  double model_switch_max_target_offset = declare_parameter<double>(
    "model_switch_max_target_offset", std::max(max_target_offset, 1.8));
  double hard_target_offset = declare_parameter<double>("hard_target_offset", 1.2);
  double max_ang_vel = declare_parameter<double>("max_ang_vel", 10.0);
  double max_tilt_z = declare_parameter<double>("max_tilt_z", -0.3);
  int clip_to_brake = declare_parameter<int>("clip_to_brake", 0);
  double imu_age_warn_ms = declare_parameter<double>("imu_age_warn_ms", 60.0);
  double imu_age_stop_ms = declare_parameter<double>("imu_age_stop_ms", 200.0);
  motor_temp_warn_c_ = static_cast<float>(declare_parameter<double>("motor_temp_warn_c", 100.0));
  motor_temp_fault_c_ = static_cast<float>(declare_parameter<double>("motor_temp_fault_c", 135.0));
  motor_bus_overvoltage_v_ = static_cast<float>(declare_parameter<double>("motor_bus_overvoltage_v", 60.0));
  // Control gains (default from DeploymentContract; override on CLI for gentle bare-motor bench test)
  leg_kp_ = std::max(0.0f, static_cast<float>(declare_parameter<double>(
    "leg_kp", sim2real_common::DeploymentContract::kLegKp)));
  leg_kd_ = std::max(0.0f, static_cast<float>(declare_parameter<double>(
    "leg_kd", sim2real_common::DeploymentContract::kLegKd)));
  wheel_kd_ = std::max(0.0f, static_cast<float>(declare_parameter<double>(
    "wheel_kd", sim2real_common::DeploymentContract::kWheelKd)));
  // Internal motor limits (clamped strictly to each model's datasheet envelope)
  const float raw_leg_vel_lim = static_cast<float>(declare_parameter<double>("leg_velocity_limit_rads", 20.0));
  const float raw_leg_tau_lim = static_cast<float>(declare_parameter<double>("leg_torque_limit_nm", 30.0));
  const float raw_wheel_vel_lim = static_cast<float>(declare_parameter<double>("wheel_velocity_limit_rads", 20.0));
  const float raw_wheel_tau_lim = static_cast<float>(declare_parameter<double>("wheel_torque_limit_nm", 17.0));
  leg_velocity_limit_rads_ = std::clamp(
    std::isfinite(raw_leg_vel_lim) ? raw_leg_vel_lim : 20.0f,
    0.5f, static_cast<float>(sim2real_common::kRs03Limits.v_max));
  leg_torque_limit_nm_ = std::clamp(
    std::isfinite(raw_leg_tau_lim) ? raw_leg_tau_lim : 30.0f,
    0.5f, static_cast<float>(sim2real_common::kRs03Limits.t_max));
  wheel_velocity_limit_rads_ = std::clamp(
    std::isfinite(raw_wheel_vel_lim) ? raw_wheel_vel_lim : 20.0f,
    0.5f, static_cast<float>(sim2real_common::kRs02Limits.v_max));
  wheel_torque_limit_nm_ = std::clamp(
    std::isfinite(raw_wheel_tau_lim) ? raw_wheel_tau_lim : 17.0f,
    0.5f, static_cast<float>(sim2real_common::kRs02Limits.t_max));
  // Per-group diagnostic thresholds (shared 24V/6S bench allows down to 18V on both groups)
  const float legacy_undervoltage_v = static_cast<float>(declare_parameter<double>("motor_bus_undervoltage_v", 18.0));
  leg_motor_bus_undervoltage_v_ = static_cast<float>(
    declare_parameter<double>("leg_motor_bus_undervoltage_v", legacy_undervoltage_v));
  leg_motor_current_warn_arms_ = static_cast<float>(
    declare_parameter<double>("leg_motor_current_warn_arms", 15.0));
  leg_motor_current_peak_arms_ = static_cast<float>(
    declare_parameter<double>("leg_motor_current_peak_arms", 24.0));
  leg_motor_torque_warn_nm_ = static_cast<float>(
    declare_parameter<double>("leg_motor_torque_warn_nm", 35.0));
  leg_motor_torque_peak_nm_ = static_cast<float>(
    declare_parameter<double>("leg_motor_torque_peak_nm", 55.0));
  wheel_motor_bus_undervoltage_v_ = static_cast<float>(
    declare_parameter<double>("wheel_motor_bus_undervoltage_v", legacy_undervoltage_v));
  wheel_motor_current_warn_arms_ = static_cast<float>(
    declare_parameter<double>("wheel_motor_current_warn_arms", 10.5));
  wheel_motor_current_peak_arms_ = static_cast<float>(
    declare_parameter<double>("wheel_motor_current_peak_arms", 14.0));
  wheel_motor_torque_warn_nm_ = static_cast<float>(
    declare_parameter<double>("wheel_motor_torque_warn_nm", 13.0));
  wheel_motor_torque_peak_nm_ = static_cast<float>(
    declare_parameter<double>("wheel_motor_torque_peak_nm", 17.0));
  diag_poll_period_s_ = declare_parameter<double>("motor_diag_poll_period_s", 0.10);
  wheel_no_effect_command_threshold_ = static_cast<float>(
    declare_parameter<double>("wheel_no_effect_command_threshold", 1.0));
  wheel_no_effect_min_response_ratio_ = static_cast<float>(
    declare_parameter<double>("wheel_no_effect_min_response_ratio", 0.20));
  wheel_no_effect_velocity_epsilon_ = static_cast<float>(
    declare_parameter<double>("wheel_no_effect_velocity_epsilon", 0.25));
  wheel_no_effect_max_temperature_c_ = static_cast<float>(
    declare_parameter<double>("wheel_no_effect_max_temperature_c", 90.0));
  wheel_no_effect_min_bus_voltage_v_ = static_cast<float>(
    declare_parameter<double>("wheel_no_effect_min_bus_voltage_v", 18.0));
  wheel_no_effect_command_warmup_cycles_ = static_cast<std::uint32_t>(
    declare_parameter<int>("wheel_no_effect_command_warmup_cycles", 12));
  wheel_no_effect_trigger_cycles_ = static_cast<std::uint32_t>(
    declare_parameter<int>("wheel_no_effect_trigger_cycles", 30));
  wheel_no_effect_attempt_limit_ = static_cast<std::uint32_t>(
    declare_parameter<int>("wheel_no_effect_attempt_limit", 2));
  wheel_no_effect_cooldown_ms_ = static_cast<std::uint32_t>(
    declare_parameter<int>("wheel_no_effect_cooldown_ms", 1200));
  wheel_recovery_verify_timeout_ms_ = static_cast<std::uint32_t>(
    declare_parameter<int>("wheel_recovery_verify_timeout_ms", 180));
  wheel_no_effect_diag_freshness_ms_ = static_cast<std::uint32_t>(
    declare_parameter<int>("wheel_no_effect_diag_freshness_ms", 350));
  wheel_no_effect_diag_request_period_ms_ = static_cast<std::uint32_t>(
    declare_parameter<int>("wheel_no_effect_diag_request_period_ms", 80));
  leg_no_effect_position_error_threshold_ = static_cast<float>(
    declare_parameter<double>("leg_no_effect_position_error_threshold", 0.18));
  leg_no_effect_velocity_epsilon_ = static_cast<float>(
    declare_parameter<double>("leg_no_effect_velocity_epsilon", 0.12));
  leg_no_effect_max_estimated_current_arms_ = static_cast<float>(
    declare_parameter<double>("leg_no_effect_max_estimated_current_arms", 4.0));
  leg_no_effect_max_abs_torque_nm_ = static_cast<float>(
    declare_parameter<double>("leg_no_effect_max_abs_torque_nm", 5.0));
  leg_no_effect_max_temperature_c_ = static_cast<float>(
    declare_parameter<double>("leg_no_effect_max_temperature_c", 100.0));
  leg_no_effect_min_bus_voltage_v_ = static_cast<float>(
    declare_parameter<double>("leg_no_effect_min_bus_voltage_v", 18.0));
  leg_no_effect_command_warmup_cycles_ = static_cast<std::uint32_t>(
    declare_parameter<int>("leg_no_effect_command_warmup_cycles", 40));
  leg_no_effect_trigger_cycles_ = static_cast<std::uint32_t>(
    declare_parameter<int>("leg_no_effect_trigger_cycles", 25));
  leg_no_effect_attempt_limit_ = static_cast<std::uint32_t>(
    declare_parameter<int>("leg_no_effect_attempt_limit", 2));
  leg_no_effect_cooldown_ms_ = static_cast<std::uint32_t>(
    declare_parameter<int>("leg_no_effect_cooldown_ms", 1200));
  leg_recovery_verify_timeout_ms_ = static_cast<std::uint32_t>(
    declare_parameter<int>("leg_recovery_verify_timeout_ms", 220));

  RCLCPP_INFO(get_logger(), "Initializing hardware bridge node (Dry run: %s)", dry_run_ ? "true" : "false");
  RCLCPP_INFO(get_logger(), "Event log file: %s", event_logger_.componentLogPath().c_str());
  RCLCPP_INFO(get_logger(), "Run log directory: %s", run_log_dir_.c_str());
  logEvent("INFO", "node_start", dry_run_ ? "Hardware bridge node started in dry-run mode." : "Hardware bridge node started.");
  if (safety_enabled_) {
    RCLCPP_INFO(get_logger(), "Safety monitoring is ENABLED (tilt threshold: %f, ang_vel threshold: %f)", max_tilt_z, max_ang_vel);
  } else {
    RCLCPP_WARN(get_logger(), "Safety monitoring is DISABLED!");
  }

  // 2. Set up logical motors mapping matching contract (12x RS03 legs + 4x RS02 wheels)
  // Mapping index in array matches joint ordering in kJointLabels
  for (std::size_t i = 0; i < 16; ++i) {
    motors_[i].direction = sim2real_common::DeploymentContract::kDirectionMap[i];
    motors_[i].offset = sim2real_common::DeploymentContract::kZeroOffsetMap[i];
    motors_[i].bus = sim2real_common::DeploymentContract::kCanBusMap[i];
    motors_[i].id = sim2real_common::DeploymentContract::kCanIdMap[i];
    motors_[i].model = sim2real_common::DeploymentContract::kMotorModelMap[i];
    RCLCPP_INFO(
      get_logger(),
      "Motor[%2zu] %-18s bus=%d id=%d model=%s dir=%+.0f offset=%+.3f",
      i,
      jointName(i),
      motors_[i].bus,
      motors_[i].id,
      sim2real_common::motorModelName(motors_[i].model),
      motors_[i].direction,
      motors_[i].offset);
  }
  RCLCPP_INFO(
    get_logger(),
    "Mixed limits: LEG(RS03) kp=%.1f kd=%.2f vel_lim=%.1f torque_lim=%.1f | WHEEL(RS02) kd=%.2f vel_lim=%.1f torque_lim=%.1f",
    leg_kp_, leg_kd_, leg_velocity_limit_rads_, leg_torque_limit_nm_,
    wheel_kd_, wheel_velocity_limit_rads_, wheel_torque_limit_nm_);

  // 3. Initialize filters & safety monitors
  lpf_legs_ = std::make_unique<sim2real_common::LowPassFilter>(5.0, 0.005, 12);
  lpf_wheels_ = std::make_unique<sim2real_common::LowPassFilter>(15.0, 0.005, 4);
  mahony_filter_ = std::make_unique<sim2real_common::MahonyFilter>(2.0f, 0.0f);

  safety_monitor_ = std::make_unique<sim2real_common::SafetyMonitor>(
    static_cast<float>(max_target_offset),
    static_cast<float>(max_ang_vel),
    static_cast<float>(max_tilt_z),
    clip_to_brake,
    static_cast<float>(hard_target_offset)
  );
  model_switch_safety_monitor_ = std::make_unique<sim2real_common::SafetyMonitor>(
    static_cast<float>(model_switch_max_target_offset),
    static_cast<float>(max_ang_vel),
    static_cast<float>(max_tilt_z),
    clip_to_brake,
    static_cast<float>(hard_target_offset)
  );

  runtime_guard_ = std::make_unique<sim2real_common::RuntimeGuard>(
    static_cast<float>(max_ang_vel + 2.0), // slightly higher limit for runtime guard stop
    static_cast<float>(max_tilt_z),
    static_cast<float>(imu_age_warn_ms),
    static_cast<float>(imu_age_stop_ms)
  );

  // 4. Initialize CAN sockets if not in dry-run
  if (!dry_run_) {
    if (!initCan(can0_name_, can0_fd_) || !initCan(can1_name_, can1_fd_)) {
      RCLCPP_ERROR(get_logger(), "CAN initialization failed! Falling back to dry-run.");
      dry_run_ = true;
    }
  }

  // 5. Initialize motor target states
  latest_target_ = rough_default_dof_pos_;
  latest_raw_action_.fill(0.0f);

  // 6. Set up ROS publishers & subscriptions
  motor_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  sensor_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
  control_callback_group_ = create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

  rclcpp::SubscriptionOptions sensor_sub_options;
  sensor_sub_options.callback_group = sensor_callback_group_;
  rclcpp::SubscriptionOptions control_sub_options;
  control_sub_options.callback_group = control_callback_group_;

  state_pub_ = create_publisher<sim2real_interfaces::msg::RuntimeState>("runtime/state", 10);
  target_sub_ = create_subscription<sim2real_interfaces::msg::RuntimeTarget>(
    "runtime/target", 10,
    std::bind(&HardwareBridgeNode::onTarget, this, std::placeholders::_1),
    control_sub_options);
  model_status_sub_ = create_subscription<std_msgs::msg::String>(
    "runtime/model_status", 10,
    std::bind(&HardwareBridgeNode::onModelStatus, this, std::placeholders::_1),
    control_sub_options);
  std::string imu_topic = declare_parameter<std::string>("imu_topic", "/livox/imu");
  imu_accel_in_g_ = declare_parameter<bool>("imu_accel_in_g", false);
  const std::vector<double> imu_rpy_deg = declare_parameter<std::vector<double>>(
    "imu_extrinsic_rpy_deg", std::vector<double>{0.0, 0.0, 0.0});
  if (imu_rpy_deg.size() == 3) {
    constexpr double kDegToRad = 3.14159265358979323846 / 180.0;
    const double r = imu_rpy_deg[0] * kDegToRad;
    const double p = imu_rpy_deg[1] * kDegToRad;
    const double y = imu_rpy_deg[2] * kDegToRad;
    const double cr = std::cos(r), sr = std::sin(r);
    const double cp = std::cos(p), sp = std::sin(p);
    const double cy = std::cos(y), sy = std::sin(y);
    imu_rot_matrix_ = {
      static_cast<float>(cy * cp), static_cast<float>(cy * sp * sr - sy * cr), static_cast<float>(cy * sp * cr + sy * sr),
      static_cast<float>(sy * cp), static_cast<float>(sy * sp * sr + cy * cr), static_cast<float>(sy * sp * cr - cy * sr),
      static_cast<float>(-sp),     static_cast<float>(cp * sr),                static_cast<float>(cp * cr)
    };
  }
  RCLCPP_INFO(
    get_logger(),
    "IMU subscription: topic=%s, accel_in_g=%s, extrinsic_rpy_deg=[%.1f, %.1f, %.1f]",
    imu_topic.c_str(),
    imu_accel_in_g_ ? "true" : "false",
    imu_rpy_deg.size() == 3 ? imu_rpy_deg[0] : 0.0,
    imu_rpy_deg.size() == 3 ? imu_rpy_deg[1] : 0.0,
    imu_rpy_deg.size() == 3 ? imu_rpy_deg[2] : 0.0);
  imu_sub_ = create_subscription<sensor_msgs::msg::Imu>(
    imu_topic, 10,
    std::bind(&HardwareBridgeNode::onImu, this, std::placeholders::_1),
    sensor_sub_options);
  estop_sub_ = create_subscription<std_msgs::msg::Bool>(
    "/safety/estop", 10,
    std::bind(&HardwareBridgeNode::onEstop, this, std::placeholders::_1),
    control_sub_options);

  // Odom subscription
  std::string odom_topic = declare_parameter<std::string>("odom_topic", "/odom");
  odom_sub_ = create_subscription<nav_msgs::msg::Odometry>(
    odom_topic, 10,
    std::bind(&HardwareBridgeNode::onOdom, this, std::placeholders::_1),
    sensor_sub_options);

  // 7. Enable motors on total startup
  if (!dry_run_) {
    RCLCPP_INFO(get_logger(), "Enabling RobStride motors...");
    for (std::size_t i = 0; i < 16; ++i) {
      initializeMotor(i, "startup_init");
    }
  }

  // 8. Timers at 200Hz (5ms)
  read_timer_ = create_wall_timer(
    5ms, std::bind(&HardwareBridgeNode::onReadLoop, this), motor_callback_group_);
  write_timer_ = create_wall_timer(
    5ms, std::bind(&HardwareBridgeNode::onWriteLoop, this), motor_callback_group_);
}

HardwareBridgeNode::~HardwareBridgeNode()
{
  if (!dry_run_) {
    RCLCPP_INFO(get_logger(), "Disabling RobStride motors on shutdown...");
    for (std::size_t i = 0; i < 16; ++i) {
      int fd = (motors_[i].bus == 1) ? can0_fd_ : can1_fd_;
      logMotorPowerEvent(i, "disabled", "node shutdown requested motor disable");
      disableMotor(fd, motors_[i].id);
    }
    if (can0_fd_ >= 0) {
      if (::close(can0_fd_) < 0) {
        RCLCPP_WARN(get_logger(), "Failed to close can0 socket: %s", strerror(errno));
      }
    }
    if (can1_fd_ >= 0) {
      if (::close(can1_fd_) < 0) {
        RCLCPP_WARN(get_logger(), "Failed to close can1 socket: %s", strerror(errno));
      }
    }
  }
  logEvent("INFO", "node_stop", "Hardware bridge node stopped.");
  finalizeRunSummary();
}

void HardwareBridgeNode::logEvent(
  const std::string & level,
  const std::string & event,
  const std::string & message)
{
  event_logger_.log(level, "sim2real_hw_node", event, message);
}

const char * HardwareBridgeNode::jointName(std::size_t index) const
{
  return sim2real_common::kJointLabels[index];
}

std::string HardwareBridgeNode::motorTag(std::size_t index) const
{
  std::ostringstream oss;
  oss << jointName(index)
      << "(index=" << index
      << ",bus=" << motors_[index].bus
      << ",id=" << motors_[index].id
      << ",model=" << sim2real_common::motorModelName(motors_[index].model)
      << ")";
  return oss.str();
}

float HardwareBridgeNode::estimateCurrentArms(std::size_t index, float torque_nm) const
{
  const float kt = sim2real_common::getMotorLimits(motors_[index].model).kt_nm_per_arms;
  return std::abs(torque_nm) / kt;
}

std::string HardwareBridgeNode::decodeFaultCode(std::uint16_t fault_code) const
{
  if (fault_code == 0) {
    return "none";
  }

  std::vector<std::string> reasons;
  if (fault_code & (1u << 14)) reasons.emplace_back("stall_or_overload");
  if (fault_code & (1u << 9)) reasons.emplace_back("encoder_or_pos_init_fault");
  if (fault_code & (1u << 8)) reasons.emplace_back("hardware_id_fault");
  if (fault_code & (1u << 7)) reasons.emplace_back("encoder_not_calibrated");
  if (fault_code & ((1u << 5) | (1u << 4))) reasons.emplace_back("phase_overcurrent");
  if (fault_code & (1u << 3)) reasons.emplace_back("bus_overvoltage");
  if (fault_code & (1u << 2)) reasons.emplace_back("bus_undervoltage");
  if (fault_code & (1u << 1)) reasons.emplace_back("driver_chip_fault");
  if (fault_code & (1u << 0)) reasons.emplace_back("overtemperature");
  if (reasons.empty()) reasons.emplace_back("unknown_fault_bits");

  std::ostringstream oss;
  for (std::size_t i = 0; i < reasons.size(); ++i) {
    if (i > 0) {
      oss << '|';
    }
    oss << reasons[i];
  }
  return oss.str();
}

std::string HardwareBridgeNode::decodeFaultDetailRegister(std::uint16_t register_value, int register_index) const
{
  if (register_value == 0) {
    return "none";
  }

  std::ostringstream oss;
  if (register_index == 1) {
    oss << "driver_fault_reg1=0x" << std::hex << register_value
        << " (possible: mos_overcurrent_or_uvlo)";
  } else {
    oss << "driver_fault_reg2=0x" << std::hex << register_value
        << " (possible: gate_driver_short_or_half_bridge_damage)";
  }
  return oss.str();
}

std::string HardwareBridgeNode::buildMotorFaultSummary(std::size_t index) const
{
  const auto & state = motor_states_[index];
  std::ostringstream oss;
  oss << "motor=" << motorTag(index)
      << ", fault_code=0x" << std::hex << state.fault_code << std::dec
      << ", decoded_fault=" << decodeFaultCode(state.fault_code)
      << ", temperature_c=" << state.temperature
      << ", estimated_current_arms=" << state.estimated_current_arms;
  if (state.has_bus_voltage) {
    oss << ", bus_voltage_v=" << state.bus_voltage;
  }
  if (state.fault_detail_1 != 0) {
    oss << ", " << decodeFaultDetailRegister(state.fault_detail_1, 1);
  }
  if (state.fault_detail_2 != 0) {
    oss << ", " << decodeFaultDetailRegister(state.fault_detail_2, 2);
  }
  return oss.str();
}

std::string HardwareBridgeNode::formatProtectionReason(
  const std::string & trigger,
  const std::string & reason) const
{
  std::ostringstream oss;
  oss << "trigger=" << trigger
      << ", protection_action=safety_brake, reason=" << reason;
  return oss.str();
}

void HardwareBridgeNode::logProtectionEvent(
  const std::string & trigger,
  const std::string & reason,
  const std::string & action)
{
  protection_trigger_count_++;
  std::ostringstream oss;
  oss << "trigger=" << trigger
      << ", protection_action=" << action
      << ", reason=" << reason;
  std::size_t suspect_index = motors_.size();
  float suspect_score = -1.0f;
  for (std::size_t i = 0; i < motors_.size(); ++i) {
    float score = 0.0f;
    if (motor_states_[i].fault_code != 0 || motor_states_[i].fault_detail_1 != 0 || motor_states_[i].fault_detail_2 != 0) {
      score += 100.0f;
    }
    score += motor_states_[i].temperature;
    score += 2.0f * motor_states_[i].estimated_current_arms;
    score += std::min<float>(50.0f, static_cast<float>(motor_states_[i].stale_count));
    if (score > suspect_score) {
      suspect_score = score;
      suspect_index = i;
    }
  }
  if (suspect_index < motors_.size()) {
    oss << ", suspect_motor={" << buildMotorFaultSummary(suspect_index) << "}";
  }
  logEvent("ERROR", "protection_triggered", oss.str());
}

void HardwareBridgeNode::logMotorPowerEvent(
  std::size_t index,
  const std::string & state,
  const std::string & reason)
{
  std::ostringstream oss;
  oss << "motor=" << motorTag(index)
      << ", state=" << state
      << ", reason=" << reason;
  logEvent(state == "recovered" ? "INFO" : "WARN", "motor_power_state", oss.str());
}

void HardwareBridgeNode::logMotorDiagnosticEvent(
  std::size_t index,
  const std::string & event,
  const std::string & reason,
  const char * level)
{
  std::ostringstream oss;
  oss << "motor=" << motorTag(index) << ", " << reason;
  logEvent(level, event, oss.str());
}

void HardwareBridgeNode::finalizeRunSummary()
{
  std::ostringstream oss;
  oss << "run_dir=" << run_log_dir_
      << ", protection_trigger_count=" << protection_trigger_count_
      << ", motor_drop_event_count=" << motor_drop_event_count_
      << ", motor_recover_event_count=" << motor_recover_event_count_
      << ", motor_fault_event_count=" << motor_fault_event_count_
      << ", holdover_events_total=" << holdover_events_total_
      << ", final_safety_triggered=" << (safety_triggered_ ? "true" : "false");
  if (!safety_reason_.empty()) {
    oss << ", final_safety_reason=" << safety_reason_;
  }
  event_logger_.logSummary("sim2real_hw_node", oss.str());
}

void HardwareBridgeNode::updateMotorTelemetry(
  std::size_t index,
  float pos_sim,
  float vel_sim,
  float torque_sim,
  float temperature_c)
{
  auto & state = motor_states_[index];
  state.position = pos_sim;
  state.velocity = vel_sim;
  state.torque = torque_sim;
  state.temperature = temperature_c;
  state.estimated_current_arms = estimateCurrentArms(index, torque_sim);
  state.update_count++;
  state.stale_count = 0;
  state.last_valid_pos = pos_sim;
  state.last_valid_vel = vel_sim;
  state.last_valid_torque = torque_sim;
  state.has_valid_data = true;
  state.init_confirmed = true;
  state.recovery_attempt_count = 0;
}

bool HardwareBridgeNode::isWheelMotor(std::size_t index) const
{
  return index >= sim2real_common::DeploymentContract::kLegJointCount;
}

bool HardwareBridgeNode::isLegMotor(std::size_t index) const
{
  return index < sim2real_common::DeploymentContract::kLegJointCount;
}

bool HardwareBridgeNode::motorHasBlockingFault(std::size_t index) const
{
  const auto & state = motor_states_[index];
  if (state.fault_code != 0 || state.fault_detail_1 != 0 || state.fault_detail_2 != 0) {
    return true;
  }
  const float max_temperature = isWheelMotor(index)
    ? wheel_no_effect_max_temperature_c_
    : leg_no_effect_max_temperature_c_;
  if (state.temperature >= max_temperature) {
    return true;
  }
  const float min_bus_voltage = isWheelMotor(index)
    ? wheel_no_effect_min_bus_voltage_v_
    : leg_no_effect_min_bus_voltage_v_;
  if (state.has_bus_voltage && state.bus_voltage <= min_bus_voltage) {
    return true;
  }
  return false;
}

std::uint32_t HardwareBridgeNode::noEffectCommandWarmupCycles(std::size_t index) const
{
  return isWheelMotor(index) ? wheel_no_effect_command_warmup_cycles_ : leg_no_effect_command_warmup_cycles_;
}

std::uint32_t HardwareBridgeNode::noEffectTriggerCycles(std::size_t index) const
{
  return isWheelMotor(index) ? wheel_no_effect_trigger_cycles_ : leg_no_effect_trigger_cycles_;
}

std::uint32_t HardwareBridgeNode::noEffectAttemptLimit(std::size_t index) const
{
  return isWheelMotor(index) ? wheel_no_effect_attempt_limit_ : leg_no_effect_attempt_limit_;
}

std::uint32_t HardwareBridgeNode::noEffectCooldownMs(std::size_t index) const
{
  return isWheelMotor(index) ? wheel_no_effect_cooldown_ms_ : leg_no_effect_cooldown_ms_;
}

std::uint32_t HardwareBridgeNode::noEffectVerifyTimeoutMs(std::size_t index) const
{
  return isWheelMotor(index) ? wheel_recovery_verify_timeout_ms_ : leg_recovery_verify_timeout_ms_;
}

bool HardwareBridgeNode::hasFreshNoEffectDiagnostics(std::size_t index) const
{
  const auto & state = motor_states_[index];
  if (!state.has_bus_voltage || !state.has_fault_snapshot) {
    return false;
  }
  if (state.last_diag_snapshot_time_.time_since_epoch().count() == 0) {
    return false;
  }
  const auto age = std::chrono::steady_clock::now() - state.last_diag_snapshot_time_;
  return age <= std::chrono::milliseconds(wheel_no_effect_diag_freshness_ms_);
}

void HardwareBridgeNode::requestMotorDiagnostics(std::size_t index)
{
  if (dry_run_ || index >= motors_.size()) {
    return;
  }

  auto & state = motor_states_[index];
  const auto now_tp = std::chrono::steady_clock::now();
  if (state.last_diag_request_time_.time_since_epoch().count() != 0) {
    const auto since_last = now_tp - state.last_diag_request_time_;
    if (since_last < std::chrono::milliseconds(wheel_no_effect_diag_request_period_ms_)) {
      return;
    }
  }

  const int fd = motors_[index].bus == 1 ? can0_fd_ : can1_fd_;
  readParameter(fd, motors_[index].id, PARAM_VBUS_701C);
  readParameter(fd, motors_[index].id, PARAM_DRV_FAULT);
  readParameter(fd, motors_[index].id, PARAM_DRV_FAULT_DETAIL_1);
  readParameter(fd, motors_[index].id, PARAM_DRV_FAULT_DETAIL_2);
  state.last_diag_request_time_ = now_tp;
}

std::string HardwareBridgeNode::classifyNoEffectSuspect(std::size_t index) const
{
  const auto & state = motor_states_[index];
  if (state.fault_code != 0 || state.fault_detail_1 != 0 || state.fault_detail_2 != 0) {
    return "suspect_driver_fault_or_protection";
  }
  const float min_bus_voltage = isWheelMotor(index)
    ? wheel_no_effect_min_bus_voltage_v_
    : leg_no_effect_min_bus_voltage_v_;
  if (state.has_bus_voltage && state.bus_voltage <= min_bus_voltage) {
    return "suspect_low_voltage";
  }
  const float max_temperature = isWheelMotor(index)
    ? wheel_no_effect_max_temperature_c_
    : leg_no_effect_max_temperature_c_;
  if (state.temperature >= max_temperature) {
    return "suspect_overtemp";
  }
  const float current_warn = isWheelMotor(index) ? wheel_motor_current_warn_arms_ : leg_motor_current_warn_arms_;
  const float torque_warn = isWheelMotor(index) ? wheel_motor_torque_warn_nm_ : leg_motor_torque_warn_nm_;
  if (state.estimated_current_arms >= current_warn ||
      std::abs(state.torque) >= torque_warn) {
    return "suspect_mechanical_stall_or_overload";
  }
  if (isLegMotor(index)) {
    return "suspect_enable_or_position_loop_drop";
  }
  return "suspect_enable_or_mode_drop";
}

std::string HardwareBridgeNode::buildNoEffectSummary(std::size_t index) const
{
  const auto & state = motor_states_[index];
  const float commanded = std::abs(state.last_command_sim);
  const float actual = std::abs(state.velocity);
  const float response_ratio = isWheelMotor(index) && commanded > 1.0e-4f ? actual / commanded : 1.0f;
  const float position_error = std::abs(state.last_command_sim - state.position);

  std::ostringstream oss;
  oss << "suspect=" << classifyNoEffectSuspect(index)
      << ", command=" << state.last_command_sim
      << ", position=" << state.position
      << ", position_error=" << position_error
      << ", feedback_vel=" << state.velocity
      << ", response_ratio=" << response_ratio
      << ", torque_nm=" << state.torque
      << ", estimated_current_arms=" << state.estimated_current_arms
      << ", temperature_c=" << state.temperature;
  if (state.has_bus_voltage) {
    oss << ", bus_voltage_v=" << state.bus_voltage;
  }
  if (state.fault_code != 0 || state.fault_detail_1 != 0 || state.fault_detail_2 != 0) {
    oss << ", fault_summary={" << buildMotorFaultSummary(index) << "}";
  }
  return oss.str();
}

void HardwareBridgeNode::updateMotorCommandTracking(
  std::size_t index,
  float sim_command,
  const std::string & target_source)
{
  auto & state = motor_states_[index];
  state.last_command_sim = sim_command;

  if (target_source == "safety_brake" || target_source == "safety_estop") {
    state.command_active_count = 0;
    state.no_effect_count = 0;
    state.no_effect_recovery_attempt_count = 0;
    state.command_effect_monitoring_active = false;
    state.no_effect_reported = false;
    return;
  }

  bool command_active = false;
  if (isWheelMotor(index)) {
    command_active = std::abs(sim_command) >= wheel_no_effect_command_threshold_;
  } else {
    command_active = std::abs(sim_command - state.position) >= leg_no_effect_position_error_threshold_;
  }

  if (command_active) {
    state.command_active_count++;
    state.command_effect_monitoring_active = true;
  } else {
    state.command_active_count = 0;
    state.no_effect_count = 0;
    state.no_effect_recovery_attempt_count = 0;
    state.command_effect_monitoring_active = false;
    state.no_effect_reported = false;
  }
}

void HardwareBridgeNode::updateNoEffectDetection(std::size_t index)
{
  auto & state = motor_states_[index];
  if (!state.has_valid_data || state.stale_count > 0) {
    state.no_effect_count = 0;
    state.command_effect_monitoring_active = false;
    state.no_effect_reported = false;
    return;
  }

  if (!state.command_effect_monitoring_active ||
      state.command_active_count < noEffectCommandWarmupCycles(index)) {
    state.no_effect_count = 0;
    state.no_effect_reported = false;
    return;
  }

  if (!hasFreshNoEffectDiagnostics(index)) {
    requestMotorDiagnostics(index);
    state.no_effect_count = 0;
    return;
  }

  if (motorHasBlockingFault(index)) {
    state.no_effect_count = 0;
    return;
  }

  if (isNoEffectConditionPresent(index)) {
    state.no_effect_count++;
    if (!state.no_effect_reported &&
        state.no_effect_count >= noEffectTriggerCycles(index)) {
      state.no_effect_reported = true;
      std::ostringstream oss;
      oss << "trigger=" << (isWheelMotor(index) ? "wheel_no_effect" : "leg_no_effect")
          << ", no_effect_count=" << state.no_effect_count
          << ", " << buildNoEffectSummary(index);
      logMotorDiagnosticEvent(index, "motor_no_effect_detected", oss.str(), "WARN");
    }
  } else {
    state.no_effect_count = 0;
    state.no_effect_recovery_attempt_count = 0;
    state.no_effect_reported = false;
  }
}

bool HardwareBridgeNode::isNoEffectConditionPresent(std::size_t index) const
{
  const auto & state = motor_states_[index];
  if (isWheelMotor(index)) {
    const float commanded = std::abs(state.last_command_sim);
    const float actual = std::abs(state.velocity);
    const float response_ratio = commanded > 1.0e-4f ? actual / commanded : 1.0f;
    return actual <= wheel_no_effect_velocity_epsilon_ ||
      response_ratio < wheel_no_effect_min_response_ratio_;
  }

  const float position_error = std::abs(state.last_command_sim - state.position);
  const float actual_velocity = std::abs(state.velocity);
  const float estimated_current = std::abs(state.estimated_current_arms);
  const float measured_torque = std::abs(state.torque);
  return position_error >= leg_no_effect_position_error_threshold_ &&
    actual_velocity <= leg_no_effect_velocity_epsilon_ &&
    estimated_current <= leg_no_effect_max_estimated_current_arms_ &&
    measured_torque <= leg_no_effect_max_abs_torque_nm_;
}

void HardwareBridgeNode::handleParameterResponse(const struct can_frame & frame, int bus_id)
{
  std::array<std::uint8_t, 8> raw_data{};
  std::memcpy(raw_data.data(), frame.data, 8);
  sim2real_common::ParamResponseFrame resp;
  if (!sim2real_common::decodeParamResponseFrame(frame.can_id & CAN_EFF_MASK, raw_data, resp) ||
      !sim2real_common::isParamReadOk(resp))
  {
    return;
  }

  for (std::size_t i = 0; i < motors_.size(); ++i) {
    if (motors_[i].bus != bus_id || motors_[i].id != static_cast<int>(resp.motor_id)) {
      continue;
    }

    auto & state = motor_states_[i];
    if (resp.param_id == PARAM_VBUS_3007 || resp.param_id == PARAM_VBUS_701C) {
      const float vbus = resp.asFloat();
      if (std::isfinite(vbus)) {
        state.bus_voltage = vbus;
        state.has_bus_voltage = true;
        state.last_diag_snapshot_time_ = std::chrono::steady_clock::now();
      }
    } else if (resp.param_id == PARAM_DRV_FAULT) {
      state.fault_code = resp.asU16();
      state.has_fault_snapshot = true;
      state.last_diag_snapshot_time_ = std::chrono::steady_clock::now();
    } else if (resp.param_id == PARAM_DRV_FAULT_DETAIL_1) {
      state.fault_detail_1 = resp.asU16();
      state.has_fault_snapshot = true;
      state.last_diag_snapshot_time_ = std::chrono::steady_clock::now();
    } else if (resp.param_id == PARAM_DRV_FAULT_DETAIL_2) {
      state.fault_detail_2 = resp.asU16();
      state.has_fault_snapshot = true;
      state.last_diag_snapshot_time_ = std::chrono::steady_clock::now();
    }
    break;
  }
}

bool HardwareBridgeNode::waitForMotorFeedback(std::size_t index, std::chrono::milliseconds timeout)
{
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  const std::uint32_t prev_update_count = motor_states_[index].update_count;

  while (std::chrono::steady_clock::now() < deadline) {
    if (motor_states_[index].update_count > prev_update_count) {
      motor_states_[index].init_confirmed = true;
      return true;
    }

    if (can0_fd_ >= 0) {
      drainCanFrames(can0_fd_, 1, 1000);
    }
    if (can1_fd_ >= 0) {
      drainCanFrames(can1_fd_, 2, 1000);
    }
    std::this_thread::sleep_for(2ms);
  }

  return motor_states_[index].update_count > prev_update_count;
}

bool HardwareBridgeNode::startMotorRecoverySequence(
  std::size_t index,
  const std::string & trigger,
  RecoveryKind kind,
  std::uint32_t attempt_number)
{
  if (dry_run_ || index >= motors_.size()) {
    return false;
  }

  auto & state = motor_states_[index];
  if (state.recovery_stage != RecoveryStage::Idle) {
    return false;
  }

  const int fd = motors_[index].bus == 1 ? can0_fd_ : can1_fd_;
  if (fd < 0) {
    logMotorDiagnosticEvent(index, "motor_init_failed",
      "reason=" + trigger + ", detail=invalid_can_fd", "ERROR");
    return false;
  }

  bool step_ok = true;
  logMotorPowerEvent(index, "reset_before_enable",
    "trigger=" + trigger + ", recovery_attempt=" + std::to_string(attempt_number));
  step_ok = disableMotor(fd, motors_[index].id, true) && step_ok;
  state.fault_code = 0;
  state.fault_detail_1 = 0;
  state.fault_detail_2 = 0;
  state.fault_code_reported = false;
  std::this_thread::sleep_for(30ms);
  step_ok = setModeRaw(fd, motors_[index].id, 0) && step_ok;
  std::this_thread::sleep_for(30ms);
  step_ok = enableMotor(fd, motors_[index].id) && step_ok;
  std::this_thread::sleep_for(20ms);
  const float vel_lim = isWheelMotor(index) ? wheel_velocity_limit_rads_ : leg_velocity_limit_rads_;
  const float tau_lim = isWheelMotor(index) ? wheel_torque_limit_nm_ : leg_torque_limit_nm_;
  step_ok = writeLimit(fd, motors_[index].id, PARAM_VELOCITY_LIMIT, vel_lim) && step_ok;
  step_ok = writeLimit(fd, motors_[index].id, PARAM_TORQUE_LIMIT, tau_lim) && step_ok;
  step_ok = writeParameterInt(fd, motors_[index].id, PARAM_CAN_TIMEOUT, 0) && step_ok;

  if (!step_ok) {
    logMotorDiagnosticEvent(index, "motor_init_retry",
      "reason=" + trigger + ", attempt=1, sent_ok=false, feedback_confirmed=false", "ERROR");
    return false;
  }

  state.recovery_kind = kind;
  state.recovery_stage = RecoveryStage::AwaitInitFeedback;
  state.recovery_start_update_count = state.update_count;
  state.recovery_active_attempt_number = attempt_number;
  state.recovery_trigger = trigger;
  state.recovery_stage_deadline_ =
    std::chrono::steady_clock::now() + std::chrono::milliseconds(kMotorInitConfirmTimeoutMs);
  state.init_confirmed = false;
  return true;
}

void HardwareBridgeNode::clearMotorRecoverySequence(std::size_t index)
{
  auto & state = motor_states_[index];
  state.recovery_kind = RecoveryKind::None;
  state.recovery_stage = RecoveryStage::Idle;
  state.recovery_start_update_count = 0;
  state.recovery_active_attempt_number = 0;
  state.recovery_stage_deadline_ = std::chrono::steady_clock::time_point{};
  state.recovery_trigger.clear();
}

void HardwareBridgeNode::processMotorRecoverySequence(std::size_t index)
{
  auto & state = motor_states_[index];
  if (state.recovery_stage == RecoveryStage::Idle) {
    return;
  }

  const auto now_tp = std::chrono::steady_clock::now();
  if (state.recovery_stage == RecoveryStage::AwaitInitFeedback) {
    if (state.update_count > state.recovery_start_update_count) {
      state.init_confirmed = true;
      if (state.recovery_kind == RecoveryKind::NoEffect) {
        state.recovery_stage = RecoveryStage::AwaitEffectVerification;
        state.recovery_stage_deadline_ =
          now_tp + std::chrono::milliseconds(noEffectVerifyTimeoutMs(index));
      } else {
        state.recovered_reported = true;
        state.stale_reported = false;
        logMotorPowerEvent(index, "recovered_after_reinit",
          "trigger=" + state.recovery_trigger + ", recovery_attempt=" +
          std::to_string(state.recovery_active_attempt_number));
        clearMotorRecoverySequence(index);
      }
      return;
    }

    if (now_tp >= state.recovery_stage_deadline_) {
      logMotorDiagnosticEvent(index, "motor_init_retry",
        "reason=" + state.recovery_trigger +
        ", attempt=" + std::to_string(state.recovery_active_attempt_number) +
        ", sent_ok=true, feedback_confirmed=false", "ERROR");
      clearMotorRecoverySequence(index);
    }
    return;
  }

  if (state.recovery_stage == RecoveryStage::AwaitEffectVerification) {
    if (state.stale_count == 0 && !motorHasBlockingFault(index)) {
      bool recovered = false;
      if (isWheelMotor(index)) {
        const float commanded = std::abs(state.last_command_sim);
        const float actual = std::abs(state.velocity);
        const float response_ratio = commanded > 1.0e-4f ? actual / commanded : 1.0f;
        recovered =
          commanded >= wheel_no_effect_command_threshold_ &&
          actual > wheel_no_effect_velocity_epsilon_ &&
          response_ratio >= wheel_no_effect_min_response_ratio_;
      } else {
        const float position_error = std::abs(state.last_command_sim - state.position);
        recovered = position_error < (leg_no_effect_position_error_threshold_ * 0.5f);
      }
      if (recovered) {
        state.no_effect_count = 0;
        state.no_effect_reported = false;
        state.command_active_count = 0;
        state.no_effect_recovery_attempt_count = 0;
        logMotorPowerEvent(index, "recovered_after_no_effect_reinit",
          "trigger=" + state.recovery_trigger + ", recovery_attempt=" +
          std::to_string(state.recovery_active_attempt_number));
        clearMotorRecoverySequence(index);
        return;
      }
    }

    if (now_tp >= state.recovery_stage_deadline_) {
      logMotorDiagnosticEvent(index, "motor_no_effect_recovery_failed",
        "trigger=" + state.recovery_trigger +
        ", no_effect_count=" + std::to_string(state.no_effect_count) +
        ", recovery_attempt=" + std::to_string(state.recovery_active_attempt_number) +
        ", " + buildNoEffectSummary(index), "ERROR");
      clearMotorRecoverySequence(index);
    }
  }
}

bool HardwareBridgeNode::initializeMotor(std::size_t index, const std::string & reason, int max_attempts)
{
  if (dry_run_ || index >= motors_.size()) {
    return true;
  }

  auto & state = motor_states_[index];
  const int fd = motors_[index].bus == 1 ? can0_fd_ : can1_fd_;
  if (fd < 0) {
    logMotorDiagnosticEvent(index, "motor_init_failed",
      "reason=" + reason + ", detail=invalid_can_fd", "ERROR");
    return false;
  }

  state.init_confirmed = false;
  bool success = false;
  for (int attempt = 1; attempt <= max_attempts; ++attempt) {
    state.init_attempt_count++;
    bool step_ok = true;
    logMotorPowerEvent(index, "reset_before_enable",
      "reason=" + reason + ", attempt=" + std::to_string(attempt));
    step_ok = disableMotor(fd, motors_[index].id, true) && step_ok;
    state.fault_code = 0;
    state.fault_detail_1 = 0;
    state.fault_detail_2 = 0;
    state.fault_code_reported = false;
    std::this_thread::sleep_for(30ms);
    step_ok = setModeRaw(fd, motors_[index].id, 0) && step_ok;
    std::this_thread::sleep_for(30ms);
    step_ok = enableMotor(fd, motors_[index].id) && step_ok;
    std::this_thread::sleep_for(20ms);
    const float vel_lim = isWheelMotor(index) ? wheel_velocity_limit_rads_ : leg_velocity_limit_rads_;
    const float tau_lim = isWheelMotor(index) ? wheel_torque_limit_nm_ : leg_torque_limit_nm_;
    step_ok = writeLimit(fd, motors_[index].id, PARAM_VELOCITY_LIMIT, vel_lim) && step_ok;
    step_ok = writeLimit(fd, motors_[index].id, PARAM_TORQUE_LIMIT, tau_lim) && step_ok;
    step_ok = writeParameterInt(fd, motors_[index].id, PARAM_CAN_TIMEOUT, 0) && step_ok;

    if (step_ok) {
      success = waitForMotorFeedback(index, std::chrono::milliseconds(kMotorInitConfirmTimeoutMs));
    }

    if (success) {
      std::ostringstream oss;
      oss << "reason=" << reason
          << ", attempt=" << attempt
          << ", init_attempt_count=" << state.init_attempt_count;
      logMotorDiagnosticEvent(index, "motor_init_confirmed", oss.str(), "INFO");
      return true;
    }

    std::ostringstream oss;
    oss << "reason=" << reason
        << ", attempt=" << attempt
        << ", sent_ok=" << (step_ok ? "true" : "false")
        << ", feedback_confirmed=" << (state.init_confirmed ? "true" : "false");
    logMotorDiagnosticEvent(index, "motor_init_retry", oss.str(), attempt == max_attempts ? "ERROR" : "WARN");
    std::this_thread::sleep_for(std::chrono::milliseconds(kMotorInitRetrySleepMs));
  }

  return false;
}

bool HardwareBridgeNode::initializeMotorsOnBus(int bus_id, const std::string & reason)
{
  bool all_ok = true;
  for (std::size_t i = 0; i < motors_.size(); ++i) {
    if (motors_[i].bus != bus_id) {
      continue;
    }
    const bool ok = initializeMotor(i, reason, 3);
    all_ok = ok && all_ok;
  }
  return all_ok;
}

void HardwareBridgeNode::processCanFrame(const struct can_frame & frame, int bus_id)
{
  if (!(frame.can_id & CAN_EFF_FLAG)) {
    return;
  }

  const std::uint32_t comm_type = sim2real_common::extractCommType(frame.can_id & CAN_EFF_MASK);
  if (comm_type == sim2real_common::kCommFeedback) {
    const int motor_id = static_cast<int>(sim2real_common::extractMotorId(frame.can_id & CAN_EFF_MASK));

    for (std::size_t i = 0; i < motors_.size(); ++i) {
      if (motors_[i].bus != bus_id || motors_[i].id != motor_id) {
        continue;
      }

      std::array<std::uint8_t, 8> raw_data{};
      std::memcpy(raw_data.data(), frame.data, 8);
      sim2real_common::FeedbackFrame fb;
      if (!sim2real_common::decodeFeedbackFrame(
          frame.can_id & CAN_EFF_MASK,
          raw_data,
          sim2real_common::getMotorLimits(motors_[i].model),
          fb))
      {
        return;
      }

      float pos_sim = (static_cast<float>(fb.pos_rad) - motors_[i].offset) / motors_[i].direction;
      float vel_sim = static_cast<float>(fb.vel_rads) / motors_[i].direction;
      float torque_sim = static_cast<float>(fb.torque_nm) / motors_[i].direction;

      if (i < 12) {
        pos_sim = nearest_periodic(pos_sim, rough_default_dof_pos_[i]);
      }

      auto & state = motor_states_[i];
      if (fb.fault_bits != 0u) {
        state.fault_code |= sim2real_common::mapType2FaultBitsToFaultCode(fb.fault_bits);
      } else if (fb.mode == 2u) {
        state.fault_code = 0u;
      }
      state.has_fault_snapshot = true;

      updateMotorTelemetry(i, pos_sim, vel_sim, torque_sim, static_cast<float>(fb.temp_c));
      updateMotorDiagnostics(i);
      return;
    }
  } else if (comm_type == COMM_READ_PARAMETER) {
    handleParameterResponse(frame, bus_id);
  } else if (comm_type == sim2real_common::kCommFaultFeedback && frame.can_dlc >= 4) {
    const int motor_id = static_cast<int>(sim2real_common::extractMotorId(frame.can_id & CAN_EFF_MASK));
    for (std::size_t i = 0; i < motors_.size(); ++i) {
      if (motors_[i].bus != bus_id || motors_[i].id != motor_id) {
        continue;
      }
      const std::uint32_t fault_u32 =
        static_cast<std::uint32_t>(frame.data[0]) |
        (static_cast<std::uint32_t>(frame.data[1]) << 8) |
        (static_cast<std::uint32_t>(frame.data[2]) << 16) |
        (static_cast<std::uint32_t>(frame.data[3]) << 24);
      auto & state = motor_states_[i];
      state.fault_code = static_cast<std::uint16_t>(fault_u32 & 0xFFFFu) |
                         ((fault_u32 & (1u << 16)) ? static_cast<std::uint16_t>(1u << 4) : 0u);
      state.has_fault_snapshot = true;
      updateMotorDiagnostics(i);
      return;
    }
  }
}

void HardwareBridgeNode::drainCanFrames(int fd, int bus_id, int timeout_us)
{
  if (fd < 0) {
    return;
  }

  struct can_frame frame;
  while (readCanFrame(fd, &frame, timeout_us)) {
    processCanFrame(frame, bus_id);
    timeout_us = 0;
  }
}

bool HardwareBridgeNode::shouldAttemptMotorRecovery(std::size_t index) const
{
  const auto & state = motor_states_[index];
  if (state.recovery_stage != RecoveryStage::Idle) {
    return false;
  }
  if (!state.has_valid_data) {
    return false;
  }
  if (state.stale_count < kMotorRecoveryTriggerStaleCount) {
    return false;
  }
  if (state.recovery_attempt_count >= kMotorRecoveryAttemptLimit) {
    return false;
  }
  if (state.fault_code != 0 || state.fault_detail_1 != 0 || state.fault_detail_2 != 0) {
    return false;
  }

  const auto now_tp = std::chrono::steady_clock::now();
  if (state.last_recovery_attempt_time_.time_since_epoch().count() != 0) {
    const auto since_last = now_tp - state.last_recovery_attempt_time_;
    if (since_last < std::chrono::milliseconds(kMotorRecoveryCooldownMs)) {
      return false;
    }
  }
  return true;
}

bool HardwareBridgeNode::attemptMotorRecovery(std::size_t index, const std::string & trigger)
{
  if (!shouldAttemptMotorRecovery(index)) {
    return false;
  }

  auto & state = motor_states_[index];
  const std::uint32_t attempt_number = state.recovery_attempt_count + 1;

  std::ostringstream start_oss;
  start_oss << "trigger=" << trigger
            << ", stale_count=" << state.stale_count
            << ", recovery_attempt=" << attempt_number;
  logMotorDiagnosticEvent(index, "motor_recovery_attempt", start_oss.str(),
    attempt_number >= kMotorRecoveryAttemptLimit ? "ERROR" : "WARN");

  if (!startMotorRecoverySequence(index, trigger, RecoveryKind::Stale, attempt_number)) {
    return false;
  }
  state.recovery_attempt_count = attempt_number;
  state.last_recovery_attempt_time_ = std::chrono::steady_clock::now();
  return true;
}

bool HardwareBridgeNode::shouldAttemptNoEffectRecovery(std::size_t index) const
{
  const auto & state = motor_states_[index];
  if (state.recovery_stage != RecoveryStage::Idle) {
    return false;
  }
  if (!state.has_valid_data || state.stale_count > 0) {
    return false;
  }
  if (!hasFreshNoEffectDiagnostics(index)) {
    return false;
  }
  if (state.no_effect_count < noEffectTriggerCycles(index)) {
    return false;
  }
  if (motorHasBlockingFault(index)) {
    return false;
  }
  if (state.no_effect_recovery_attempt_count >= noEffectAttemptLimit(index)) {
    return false;
  }

  const auto now_tp = std::chrono::steady_clock::now();
  if (state.last_no_effect_recovery_attempt_time_.time_since_epoch().count() != 0) {
    const auto since_last = now_tp - state.last_no_effect_recovery_attempt_time_;
    if (since_last < std::chrono::milliseconds(noEffectCooldownMs(index))) {
      return false;
    }
  }
  return true;
}

bool HardwareBridgeNode::attemptNoEffectRecovery(std::size_t index, const std::string & trigger)
{
  if (!shouldAttemptNoEffectRecovery(index)) {
    return false;
  }

  auto & state = motor_states_[index];
  const std::uint32_t attempt_number = state.no_effect_recovery_attempt_count + 1;

  std::ostringstream start_oss;
  start_oss << "trigger=" << trigger
            << ", no_effect_count=" << state.no_effect_count
            << ", recovery_attempt=" << attempt_number
            << ", " << buildNoEffectSummary(index);
  logMotorDiagnosticEvent(index, "motor_no_effect_recovery_attempt", start_oss.str(),
    attempt_number >= noEffectAttemptLimit(index) ? "ERROR" : "WARN");

  if (!startMotorRecoverySequence(index, trigger, RecoveryKind::NoEffect, attempt_number)) {
    return false;
  }
  state.no_effect_recovery_attempt_count = attempt_number;
  state.last_no_effect_recovery_attempt_time_ = std::chrono::steady_clock::now();
  return true;
}

void HardwareBridgeNode::updateMotorDiagnostics(std::size_t index)
{
  auto & state = motor_states_[index];

  if (state.temperature >= motor_temp_warn_c_) {
    if (!state.high_temp_reported) {
      state.high_temp_reported = true;
      motor_fault_event_count_++;
      std::ostringstream oss;
      oss << "temperature_c=" << state.temperature
          << ", trigger=temperature_high"
          << ", protection_hint=" << (state.temperature >= motor_temp_fault_c_ ? "motor_overtemperature_fault" : "thermal_warning")
          << ", estimated_current_arms=" << state.estimated_current_arms;
      logMotorDiagnosticEvent(index, "motor_temperature_alert", oss.str(),
        state.temperature >= motor_temp_fault_c_ ? "ERROR" : "WARN");
    }
  } else {
    state.high_temp_reported = false;
  }

  const float current_warn = isWheelMotor(index) ? wheel_motor_current_warn_arms_ : leg_motor_current_warn_arms_;
  const float current_peak = isWheelMotor(index) ? wheel_motor_current_peak_arms_ : leg_motor_current_peak_arms_;
  const float torque_warn = isWheelMotor(index) ? wheel_motor_torque_warn_nm_ : leg_motor_torque_warn_nm_;
  const float torque_peak = isWheelMotor(index) ? wheel_motor_torque_peak_nm_ : leg_motor_torque_peak_nm_;
  const float bus_undervoltage = isWheelMotor(index) ? wheel_motor_bus_undervoltage_v_ : leg_motor_bus_undervoltage_v_;
  const float bus_overvoltage = std::min(
    motor_bus_overvoltage_v_,
    sim2real_common::getMotorLimits(motors_[index].model).max_voltage_v);

  if (state.estimated_current_arms >= current_warn || std::abs(state.torque) >= torque_warn) {
    if (!state.high_current_reported) {
      state.high_current_reported = true;
      motor_fault_event_count_++;
      std::ostringstream oss;
      oss << "estimated_current_arms=" << state.estimated_current_arms
          << ", torque_nm=" << state.torque
          << ", trigger=" << (std::abs(state.torque) >= torque_peak || state.estimated_current_arms >= current_peak
              ? "overload_peak" : "overload_warning")
          << ", protection_hint=stall_or_overload_protection";
      logMotorDiagnosticEvent(index, "motor_overload_alert", oss.str(),
        (std::abs(state.torque) >= torque_peak || state.estimated_current_arms >= current_peak) ? "ERROR" : "WARN");
    }
  } else {
    state.high_current_reported = false;
  }

  if (state.has_bus_voltage) {
    if (state.bus_voltage >= bus_overvoltage) {
      if (!state.high_voltage_reported) {
        state.high_voltage_reported = true;
        motor_fault_event_count_++;
        logMotorDiagnosticEvent(index, "motor_bus_voltage_alert",
          "bus_voltage_v=" + std::to_string(state.bus_voltage) +
          ", trigger=bus_overvoltage, protection_hint=overvoltage_fault", "ERROR");
      }
    } else {
      state.high_voltage_reported = false;
    }

    if (state.bus_voltage <= bus_undervoltage) {
      if (!state.low_voltage_reported) {
        state.low_voltage_reported = true;
        motor_fault_event_count_++;
        logMotorDiagnosticEvent(index, "motor_bus_voltage_alert",
          "bus_voltage_v=" + std::to_string(state.bus_voltage) +
          ", trigger=bus_undervoltage, protection_hint=undervoltage_fault", "ERROR");
      }
    } else {
      state.low_voltage_reported = false;
    }
  }

  if (state.fault_code != 0 || state.fault_detail_1 != 0 || state.fault_detail_2 != 0) {
    if (!state.fault_code_reported) {
      state.fault_code_reported = true;
      motor_fault_event_count_++;
      logMotorDiagnosticEvent(index, "motor_fault_code", buildMotorFaultSummary(index), "ERROR");
    }
  } else {
    state.fault_code_reported = false;
  }
}

void HardwareBridgeNode::pollMotorDiagnostics()
{
  if (dry_run_ || diag_poll_period_s_ <= 0.0) {
    return;
  }

  const auto now_time = now();
  if (last_diag_poll_time_.nanoseconds() > 0 &&
      (now_time - last_diag_poll_time_).seconds() < diag_poll_period_s_) {
    return;
  }
  last_diag_poll_time_ = now_time;

  const std::size_t index = diag_poll_motor_index_ % motors_.size();
  const int fd = motors_[index].bus == 1 ? can0_fd_ : can1_fd_;
  readParameter(fd, motors_[index].id, PARAM_VBUS_701C);
  readParameter(fd, motors_[index].id, PARAM_DRV_FAULT);
  readParameter(fd, motors_[index].id, PARAM_DRV_FAULT_DETAIL_1);
  readParameter(fd, motors_[index].id, PARAM_DRV_FAULT_DETAIL_2);
  diag_poll_motor_index_ = (diag_poll_motor_index_ + 1) % motors_.size();
}

void HardwareBridgeNode::onTarget(const sim2real_interfaces::msg::RuntimeTarget::SharedPtr msg)
{
  std::scoped_lock<std::mutex> lock(target_mutex_);
  latest_target_ = msg->target;
  latest_raw_action_ = msg->raw_action;
  latest_target_source_ = msg->target_source;
  latest_target_stamp_ = rclcpp::Time(msg->stamp);
  target_sequence_ = msg->sequence;
}

void HardwareBridgeNode::onModelStatus(const std_msgs::msg::String::SharedPtr msg)
{
  const std::string current_model = toLowerCopy(extractJsonStringField(msg->data, "current_model"));
  const std::string switch_state = toLowerCopy(extractJsonStringField(msg->data, "switch_state"));

  std::scoped_lock<std::mutex> lock(target_mutex_);
  model_switch_active_ = !switch_state.empty() && switch_state != "idle";
  if (current_model.empty()) {
    return;
  }
  ActiveModelMode next_mode = ActiveModelMode::Rough;
  if (current_model == "crawl" || current_model == "ik") {
    next_mode = ActiveModelMode::Crawl;
  } else if (current_model == "wall") {
    next_mode = ActiveModelMode::Wall;
  }
  if (next_mode == active_model_mode_) {
    return;
  }

  active_model_mode_ = next_mode;
  const char * mode_name = "rough";
  if (active_model_mode_ == ActiveModelMode::Crawl) {
    active_default_dof_pos_ = crawl_default_dof_pos_;
    mode_name = "ik/crawl";
  } else if (active_model_mode_ == ActiveModelMode::Wall) {
    active_default_dof_pos_ = wall_default_dof_pos_;
    mode_name = "wall";
  } else {
    active_default_dof_pos_ = rough_default_dof_pos_;
  }
  RCLCPP_INFO(
    get_logger(),
    "Hardware active model reference updated to %s pose.",
    mode_name);
}

void HardwareBridgeNode::onImu(const sensor_msgs::msg::Imu::SharedPtr msg)
{
  std::scoped_lock<std::mutex> lock(imu_mutex_);

  const float raw_gx = static_cast<float>(msg->angular_velocity.x);
  const float raw_gy = static_cast<float>(msg->angular_velocity.y);
  const float raw_gz = static_cast<float>(msg->angular_velocity.z);

  const float accel_scale = imu_accel_in_g_ ? 9.80665f : 1.0f;
  const float raw_ax = static_cast<float>(msg->linear_acceleration.x) * accel_scale;
  const float raw_ay = static_cast<float>(msg->linear_acceleration.y) * accel_scale;
  const float raw_az = static_cast<float>(msg->linear_acceleration.z) * accel_scale;

  const auto & R = imu_rot_matrix_;
  const float gyro_x = R[0] * raw_gx + R[1] * raw_gy + R[2] * raw_gz;
  const float gyro_y = R[3] * raw_gx + R[4] * raw_gy + R[5] * raw_gz;
  const float gyro_z = R[6] * raw_gx + R[7] * raw_gy + R[8] * raw_gz;

  const float accel_x = R[0] * raw_ax + R[1] * raw_ay + R[2] * raw_az;
  const float accel_y = R[3] * raw_ax + R[4] * raw_ay + R[5] * raw_az;
  const float accel_z = R[6] * raw_ax + R[7] * raw_ay + R[8] * raw_az;

  imu_gyro_ = {gyro_x, gyro_y, gyro_z};
  imu_accel_ = {accel_x, accel_y, accel_z};
  if (!mahony_initialized_.load(std::memory_order_relaxed) &&
      imu_gravity_sample_count_ < kImuGravityAlignSamples) {
    imu_gravity_sum_[0] += accel_x;
    imu_gravity_sum_[1] += accel_y;
    imu_gravity_sum_[2] += accel_z;
    imu_gravity_sample_count_++;
  }
  // Track both ROS header time and local receive time. The local steady clock
  // is used for stale detection so scheduler jitter or device timestamp quirks
  // don't falsely trip the runtime guard.
  last_imu_stamp_ = rclcpp::Time(msg->header.stamp);
  last_imu_recv_time_ = std::chrono::steady_clock::now();
  has_received_imu_ = true;
  imu_fresh_ = true;
}

void HardwareBridgeNode::onEstop(const std_msgs::msg::Bool::SharedPtr msg)
{
  std::scoped_lock<std::mutex> lock(target_mutex_);
  const bool was_estop = estop_triggered_;
  estop_triggered_ = msg->data;
  if (estop_triggered_) {
    RCLCPP_WARN(get_logger(), "!!! E-stop received over /safety/estop !!!");
    logEvent("WARN", "estop_triggered", "E-stop received over /safety/estop.");
  } else {
    RCLCPP_INFO(get_logger(), "E-stop reset.");
    logEvent("INFO", "estop_reset", "E-stop reset via /safety/estop.");
    const bool user_estop_latch =
      safety_reason_.find("user E-stop") != std::string::npos ||
      (was_estop && safety_reason_.empty());
    if (safety_triggered_ && user_estop_latch) {
      safety_triggered_ = false;
      safety_reason_.clear();
      clip_active_logged_ = false;
      RCLCPP_INFO(get_logger(), "Cleared user E-stop safety latch.");
      logEvent("INFO", "safety_latch_reset", "Cleared user E-stop safety latch.");
    }
  }
}

void HardwareBridgeNode::onOdom(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  std::scoped_lock<std::mutex> lock(odom_mutex_);
  last_odom_stamp_ = rclcpp::Time(msg->header.stamp);

  odom_pos_[0] = static_cast<float>(msg->pose.pose.position.x);
  odom_pos_[1] = static_cast<float>(msg->pose.pose.position.y);
  odom_pos_[2] = static_cast<float>(msg->pose.pose.position.z);

  odom_quat_wxyz_[0] = static_cast<float>(msg->pose.pose.orientation.w);
  odom_quat_wxyz_[1] = static_cast<float>(msg->pose.pose.orientation.x);
  odom_quat_wxyz_[2] = static_cast<float>(msg->pose.pose.orientation.y);
  odom_quat_wxyz_[3] = static_cast<float>(msg->pose.pose.orientation.z);

  odom_linear_vel_[0] = static_cast<float>(msg->twist.twist.linear.x);
  odom_linear_vel_[1] = static_cast<float>(msg->twist.twist.linear.y);
  odom_linear_vel_[2] = static_cast<float>(msg->twist.twist.linear.z);

  odom_angular_vel_[0] = static_cast<float>(msg->twist.twist.angular.x);
  odom_angular_vel_[1] = static_cast<float>(msg->twist.twist.angular.y);
  odom_angular_vel_[2] = static_cast<float>(msg->twist.twist.angular.z);

  odom_fresh_ = true;
}

void HardwareBridgeNode::onReadLoop()
{
  // 1. Process CAN messages (only if CAN is open)
  if (!dry_run_) {
    for (std::size_t i = 0; i < 16; ++i) {
      motor_states_[i].stale_count++;
    }

    drainCanFrames(can0_fd_, 1, 50);
    drainCanFrames(can1_fd_, 2, 50);

    // Hold-over: apply last valid data for stale motors
    for (std::size_t i = 0; i < 16; ++i) {
      if (motor_states_[i].stale_count >= kHoldoverThreshold && motor_states_[i].has_valid_data) {
        motor_states_[i].position = motor_states_[i].last_valid_pos;
        motor_states_[i].velocity = motor_states_[i].last_valid_vel;
        motor_states_[i].torque = motor_states_[i].last_valid_torque;
        holdover_events_total_++;
        if (!motor_states_[i].stale_reported &&
            motor_states_[i].stale_count >= kMotorDropReportThreshold) {
          motor_states_[i].stale_reported = true;
          motor_states_[i].recovered_reported = false;
          motor_states_[i].disable_reported = true;
          motor_states_[i].last_power_event_reason =
            "no status frame received, stale_count=" + std::to_string(motor_states_[i].stale_count);
          motor_drop_event_count_++;
          logMotorPowerEvent(i, "dropped_or_unresponsive", motor_states_[i].last_power_event_reason);
        }
        if (shouldAttemptMotorRecovery(i)) {
          attemptMotorRecovery(i, "stale_feedback");
        }
      } else if (motor_states_[i].stale_count == 0 && motor_states_[i].stale_reported) {
        motor_states_[i].stale_reported = false;
        if (!motor_states_[i].recovered_reported) {
          motor_states_[i].recovered_reported = true;
          motor_recover_event_count_++;
          logMotorPowerEvent(i, "recovered", "status frame reception resumed");
        }
      }

      processMotorRecoverySequence(i);

      if (motor_states_[i].stale_count == 0) {
        updateNoEffectDetection(i);
        if (shouldAttemptNoEffectRecovery(i)) {
          attemptNoEffectRecovery(i, "wheel_no_effect");
        }
      }
    }
  }

  pollMotorDiagnostics();

  // 2. Fetch IMU data & update MahonyFilter
  auto now_time = now();
  double dt = 0.005;
  if (last_read_time_.nanoseconds() > 0) {
    dt = (now_time - last_read_time_).seconds();
    if (dt <= 0.0 || dt > 0.5) {
      dt = 0.005;
    }
  }
  last_read_time_ = now_time;

  std::array<float, 3> gyro{};
  std::array<float, 3> accel{0.0f, 0.0f, 9.81f};
  bool imu_fresh = false;
  double imu_age_ms = 0.0;
  {
    std::scoped_lock<std::mutex> lock(imu_mutex_);
    gyro = imu_gyro_;
    accel = imu_accel_;
    imu_fresh = imu_fresh_;
    imu_fresh_ = false;

    if (has_received_imu_) {
      const auto age = std::chrono::steady_clock::now() - last_imu_recv_time_;
      imu_age_ms = std::chrono::duration<double, std::milli>(age).count();
    } else if (last_imu_stamp_.nanoseconds() > 0) {
      const auto age_ns = (now_time - last_imu_stamp_).nanoseconds();
      imu_age_ms = age_ns > 0 ? static_cast<double>(age_ns) / 1.0e6 : 0.0;
    }
  }

  std::array<float, 4> quat{1.0f, 0.0f, 0.0f, 0.0f};
  const bool mahony_initialized = mahony_initialized_.load(std::memory_order_relaxed);
  if (imu_fresh || mahony_initialized) {
    if (!mahony_initialized) {
      std::array<float, 3> gravity_init = accel;
      {
        std::scoped_lock<std::mutex> lock(imu_mutex_);
        if (imu_gravity_sample_count_ >= kImuGravityAlignSamples) {
          gravity_init = {
            imu_gravity_sum_[0] / static_cast<float>(imu_gravity_sample_count_),
            imu_gravity_sum_[1] / static_cast<float>(imu_gravity_sample_count_),
            imu_gravity_sum_[2] / static_cast<float>(imu_gravity_sample_count_)
          };
        }
      }
      mahony_filter_->reset_with_accel(gravity_init);
      mahony_initialized_.store(true, std::memory_order_relaxed);
    }
    quat = mahony_filter_->update(accel, gyro, static_cast<float>(dt));
  }
  std::array<float, 3> projected_gravity = sim2real_common::get_gravity_orientation(quat);
  {
    std::scoped_lock<std::mutex> lock(imu_mutex_);
    projected_gravity_ = projected_gravity;
  }

  // Run RuntimeGuard check
  if (safety_enabled_ && !safety_triggered_) {
    std::vector<float> extra_vals;
    extra_vals.reserve(32);
    for (std::size_t i = 0; i < 16; ++i) {
      extra_vals.push_back(motor_states_[i].position);
      extra_vals.push_back(motor_states_[i].velocity);
    }
    bool estop_active = false;
    {
      std::scoped_lock<std::mutex> lock(target_mutex_);
      estop_active = estop_triggered_;
    }

    auto guard_decision = runtime_guard_->check(gyro, projected_gravity, imu_age_ms, estop_active, extra_vals);
    if (guard_decision.level == sim2real_common::GuardLevel::STOP) {
      safety_triggered_ = true;
      safety_reason_ = "Runtime Guard Stop: " + guard_decision.reason;
      RCLCPP_ERROR(get_logger(), "SAFETY TRIGGERED: %s", safety_reason_.c_str());
      logEvent("ERROR", "safety_triggered", safety_reason_);
      logProtectionEvent("runtime_guard_stop", guard_decision.reason, "safety_brake");
    } else if (guard_decision.level == sim2real_common::GuardLevel::WARN) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Safety Guard Warning: %s", guard_decision.reason.c_str());
    }
  }

  // 3. Populate RuntimeState message
  sim2real_interfaces::msg::RuntimeState msg;
  msg.stamp = now_time;
  msg.sequence = state_sequence_++;
  msg.source = dry_run_ ? "stub_hw" : "socket_can_hw";

  fresh_count_ = 0;
  holdover_count_ = 0;
  stale_max_ = 0;
  std::array<float, 16> dry_run_target_snapshot{};
  std::uint32_t dry_run_target_sequence = 0;
  if (dry_run_) {
    std::scoped_lock<std::mutex> lock(target_mutex_);
    dry_run_target_snapshot = latest_target_;
    dry_run_target_sequence = target_sequence_;
  }

  for (std::size_t i = 0; i < 16; ++i) {
    // Stale frames detection & holdover count
    if (!dry_run_) {
      if (motor_states_[i].stale_count > 0) {
        holdover_count_++;
        stale_max_ = std::max(stale_max_, motor_states_[i].stale_count);
      } else {
        fresh_count_++;
      }
    }
    
    if (dry_run_) {
      // Mock motor positions tracking target
      msg.joint_pos[i] = dry_run_target_snapshot[i];
      msg.joint_vel[i] = 0.0f;
      msg.joint_torque[i] = 0.0f;
      msg.update_counts[i] = dry_run_target_sequence;
    } else {
      msg.joint_pos[i] = motor_states_[i].position;
      msg.joint_vel[i] = motor_states_[i].velocity;
      msg.joint_torque[i] = motor_states_[i].torque;
      msg.update_counts[i] = motor_states_[i].update_count;
    }
  }

  msg.imu_gyro = gyro;
  msg.imu_accel = accel;
  msg.quat_wxyz = quat;
  msg.projected_gravity = projected_gravity;
  msg.imu_age_ms = imu_age_ms;
  msg.imu_fresh = imu_fresh || (imu_age_ms < 60.0); // Allow brief staleness

  msg.odom_age_ms = 0.0f;
  msg.odom_fresh = false;
  msg.odom_pos = {0.0f, 0.0f, 0.0f};
  msg.odom_quat_wxyz = {1.0f, 0.0f, 0.0f, 0.0f};
  msg.odom_linear_vel = {0.0f, 0.0f, 0.0f};
  msg.odom_angular_vel = {0.0f, 0.0f, 0.0f};
  msg.odom_local_pos = {0.0f, 0.0f, 0.0f};
  msg.odom_local_yaw = 0.0f;

  // Populate odom fields from subscriber data
  {
    std::scoped_lock<std::mutex> lock(odom_mutex_);
    if (odom_fresh_) {
      double odom_age = (now_time - last_odom_stamp_).seconds() * 1000.0;
      msg.odom_age_ms = static_cast<float>(odom_age);
      msg.odom_fresh = (odom_age < 200.0);  // 200ms threshold
      msg.odom_pos = odom_pos_;
      msg.odom_quat_wxyz = odom_quat_wxyz_;
      msg.odom_linear_vel = odom_linear_vel_;
      msg.odom_angular_vel = odom_angular_vel_;
      msg.odom_local_pos = odom_pos_;
      // Compute yaw from quaternion
      float qw = odom_quat_wxyz_[0], qx = odom_quat_wxyz_[1];
      float qy = odom_quat_wxyz_[2], qz = odom_quat_wxyz_[3];
      float siny_c = 2.0f * (qw * qz + qx * qy);
      float cosy_c = 1.0f - 2.0f * (qy * qy + qz * qz);
      msg.odom_local_yaw = std::atan2(siny_c, cosy_c);
    }
  }

  msg.fresh_count = dry_run_ ? 16 : fresh_count_;
  msg.holdover_count = dry_run_ ? 0 : holdover_count_;
  msg.stale_max = dry_run_ ? 0 : stale_max_;

  state_pub_->publish(msg);
}

void HardwareBridgeNode::onWriteLoop()
{
  const auto now_time = now();
  std::array<float, 16> target{};
  std::array<float, 16> active_default_pose = rough_default_dof_pos_;
  std::string target_source;
  bool model_switch_active = false;
  rclcpp::Time latest_target_stamp{0, 0, RCL_ROS_TIME};
  double age_ms = 0.0;

  {
    std::scoped_lock<std::mutex> lock(target_mutex_);
    target = latest_target_;
    target_source = latest_target_source_;
    active_default_pose = active_default_dof_pos_;
    model_switch_active = model_switch_active_;
    latest_target_stamp = latest_target_stamp_;
    
    if (latest_target_stamp.nanoseconds() > 0) {
      const auto age_ns = (now_time - latest_target_stamp).nanoseconds();
      age_ms = age_ns > 0 ? static_cast<double>(age_ns) / 1.0e6 : 0.0;
    }
  }

  if (target_source == "model_switch_to_model_pose") {
    active_default_pose = rough_default_dof_pos_;
  }
  const bool target_is_model_switch =
    target_source.rfind("model_switch_", 0) == 0;

  // Timeout guard: fall back to the active model's reference pose if target is stale
  if (latest_target_stamp.nanoseconds() == 0 || age_ms > target_timeout_ms_) {
    target = active_default_pose;
    target_source = "timeout_hold";
    if (!timeout_hold_logged_) {
      timeout_hold_logged_ = true;
      logEvent("WARN", "target_timeout_hold",
        "runtime target stale, switched to timeout_hold, age_ms=" + std::to_string(age_ms));
    }
  } else {
    timeout_hold_logged_ = false;
  }

  // Run SafetyMonitor check on incoming target commands
  std::array<float, 3> gyro{};
  std::array<float, 3> proj_grav{};
  bool estop_active = false;
  {
    std::scoped_lock<std::mutex> lock(imu_mutex_);
    gyro = imu_gyro_;
    proj_grav = projected_gravity_;
  }
  {
    std::scoped_lock<std::mutex> lock(target_mutex_);
    estop_active = estop_triggered_;
  }

  if (safety_enabled_ && !safety_triggered_) {
    auto * active_safety_monitor =
      (model_switch_active || target_is_model_switch) && model_switch_safety_monitor_ ?
      model_switch_safety_monitor_.get() :
      safety_monitor_.get();
    auto safety_decision = active_safety_monitor->check(target, active_default_pose, gyro, proj_grav, estop_active);
    if (safety_decision.level == sim2real_common::SafetyLevel::ESTOP || safety_decision.level == sim2real_common::SafetyLevel::BRAKE) {
      safety_triggered_ = true;
      safety_reason_ = "Safety Monitor Stop: " + safety_decision.message;
      RCLCPP_ERROR(get_logger(), "SAFETY TRIGGERED: %s", safety_reason_.c_str());
      logEvent("ERROR", "safety_triggered", safety_reason_);
      logProtectionEvent("safety_monitor_stop", safety_decision.message, "safety_brake");
    } else if (safety_decision.level == sim2real_common::SafetyLevel::CLIP) {
      target = safety_decision.clipped_target;
      target_source = "safety_clip";
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 1000, "Safety Monitor: Joint target clipped.");
      if (!clip_active_logged_) {
        clip_active_logged_ = true;
        logEvent("WARN", "target_clipped",
          "protection=safety_clip, reason=" + safety_decision.message + ", source=" + target_source);
      }
    } else {
      clip_active_logged_ = false;
    }
  }

  // Override to safety_brake if safety is triggered locally or by estop
  if (safety_triggered_) {
    target_source = "safety_brake";
  }

  // 1. Joint LPF command filtering (200Hz, dt=0.005s)
  std::array<float, 12> legs_in{};
  std::array<float, 12> legs_out{};
  std::array<float, 4> wheels_in{};
  std::array<float, 4> wheels_out{};

  std::copy(target.begin(), target.begin() + 12, legs_in.begin());
  std::copy(target.begin() + 12, target.end(), wheels_in.begin());

  lpf_legs_->filter(legs_in.data(), legs_out.data());
  lpf_wheels_->filter(wheels_in.data(), wheels_out.data());

  std::array<float, 16> filtered_target{};
  std::copy(legs_out.begin(), legs_out.end(), filtered_target.begin());
  std::copy(wheels_out.begin(), wheels_out.end(), filtered_target.begin() + 12);

  // 2. Control execution (MIT mode write over CAN)
  if (!dry_run_) {
    for (std::size_t i = 0; i < 16; ++i) {
      // Coordinate transform: sim_to_real
      // real = sign * sim + offset
      float sim_val = filtered_target[i];
      float real_val = motors_[i].direction * sim_val + motors_[i].offset;

      int fd = (motors_[i].bus == 1) ? can0_fd_ : can1_fd_;

      if (i < 12) {
        // Leg joints (RS03): MIT position control
        // Kp & Kd depend on whether we are holding pose, running policy, or in safety damping mode
        double kp_val = leg_kp_;
        double kd_val = leg_kd_;
        
        if (target_source == "safety_brake" || target_source == "safety_estop") {
          kp_val = 0.0;
          kd_val = 2.5; // Leg damping Kd
          real_val = 0.0; // Set to zero position (sign/offset will be ignored anyway under kp=0)
        } else if (target_source == "startup_soft_hold") {
          if (startup_soft_hold_start_time_.nanoseconds() == 0) {
            startup_soft_hold_start_time_ = now_time;
          }
          double elapsed = (now_time - startup_soft_hold_start_time_).seconds();
          double kp_scale = 0.125 + (1.0 - 0.125) * std::min(1.0, elapsed / 1.0); // 1.0s ramp
          kp_val = leg_kp_ * kp_scale;
          kd_val = leg_kd_;
        } else {
          startup_soft_hold_start_time_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
          if (
            target_source == "timeout_hold" ||
            target_source == "boot_hold" ||
            target_source == "runtime_zero_hold" ||
            target_source == "runtime_keep_pose" ||
            target_source == "runtime_keep_return_default" ||
            target_source == "startup_hold" ||
            target_source == "model_switch_to_stand" ||
            target_source == "model_switch_stand_hold" ||
            target_source == "model_switch_to_model_pose")
          {
            kp_val = leg_kp_;
            kd_val = leg_kd_;
          }
        }
        updateMotorCommandTracking(i, sim_val, target_source);
        writeOperationFrame(fd, motors_[i].id, motors_[i].model, real_val, 0.0, kp_val, kd_val, 0.0);
      } else {
        // Wheel joints (RS02): MIT velocity control (Kp = 0, Kd = wheel_kd_, velocity = target, position = 0)
        double vel_real = motors_[i].direction * sim_val; // Wheels actions are in velocity, apply sign
        double kd_val = wheel_kd_;
        if (target_source == "safety_brake" || target_source == "safety_estop") {
          vel_real = 0.0;
          kd_val = 2.0; // Wheel damping Kd
        }
        updateMotorCommandTracking(i, sim_val, target_source);
        writeOperationFrame(fd, motors_[i].id, motors_[i].model, 0.0, vel_real, 0.0, kd_val, 0.0);
      }
    }
  }
}

bool HardwareBridgeNode::enableMotor(int fd, int motor_id)
{
  const auto f = sim2real_common::encodeEnableFrame(static_cast<std::uint8_t>(motor_id), HOST_ID);
  return sendCanFrame(fd, f.ext_id, f.data.data(), f.dlc);
}

bool HardwareBridgeNode::disableMotor(int fd, int motor_id, bool clear_fault)
{
  const auto f = sim2real_common::encodeDisableFrame(static_cast<std::uint8_t>(motor_id), clear_fault, HOST_ID);
  return sendCanFrame(fd, f.ext_id, f.data.data(), f.dlc);
}

bool HardwareBridgeNode::readParameter(int fd, int motor_id, std::uint16_t param_id)
{
  const auto f = sim2real_common::encodeReadParamFrame(static_cast<std::uint8_t>(motor_id), param_id, HOST_ID);
  return sendCanFrame(fd, f.ext_id, f.data.data(), f.dlc);
}

bool HardwareBridgeNode::setModeRaw(int fd, int motor_id, std::int8_t mode)
{
  const auto f = sim2real_common::encodeWriteParamU8Frame(
    static_cast<std::uint8_t>(motor_id), PARAM_MODE, static_cast<std::uint8_t>(mode), HOST_ID);
  return sendCanFrame(fd, f.ext_id, f.data.data(), f.dlc);
}

bool HardwareBridgeNode::writeLimit(int fd, int motor_id, std::uint16_t param_id, float limit)
{
  const auto f = sim2real_common::encodeWriteParamFloatFrame(
    static_cast<std::uint8_t>(motor_id), param_id, limit, HOST_ID);
  return sendCanFrame(fd, f.ext_id, f.data.data(), f.dlc);
}

bool HardwareBridgeNode::writeParameterInt(int fd, int motor_id, std::uint16_t param_id, std::uint32_t value)
{
  const auto f = sim2real_common::encodeWriteParamU32Frame(
    static_cast<std::uint8_t>(motor_id), param_id, value, HOST_ID);
  return sendCanFrame(fd, f.ext_id, f.data.data(), f.dlc);
}

bool HardwareBridgeNode::writeOperationFrame(
  int fd,
  int motor_id,
  sim2real_common::MotorModel model,
  double pos,
  double vel,
  double kp_val,
  double kd_val,
  double torque)
{
  const auto f = sim2real_common::encodeOperationFrame(
    static_cast<std::uint8_t>(motor_id),
    sim2real_common::getMotorLimits(model),
    pos,
    vel,
    kp_val,
    kd_val,
    torque);
  return sendCanFrame(fd, f.ext_id, f.data.data(), f.dlc);
}

bool HardwareBridgeNode::initCan(const std::string& ifname, int& fd)
{
  struct sockaddr_can addr;
  struct ifreq ifr;

  if ((fd = ::socket(PF_CAN, SOCK_RAW, CAN_RAW)) < 0) {
    RCLCPP_ERROR(get_logger(), "Failed to create SocketCAN socket for %s", ifname.c_str());
    return false;
  }

  // Set non-blocking mode
  int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    RCLCPP_ERROR(get_logger(), "Failed to set socket to non-blocking for %s", ifname.c_str());
    ::close(fd);
    fd = -1;
    return false;
  }

  std::strncpy(ifr.ifr_name, ifname.c_str(), IFNAMSIZ - 1);
  if (::ioctl(fd, SIOCGIFINDEX, &ifr) < 0) {
    RCLCPP_ERROR(get_logger(), "Failed to ioctl SIOCGIFINDEX for %s", ifname.c_str());
    ::close(fd);
    fd = -1;
    return false;
  }

  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;

  if (::bind(fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
    RCLCPP_ERROR(get_logger(), "Failed to bind SocketCAN socket for %s", ifname.c_str());
    ::close(fd);
    fd = -1;
    return false;
  }

  RCLCPP_INFO(get_logger(), "Successfully bound to SocketCAN interface %s", ifname.c_str());
  return true;
}

bool HardwareBridgeNode::sendCanFrame(int fd, std::uint32_t can_id, const std::uint8_t* data, std::uint8_t dlc)
{
  if (fd < 0) return false;
  struct can_frame frame;
  frame.can_id = can_id | CAN_EFF_FLAG; // Extended frame format (29-bit CAN ID)
  frame.can_dlc = dlc;
  if (data) {
    std::memcpy(frame.data, data, dlc);
  } else {
    std::memset(frame.data, 0, 8);
  }

  ssize_t bytes_written = ::write(fd, &frame, sizeof(struct can_frame));
  if (bytes_written != sizeof(struct can_frame)) {
    int err = errno;
    // Track errors per bus for recovery logic
    if (fd == can0_fd_) {
      can0_error_count_++;
      if (can0_error_count_ >= kCanErrorThreshold) {
        RCLCPP_ERROR(get_logger(), "CAN0 write: %d consecutive errors (errno=%d: %s). Attempting reinit.",
          can0_error_count_, err, strerror(err));
        if (!reinitCan(can0_name_, can0_fd_, can0_error_count_)) {
          RCLCPP_FATAL(get_logger(), "CAN0 reinit failed! Triggering safety brake.");
          safety_triggered_ = true;
          safety_reason_ = "CAN0 bus failure - reinit failed";
          logEvent("FATAL", "safety_triggered", safety_reason_);
        }
      }
    } else if (fd == can1_fd_) {
      can1_error_count_++;
      if (can1_error_count_ >= kCanErrorThreshold) {
        RCLCPP_ERROR(get_logger(), "CAN1 write: %d consecutive errors (errno=%d: %s). Attempting reinit.",
          can1_error_count_, err, strerror(err));
        if (!reinitCan(can1_name_, can1_fd_, can1_error_count_)) {
          RCLCPP_FATAL(get_logger(), "CAN1 reinit failed! Triggering safety brake.");
          safety_triggered_ = true;
          safety_reason_ = "CAN1 bus failure - reinit failed";
          logEvent("FATAL", "safety_triggered", safety_reason_);
        }
      }
    }
    return false;
  }
  // Reset error count on success
  if (fd == can0_fd_) can0_error_count_ = 0;
  else if (fd == can1_fd_) can1_error_count_ = 0;
  return true;
}

bool HardwareBridgeNode::readCanFrame(int fd, void* frame_ptr, int timeout_us)
{
  if (fd < 0) return false;
  auto* frame = static_cast<struct can_frame*>(frame_ptr);

  if (timeout_us > 0) {
    struct timeval tv;
    tv.tv_sec = 0;
    tv.tv_usec = timeout_us;
    fd_set rdfs;
    FD_ZERO(&rdfs);
    FD_SET(fd, &rdfs);

    int ret = ::select(fd + 1, &rdfs, nullptr, nullptr, &tv);
    if (ret < 0) {
      int err = errno;
      if (err != EINTR) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
          "CAN select error (fd=%d): %s", fd, strerror(err));
      }
      return false;
    }
    if (ret == 0) {
      return false; // timeout, normal
    }
  }

  ssize_t bytes_read = ::read(fd, frame, sizeof(struct can_frame));
  if (bytes_read < 0) {
    int err = errno;
    if (err != EAGAIN && err != EWOULDBLOCK) {
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000,
        "CAN read error (fd=%d): %s", fd, strerror(err));
    }
    return false;
  }
  return (bytes_read == sizeof(struct can_frame));
}

bool HardwareBridgeNode::reinitCan(const std::string& ifname, int& fd, int& error_count)
{
  RCLCPP_WARN(get_logger(), "Attempting to reinitialize CAN interface: %s", ifname.c_str());
  logEvent("WARN", "can_reinit_attempt", "interface=" + ifname + ", consecutive_errors=" + std::to_string(error_count));
  if (fd >= 0) {
    ::close(fd);
    fd = -1;
  }
  bool success = initCan(ifname, fd);
  if (success) {
    error_count = 0;
    const int recovered_bus = (&fd == &can0_fd_) ? 1 : 2;
    if (!initializeMotorsOnBus(recovered_bus, "can_reinit")) {
      logEvent("ERROR", "motor_reinit_after_can_reinit_failed",
        "interface=" + ifname + ", bus=" + std::to_string(recovered_bus));
    }
    RCLCPP_INFO(get_logger(), "CAN interface %s reinitialized successfully.", ifname.c_str());
    logEvent("INFO", "can_reinit_success", "interface=" + ifname);
  } else {
    logEvent("ERROR", "can_reinit_failed", "interface=" + ifname);
  }
  return success;
}

}  // namespace sim2real_hw

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<sim2real_hw::HardwareBridgeNode>();
  rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 6);
  executor.add_node(node);
  executor.spin();
  rclcpp::shutdown();
  return 0;
}
