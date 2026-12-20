#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${ROOT_DIR}/build_bench"
INC_DIR="${ROOT_DIR}/src/sim2real_common/include"

DO_BRINGUP_CAN=0
DO_ROS2=0

for arg in "$@"; do
  case "$arg" in
    --bringup-can)
      DO_BRINGUP_CAN=1
      ;;
    --ros2)
      DO_ROS2=1
      ;;
    --help|-h)
      echo "Usage: $0 [--bringup-can] [--ros2]"
      echo "  (no flags)      Build & run C++ protocol unit test + build standalone sim2real_motor_tester"
      echo "  --bringup-can   Bring up detected gs_usb CAN interfaces at 1 Mbps"
      echo "  --ros2          Also run colcon build for sim2real_common, sim2real_interfaces, sim2real_hw"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${BUILD_DIR}"

echo "=== [1/3] Compiling & running C++ protocol unit test ==="
g++ -std=c++17 -O2 -Wall -Wextra -I"${INC_DIR}" \
  "${ROOT_DIR}/src/sim2real_hw/test/test_robstride_protocol.cpp" \
  -o "${BUILD_DIR}/test_robstride_protocol"
"${BUILD_DIR}/test_robstride_protocol"

echo ""
echo "=== [2/3] Compiling & running U-346-Load-v3 contract unit test ==="
g++ -std=c++17 -O2 -Wall -Wextra -I"${INC_DIR}" \
  "${ROOT_DIR}/src/sim2real_hw/test/test_u346_contract.cpp" \
  -o "${BUILD_DIR}/test_u346_contract"
"${BUILD_DIR}/test_u346_contract"

echo ""
echo "=== [3/3] Compiling standalone SocketCAN bare-motor bench tester ==="
g++ -std=c++17 -O2 -Wall -Wextra -I"${INC_DIR}" \
  "${ROOT_DIR}/src/sim2real_hw/src/motor_bench_tester.cpp" \
  -o "${BUILD_DIR}/sim2real_motor_tester"
echo "[OK] Built: ${BUILD_DIR}/sim2real_motor_tester"

if [[ "${DO_BRINGUP_CAN}" -eq 1 ]]; then
  echo ""
  echo "=== Bringing up gs_usb CAN interfaces at 1 Mbps ==="
  for devpath in /sys/class/net/can*; do
    [[ -e "$devpath" ]] || continue
    iface="$(basename "$devpath")"
    drv=""
    if [[ -L "$devpath/device/driver" ]]; then
      drv="$(basename "$(readlink -f "$devpath/device/driver")")"
    fi
    if [[ "$drv" == "gs_usb" ]]; then
      echo "  -> UP $iface (driver=$drv, bitrate=1000000)"
      sudo ip link set "$iface" down 2>/dev/null || true
      sudo ip link set "$iface" up type can bitrate 1000000
    else
      echo "  -> SKIP $iface (driver=${drv:-unknown})"
    fi
  done
  ip -br link show type can || true
fi

if [[ "${DO_ROS2}" -eq 1 ]]; then
  echo ""
  echo "=== Building ROS2 packages via colcon ==="
  cd "${ROOT_DIR}"
  colcon build --packages-select sim2real_common sim2real_interfaces sim2real_hw
  echo "[OK] ROS2 build finished. Remember: source ${ROOT_DIR}/install/setup.bash"
fi

echo ""
echo "Next steps:"
echo "  1) Read-only scan:  ${BUILD_DIR}/sim2real_motor_tester --scan"
echo "  2) Dry-run 1 motor: ${BUILD_DIR}/sim2real_motor_tester --test-joint fl_hip_abduction"
echo "  3) Drive 1 motor:   ${BUILD_DIR}/sim2real_motor_tester --test-joint fl_hip_abduction --yes"
