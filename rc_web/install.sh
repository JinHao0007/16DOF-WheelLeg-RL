#!/usr/bin/env bash
# =============================================================================
# rc_web 一键安装：装依赖 + 建 systemd 开机自启
#
# 网页端是独立文件夹（仓库根/rc_web），电机通讯栈是旁边的
# 「电机通讯栈（待测）」（或 nano 上叫 rc_motor_stack）。本脚本只写
# rc_web 自己的 systemd 服务，不改电机通讯栈里的任何文件。
#
# 用法（在狗上执行）：
#   cd ~/rc_web
#   bash install.sh
#
# 无终端/远程自动化时（sudo 要不了密码）：
#   SUDO_PW=nvidia bash install.sh
#
# 会做四件事：
#   1. 检查 python3 与依赖（pyserial / PyYAML / numpy）
#   2. 把当前用户加进 dialout 组（串口权限）
#   3. 写 /etc/systemd/system/rc-console.service
#   4. 立刻启动 + 设为开机自启
# =============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEB_DIR="$HERE"
SERVICE="rc-console"

# sudo 包装：有终端时用普通 sudo；无终端时用 SUDO_PW 环境变量喂密码
SUDO() {
  if [ -n "${SUDO_PW:-}" ]; then
    echo "$SUDO_PW" | sudo -S -p "" "$@"
  else
    sudo "$@"
  fi
}

# 找电机通讯栈目录：环境变量 RC_MOTOR_STACK → 同级「电机通讯栈（待测）」→ 同级 rc_motor_stack → 上一级
find_stack() {
  local c
  for c in "${RC_MOTOR_STACK:-}" "$WEB_DIR/../电机通讯栈（待测）" "$WEB_DIR/../rc_motor_stack" "$WEB_DIR/.."; do
    [ -n "$c" ] || continue
    if [ -d "$c/rl_deploy" ] && [ -d "$c/can_io/python" ]; then
      (cd "$c" && pwd)
      return 0
    fi
  done
  return 1
}

if ! STACK="$(find_stack)"; then
  echo "[错误] 找不到电机通讯栈目录（需要含 rl_deploy 和 can_io/python）。"
  echo "       把电机通讯栈放在 $(dirname "$WEB_DIR") 下，或设置环境变量 RC_MOTOR_STACK 再跑。"
  exit 1
fi

PORT="$(python3 - "$HERE/config.yaml" <<'PY'
import sys
try:
    import yaml
    cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}
    print(int((cfg.get("server") or {}).get("port", 8080)))
except Exception:
    print(8080)
PY
)"

echo "=============================================="
echo " rc_web 安装"
echo " 网页端目录 : $WEB_DIR"
echo " 电机通讯栈 : $STACK"
echo " 页面端口   : $PORT"
echo " 当前用户   : $(whoami)"
echo "=============================================="

# ---------------------------------------------------------------- 1. Python
command -v python3 >/dev/null 2>&1 || { echo "[错误] 没有 python3"; exit 1; }
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' \
  || { echo "[错误] Python 版本过低（需要 3.9+）"; exit 1; }
echo "[1/4] python3: $(python3 -V 2>&1)"

# ---------------------------------------------------------------- 2. 依赖
need_pip() {
  if python3 -m pip --version >/dev/null 2>&1; then
    python3 -m pip install "$@" || python3 -m pip install --break-system-packages "$@" || true
  else
    echo "[警告] 没有 pip，请手动安装：$*"
  fi
}

for mod in serial yaml numpy; do
  if python3 -c "import $mod" >/dev/null 2>&1; then
    echo "      $mod 已安装"
  else
    echo "      安装 $mod ..."
    case "$mod" in
      serial) need_pip pyserial ;;
      yaml)   need_pip PyYAML ;;
      numpy)  need_pip numpy ;;
    esac
  fi
done

# ---------------------------------------------------------------- 3. 串口权限
if id -nG "$(whoami)" | grep -qw dialout; then
  echo "[2/4] 已在 dialout 组"
else
  echo "[2/4] 把 $(whoami) 加入 dialout 组"
  SUDO usermod -aG dialout "$(whoami)" || echo "[警告] 加组失败，串口可能没权限"
  echo "      注意：重新登录后才会生效"
fi

# ---------------------------------------------------------------- 4. systemd
# 注意：不能直接 `echo 密码 | sudo tee <<EOF`，那样 tee 的输入会被密码管道占掉，
# 写出来是空文件（systemd 会报 masked）。先写成临时文件，再 sudo cp。
echo "[3/4] 写 systemd 服务 /etc/systemd/system/${SERVICE}.service"
UNIT_TMP="$(mktemp)"
cat > "$UNIT_TMP" <<EOF
[Unit]
Description=16DOF 轮足狗 电机监控与遥控 Web 控制台
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=$(whoami)
Group=$(id -gn)
WorkingDirectory=$WEB_DIR
ExecStart=/usr/bin/python3 $WEB_DIR/server.py --config $WEB_DIR/config.yaml
Environment=PYTHONUNBUFFERED=1
Environment=RC_MOTOR_STACK=$STACK
SupplementaryGroups=dialout
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF
SUDO cp "$UNIT_TMP" "/etc/systemd/system/${SERVICE}.service"
rm -f "$UNIT_TMP"

SUDO systemctl daemon-reload
echo "[4/4] 启动并设为开机自启"
SUDO systemctl unmask "${SERVICE}" 2>/dev/null || true
SUDO systemctl enable "${SERVICE}"
SUDO systemctl restart "${SERVICE}"

sleep 2
SUDO systemctl --no-pager --lines=8 status "${SERVICE}" || true

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
echo ""
echo "========================= 安装完成 ========================="
echo " 页面地址: http://${IP}:${PORT}"
echo ""
echo " 常用命令："
echo "   sudo systemctl status ${SERVICE}      # 看运行状态"
echo "   sudo systemctl restart ${SERVICE}     # 重启"
echo "   sudo journalctl -u ${SERVICE} -f      # 看日志"
echo "   sudo systemctl disable ${SERVICE}     # 关掉开机自启"
echo "============================================================="