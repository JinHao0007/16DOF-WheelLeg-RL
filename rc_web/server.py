"""rc_web：16DOF 轮足狗 —— 电机监控 + 遥控器状态 Web 页面（独立网页端目录）。

启动：
    python3 rc_web/server.py --config rc_web/config.yaml

页面：
    http://<主机>:8080

接口：
    GET  /api/state             全量状态（电机 16 台 + 遥控器 + 指令）
    POST /api/scan              "确认指令"扫描：逐台读 0x7019 判断在线
    POST /api/motor             {index, action: enable|disable|jog, value}
    POST /api/drive             {enabled: true/false}  整机遥控驱动
    POST /api/estop             急停（全部失能）
    POST /api/reset_estop       解除急停锁存
    POST /api/remote/reset      重置遥控器急停锁存

只做监控时不需要任何参数就能跑；没有硬件时用 config 里的 loopback 假电机。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import stack  # noqa: E402

# 电机通讯栈目录由 stack.py 自动定位（只读引用它的模块，不改它）
STACK_DIR = stack.find_stack_dir()
stack.add_to_syspath(STACK_DIR)

import yaml  # noqa: E402

from dog import DogLink  # noqa: E402
from rc_map import CommandMapper  # noqa: E402
from rc_sbus import SWITCH_HIGH, SWITCH_LOW, SbusRemote  # noqa: E402


class Service:
    """进程级单例：持有狗、遥控器、映射器，并跑两个后台线程。"""

    def __init__(self, cfg: dict) -> None:
        self.cfg = cfg
        self.dog = DogLink(cfg)

        rc = cfg.get("remote") or {}
        self.remote = SbusRemote(
            port=str(rc.get("port", "/dev/rc_rc_rx")),
            baudrate=int(rc.get("baudrate", 100000)),
            timeout=float(rc.get("timeout_s", 0.02)),
            axis_deadzone=int(rc.get("deadzone", 50)),
        )
        self.mapper = CommandMapper(
            max_vx=float(rc.get("max_vx", 0.8)),
            max_vy=float(rc.get("max_vy", 0.3)),
            max_yaw_rate=float(rc.get("max_yaw_rate", 0.5)),
            invert_vx=bool(rc.get("invert_vx", True)),
            invert_vy=bool(rc.get("invert_vy", False)),
            invert_yaw=bool(rc.get("invert_yaw", True)),
            active_threshold=int(rc.get("active_threshold", 50)),
            axis_full_scale=float(rc.get("full_scale", 660.0)),
            estop_channel=int(rc.get("estop_channel", 7)),
            estop_level=str(rc.get("estop_level", "high")),
            estop_debounce_frames=int(rc.get("estop_debounce", 3)),
            estop_latch=bool(rc.get("estop_latch", True)),
        )
        self.rc_enabled = bool(rc.get("enabled", True))
        self.poll_hz = float(rc.get("poll_hz", 50.0))

        self.lock = threading.RLock()
        self.cmd = self.mapper.map([0] * 10, [0] * 6)
        self.remote_state = self.remote.state
        self._stop = threading.Event()
        self._threads = []
        self.boot_error = ""
        self.drive_wanted = False
        # 遥控器模式拨杆的防抖/沿触发状态
        self._ms_candidate = None
        self._ms_count = 0
        self._ms_stable = None

    # ------------------------------------------------------------------ 启动
    def start(self) -> None:
        try:
            self.dog.open()
        except Exception as exc:  # noqa: BLE001
            self.boot_error = "总线打开失败：%s: %s" % (type(exc).__name__, exc)
            print("[rc_console] " + self.boot_error, file=sys.stderr)
        try:
            self.dog.start_loop()
        except Exception as exc:  # noqa: BLE001
            print("[rc_console] 控制循环启动失败：%s" % exc, file=sys.stderr)

        if self.rc_enabled:
            if not self.remote.open():
                print("[rc_console] 遥控器：%s" % self.remote.state.error, file=sys.stderr)
            self._threads.append(threading.Thread(target=self._remote_loop, name="rc-loop", daemon=True))
        self._threads.append(threading.Thread(target=self._scan_loop, name="scan-loop", daemon=True))
        for t in self._threads:
            t.start()

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=1.0)
        self.remote.close()
        self.dog.close()

    # ------------------------------------------------------------------ 遥控轮询
    def _remote_loop(self) -> None:
        period = 1.0 / self.poll_hz if self.poll_hz > 0 else 0.02
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                st = self.remote.poll()
                if st.connected:
                    cmd = self.mapper.map(st.axes, st.switches)
                    if cmd.estop and not self.dog.estop:
                        self.dog.estop_all(source="remote")
                    elif (not cmd.estop and self.dog.estop
                          and self.dog.estop_source == "remote"
                          and not self.mapper.estop_latch):
                        # CH10 拨回低位：遥控器急停自动恢复
                        self.dog.reset_estop()
                        if self.dog.mode == "manual":
                            self.dog.set_mode("manual", source="remote")
                    self._handle_mode_switch(st)
                    self.dog.apply_remote(cmd)
                else:
                    # 遥控断开：轮速归零，避免"人松手车还在跑"
                    zero = self.mapper.map([0] * 10, [0] * 6)
                    self.dog.apply_remote(zero)
                    cmd = zero
                with self.lock:
                    self.remote_state = st
                    self.cmd = cmd
            except Exception as exc:  # noqa: BLE001
                with self.lock:
                    self.remote_state.error = "遥控轮询异常：%s: %s" % (type(exc).__name__, exc)
            dt = period - (time.monotonic() - t0)
            if dt > 0:
                time.sleep(dt)

    # ------------------------------------------------------------------ 开机扫描
    def _handle_mode_switch(self, st) -> None:
        """遥控器模式拨杆（SwD -> 某个通道）：稳定 N 帧后按沿触发切换模式。

        第一次只记录当前位置、不切换，避免开机时拨杆停在手动位就自动使能 16 台电机。
        """
        ch = self.dog.mode_switch_channel
        if ch < 1 or ch > 10:
            return
        idx = ch - 5
        if idx < 0 or idx >= len(st.switches):
            return
        level = st.switches[idx]
        if level == self._ms_candidate:
            self._ms_count += 1
        else:
            self._ms_candidate = level
            self._ms_count = 1
        if self._ms_count < self.dog.mode_switch_debounce:
            return
        if self._ms_stable is None:
            self._ms_stable = level
            return
        if level == self._ms_stable:
            return
        self._ms_stable = level
        manual_level = SWITCH_HIGH if self.dog.mode_switch_manual_level == "high" else SWITCH_LOW
        want = "manual" if level == manual_level else "rl"
        if want != self.dog.mode:
            res = self.dog.set_mode(want, source="remote")
            if not res.get("ok"):
                # 切不过去（比如急停中/总线没开）：记下错误，页面能看到
                with self.lock:
                    self.boot_error = "遥控拨杆切换 %s 失败：%s" % (want, res.get("error", ""))

    def _scan_loop(self) -> None:
        # 页面启动后先扫一次"确认指令"
        try:
            self.do_scan()
        except Exception as exc:  # noqa: BLE001
            print("[rc_console] 首次扫描失败：%s" % exc, file=sys.stderr)
        # 之后每 10 秒刷新一次在线状态（只在没有任何电机使能时才扫，避免打断保位）
        while not self._stop.wait(10.0):
            try:
                with self.dog.lock:
                    busy = bool(any(self.dog.enabled) or self.dog.drive_enabled or self.dog.estop)
                if busy or self.dog.scanning:
                    continue
                self.do_scan()
            except Exception:  # noqa: BLE001
                pass

    def do_scan(self) -> dict:
        if self.dog.scanning:
            return {"ok": False, "error": "扫描进行中"}
        return {"ok": True, "result": self.dog.scan()}

    # ------------------------------------------------------------------ 状态
    def snapshot(self) -> dict:
        with self.lock:
            rs = self.remote_state
            cmd = self.cmd
        state = self.dog.state()
        state["remote"] = rs.to_dict()
        state["command"] = cmd.to_dict()
        state["boot_error"] = self.boot_error
        state["rc_enabled"] = self.rc_enabled
        return state


SERVICE: Service = None  # type: ignore


def _send_json(handler, code: int, obj) -> None:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def _send_static(handler, path: Path, content_type: str) -> None:
    if not path.exists():
        handler.send_error(404, str(path))
        return
    body = path.read_bytes()
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


class Handler(BaseHTTPRequestHandler):
    server_version = "RCConsole/1.0"

    def log_message(self, fmt, *args):
        if "/api/state" in (fmt % args):
            return
        super().log_message(fmt, *args)

    # ------------------------------------------------------------ GET
    def do_GET(self):
        url = urlparse(self.path)
        static = _HERE / "static"
        if url.path in ("/", "/index.html"):
            return _send_static(self, static / "index.html", "text/html; charset=utf-8")
        if url.path == "/static/app.js":
            return _send_static(self, static / "app.js", "application/javascript; charset=utf-8")
        if url.path == "/static/style.css":
            return _send_static(self, static / "style.css", "text/css; charset=utf-8")
        if url.path == "/api/state":
            return _send_json(self, 200, SERVICE.snapshot())
        if url.path == "/api/config":
            cfg = SERVICE.cfg
            return _send_json(self, 200, {
                "calibration": SERVICE.dog.calib_path,
                "contract": SERVICE.dog.contract_path,
                "buses": SERVICE.dog.bus_specs_cfg,
                "remote": (cfg.get("remote") or {}),
                "drive": (cfg.get("drive") or {}),
            })
        return self.send_error(404, self.path)

    # ------------------------------------------------------------ POST
    def do_POST(self):
        url = urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length else b""
            data = json.loads(body) if body else {}
        except Exception as exc:  # noqa: BLE001
            return _send_json(self, 400, {"ok": False, "error": "请求体解析失败：%s" % exc})

        try:
            result = self._handle_post(url.path, data)
        except Exception as exc:  # noqa: BLE001
            return _send_json(self, 500, {
                "ok": False,
                "error": "%s: %s" % (type(exc).__name__, exc),
                "traceback": traceback.format_exc(),
            })
        if result is None:
            return self.send_error(404)
        return _send_json(self, 200, result)

    def _handle_post(self, path: str, data: dict):
        dog: DogLink = SERVICE.dog
        if path == "/api/scan":
            return SERVICE.do_scan()
        if path == "/api/motor":
            index = int(data.get("index", -1))
            action = str(data.get("action", "")).strip().lower()
            if not (0 <= index < 16):
                return {"ok": False, "error": "index 必须在 0..15"}
            if action == "enable":
                return dog.enable_joint(index)
            if action == "disable":
                return dog.disable_joint(index)
            if action == "jog":
                return dog.jog_joint(index, float(data.get("value", 0.0)))
            return {"ok": False, "error": "未知 action：%s" % action}
        if path == "/api/mode":
            return dog.set_mode(str(data.get("mode", "")), source="web")
        if path == "/api/drive":
            return dog.set_drive(bool(data.get("enabled", False)))
        if path == "/api/estop":
            dog.estop_all()
            return {"ok": True}
        if path == "/api/reset_estop":
            dog.reset_estop()
            return {"ok": True}
        if path == "/api/remote/reset":
            SERVICE.mapper.reset_estop()
            return {"ok": True}
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description="16DOF 电机监控 / 遥控器 Web 控制台")
    parser.add_argument("--config", default=str(_HERE / "config.yaml"))
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    host = args.host or str((cfg.get("server") or {}).get("host", "0.0.0.0"))
    port = args.port or int((cfg.get("server") or {}).get("port", 8080))

    global SERVICE
    SERVICE = Service(cfg)
    SERVICE.start()

    httpd = ThreadingHTTPServer((host, port), Handler)
    print("\n[rc_console] 页面地址 -> http://%s:%d\n" % (host, port))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[rc_console] 收到 Ctrl+C，正在停止……")
    finally:
        try:
            SERVICE.stop()
        except Exception:  # noqa: BLE001
            pass
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())