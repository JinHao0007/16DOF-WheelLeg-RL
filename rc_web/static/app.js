/* rc_console 前端：轮询 /api/state，渲染 16 个电机卡片 + 遥控器面板。 */

let STATE = null;
let CURRENT = -1;          // 当前打开卡片的 MotorBus 索引
let INPUT_INITED = false;  // 输入框是否已按当前卡片初值填过（避免每 500ms 刷新把用户输入冲掉）
let TIMER = null;

const $ = (id) => document.getElementById(id);

async function api(path, body) {
  const opt = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const res = await fetch(path, opt);
  return res.json();
}

/* ---------------- 主循环 ---------------- */
async function tick() {
  try {
    STATE = await api("/api/state");
    render(STATE);
    if (CURRENT >= 0) renderModal(STATE);
  } catch (err) {
    $("subline").textContent = "连不上后端：" + err;
  }
}

function render(s) {
  // 顶部
  const busText = (s.buses || []).map(b => `${b.name}=${b.spec || "未配置"}`).join("  ");
  $("chipBuses").innerHTML = `总线：<b>${esc(busText)}</b>`;
  $("chipCalib").innerHTML = `标定表：<b>${esc(s.calib || "—")}</b>${s.calib_verified ? "" : "（未验证）"}`;
  const manual = s.mode === "manual";
  $("btnRL").classList.toggle("active", !manual);
  $("btnManual").classList.toggle("active", manual);

  const online = (s.motors || []).filter(m => m.online === true).length;
  const known = (s.motors || []).filter(m => m.online !== null).length;

  // 顶部狗状态卡片
  const heroManual = s.mode === "manual";
  $("heroBadge").textContent = heroManual ? "手动控制" : "RL 接管";
  $("heroOnline").textContent = `${online}/${known || 16}`;
  $("heroMode").textContent = heroManual ? "手动控制" : "RL 接管";
  $("heroSource").textContent = s.mode_source === "remote" ? "遥控器" : "网页";
  const rcOk = !!(s.remote && s.remote.connected);
  $("heroRemote").textContent = rcOk ? "已连接" : "未连接";
  $("heroRemote").style.color = rcOk ? "#c9ffe6" : "#ff8a8a";
  $("heroEstop").textContent = s.estop ? "已触发" : "正常";
  $("heroEstop").style.color = s.estop ? "#ff6b6b" : "#7ef0c0";
  $("heroVoltage").textContent = s.bus_voltage ? s.bus_voltage.toFixed(2) + " V" : "—";

  $("subline").textContent =
    `在线 ${online}/${known || 16}　` +
    (s.scanning ? "正在扫描…" : "") +
    (s.open_error ? `　总线错误：${s.open_error}` : "") +
    (s.boot_error ? `　启动错误：${s.boot_error}` : "");

  // 电机
  const front = (s.motors || []).filter(m => m.display >= 0 && m.display < 8)
    .sort((a, b) => a.display - b.display);
  const rear = (s.motors || []).filter(m => m.display >= 8)
    .sort((a, b) => a.display - b.display);
  $("rowFront").innerHTML = front.map(motorCard).join("");
  $("rowRear").innerHTML = rear.map(motorCard).join("");

  document.querySelectorAll(".motor").forEach(el => {
    el.addEventListener("click", () => openModal(Number(el.dataset.index)));
  });

  // 遥控器
  renderRemote(s);
}

function motorCard(m) {
  const online = m.online === true;
  const off = m.online === false;
  const cls = ["motor"];
  if (off) cls.push("offline");
  if (m.enabled) cls.push("enabled");
  const stateDot = online ? "green" : (off ? "red" : "gray");
  const stateText = online ? "在线" : (off ? "离线" : "未扫描");
  const unit = m.is_wheel ? " rad/s" : "°";
  const pos = m.is_wheel ? m.vel.toFixed(2) : m.pos_deg.toFixed(1);
  return `<button class="${cls.join(" ")}" data-index="${m.index}">
    <div class="m-name">${esc(m.name_cn)}</div>
    <div class="m-state"><span class="dot ${stateDot}"></span><span>${stateText}${m.enabled ? " · 已使能" : ""}</span></div>
    <div class="m-meta">温度 ${m.temp ? m.temp.toFixed(1) + " ℃" : "—"}</div>
    <div class="m-meta">${m.is_wheel ? "转速" : "角度"} ${pos}${unit}</div>
  </button>`;
}

function renderRemote(s) {
  const r = s.remote || {};
  const connected = !!r.connected;
  $("rcDot").className = "dot " + (connected ? "green" : "red");
  $("rcText").textContent = connected ? "遥控器已连接" : "遥控器未连接";
  $("rcError").textContent = connected ? (r.warning || "") : (r.error || "未收到遥控器数据");
  $("rcPort").textContent = r.port || "—";
  $("rcFrames").textContent = r.frames != null ? r.frames : "—";
  $("rcAge").textContent = r.last_frame_age_s != null
    ? (r.last_frame_age_s > 1000 ? "从未" : r.last_frame_age_s.toFixed(2) + " s 前") : "—";

  const cmd = s.command || {};
  $("cmdVx").textContent = (cmd.vx ?? 0).toFixed(3);
  $("cmdVy").textContent = (cmd.vy ?? 0).toFixed(3);
  $("cmdYaw").textContent = (cmd.yaw ?? 0).toFixed(3);
  $("cmdEstop").textContent = cmd.estop ? "是" : (cmd.estop_latched ? "已锁存" : "否");

  const axes = r.axes || [];
  const names = ["CH1", "CH2", "CH3", "CH4", "CH5", "CH6", "CH7", "CH8", "CH9", "CH10"];
  $("channels").innerHTML = names.map((n, i) => {
    const v = axes[i] ?? 0;
    return `<div class="ch"><span>${n}</span><b class="${v === 0 ? "zero" : ""}">${v}</b></div>`;
  }).join("");

  const sw = r.switches || [];
  const swNames = ["CH5", "CH6", "CH7", "CH8", "CH9", "CH10"];
  const swText = { "-1": "低", "0": "中", "1": "高" };
  $("switches").innerHTML = swNames.map((n, i) => {
    const v = sw[i];
    const cls = v === 1 ? "high" : (v === -1 ? "low" : "");
    return `<div class="sw ${cls}">${n}<b>${swText[v] ?? "—"}</b></div>`;
  }).join("");
}

/* ---------------- 弹窗 ---------------- */
function openModal(index) {
  CURRENT = index;
  INPUT_INITED = false;
  $("mask").classList.add("show");
  if (STATE) renderModal(STATE);
  setTimeout(() => $("mInput").focus(), 50);
}

function closeModal() {
  CURRENT = -1;
  $("mask").classList.remove("show");
}

function renderModal(s) {
  const m = (s.motors || []).find(x => x.index === CURRENT);
  if (!m) return;
  $("mTitle").textContent = m.name_cn;
  $("mJoint").textContent = `${m.joint}　·　总线 ${m.bus}　·　CAN ID ${m.mid}`;

  const badges = [];
  badges.push(m.online === true
    ? `<span class="badge ok">在线</span>`
    : (m.online === false ? `<span class="badge bad">离线</span>` : `<span class="badge">未扫描</span>`));
  badges.push(m.enabled ? `<span class="badge ok">已使能</span>` : `<span class="badge">未使能</span>`);
  if (m.fault) badges.push(`<span class="badge bad">故障 0x${m.fault.toString(16)}</span>`);
  if (m.temp >= 80) badges.push(`<span class="badge warn">温度偏高</span>`);
  $("mStatus").innerHTML = badges.join("");

  $("mBusId").textContent = `${m.bus} / ${m.mid}`;
  $("mModel").textContent = m.model;
  $("mDir").textContent = `${m.direction > 0 ? "+1" : "-1"} / ${m.zero_offset.toFixed(3)} rad`;
  $("mLimit").textContent = m.is_wheel
    ? `${m.limit[0].toFixed(1)} ~ ${m.limit[1].toFixed(1)} rad/s`
    : `${m.limit[0].toFixed(2)} ~ ${m.limit[1].toFixed(2)} rad（${(m.limit[0] * 57.2958).toFixed(0)}° ~ ${(m.limit[1] * 57.2958).toFixed(0)}°）`;
  $("mPos").textContent = m.is_wheel
    ? `${m.pos_rad.toFixed(3)} rad　（转速 ${m.vel.toFixed(2)} rad/s）`
    : `${m.pos_deg.toFixed(2)}°　（${m.pos_rad.toFixed(3)} rad）`;
  $("mTemp").textContent = m.temp ? `${m.temp.toFixed(1)} ℃` : "—";
  $("mTorque").textContent = `${m.torque.toFixed(2)} N·m`;
  $("mFault").textContent = m.fault ? `0x${m.fault.toString(16).toUpperCase()}` : "正常（0）";
  $("mAge").textContent = m.fresh ? "本帧有新反馈" : `连续 ${m.age_steps} 步无新反馈`;
  $("mEnable").textContent = m.enabled ? "已使能（正在下发 MIT）" : "未使能";

  $("mError").textContent = m.error || "";

  $("mEnableBtn").disabled = m.enabled;
  $("mDisableBtn").disabled = !m.enabled;

  const isWheel = m.is_wheel;
  $("mInputLabel").textContent = isWheel ? "目标转速（rad/s）" : "目标角度（度）";
  $("mInput").step = isWheel ? "0.1" : "0.5";
  if (!INPUT_INITED) {
    $("mInput").value = isWheel ? m.target.toFixed(2) : m.target_deg.toFixed(1);
    INPUT_INITED = true;
  }
  $("mTip").textContent = isWheel
    ? "轮子是速度控制：输入 rad/s，确定后按该转速转；先点「使能该电机」。"
    : "确定后目标会按每周期 0.02 rad 平滑趋近；先点「使能该电机」，急停随时可停。";
}

/* ---------------- 事件 ---------------- */
async function onEnable() {
  if (CURRENT < 0) return;
  const r = await api("/api/motor", { index: CURRENT, action: "enable" });
  if (!r.ok) alert(r.error || "使能失败");
  tick();
}

async function onDisable() {
  if (CURRENT < 0) return;
  await api("/api/motor", { index: CURRENT, action: "disable" });
  tick();
}

async function onApply() {
  if (CURRENT < 0) return;
  const value = parseFloat($("mInput").value);
  if (Number.isNaN(value)) { alert("请输入数字"); return; }
  const r = await api("/api/motor", { index: CURRENT, action: "jog", value });
  if (!r.ok) alert(r.error || "下发失败");
  tick();
}

async function onScan() {
  $("btnScan").disabled = true;
  await api("/api/scan", {});
  $("btnScan").disabled = false;
  tick();
}

async function onEstop() {
  if (!confirm("确定急停？16 个电机会全部失能。")) return;
  await api("/api/estop", {});
  tick();
}

async function onReset() {
  await api("/api/reset_estop", {});
  await api("/api/remote/reset", {});
  tick();
}

async function onMode(mode) {
  const current = STATE && STATE.mode;
  if (mode === "manual" && current !== "manual") {
    if (!confirm("切到手动控制会立即使能全部 16 个电机、腿到默认姿态。确认机器人已吊架或周围安全？")) return;
  }
  const r = await api("/api/mode", { mode });
  if (!r.ok) alert(r.error || "切换失败");
  tick();
}

function esc(text) {
  return String(text).replace(/[&<>"']/g, c => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[c]));
}

/* ---------------- 绑定 ---------------- */
window.addEventListener("DOMContentLoaded", () => {
  $("btnScan").addEventListener("click", onScan);
  $("btnEstop").addEventListener("click", onEstop);
  $("btnReset").addEventListener("click", onReset);
  $("btnRL").addEventListener("click", () => onMode("rl"));
  $("btnManual").addEventListener("click", () => onMode("manual"));
  $("mClose").addEventListener("click", closeModal);
  $("mEnableBtn").addEventListener("click", onEnable);
  $("mDisableBtn").addEventListener("click", onDisable);
  $("mApply").addEventListener("click", onApply);
  $("mInput").addEventListener("keydown", (e) => { if (e.key === "Enter") onApply(); });
  $("mask").addEventListener("click", (e) => { if (e.target === $("mask")) closeModal(); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeModal(); });

  tick();
  TIMER = setInterval(tick, 500);
});