#pragma once

namespace rocmfpx {

// Embedded zero-dependency Workstation Web Console:
// Live AMD GPU Telemetry + Rolling Sparklines, Streaming Playground, Local Model Vault,
// Hugging Face Hub Downloader, and Drag-and-Drop ROCmFPX .safetensors Quantizer (MIT).
static constexpr const char * ROCMFPX_WEBUI_HTML = R"ROCMFPX_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ROCmFPX Studio — AMD GPU Inference &amp; Quantizer</title>
<style>
:root {
  --bg: #07090e;
  --bg-elev: #0c1018;
  --surface: #111622;
  --surface-2: #161d2c;
  --surface-hover: #1b2436;
  --border: rgba(255, 255, 255, 0.075);
  --border-strong: rgba(255, 255, 255, 0.14);
  --text: #f1f5f9;
  --text-2: #cbd5e1;
  --muted: #7c8ba1;
  --muted-2: #58657a;
  --crimson: #ef4444;
  --ember: #f97316;
  --amber: #f59e0b;
  --emerald: #10b981;
  --cyan: #38bdf8;
  --violet: #a78bfa;
  --radius-sm: 8px;
  --radius: 12px;
  --radius-lg: 16px;
  --shadow: 0 12px 32px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.04);
  --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Oxygen, sans-serif;
  --font-mono: "JetBrains Mono", "Fira Code", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; }
body {
  font-family: var(--font-sans);
  background-color: var(--bg);
  background-image:
    radial-gradient(ellipse 75% 45% at 18% -10%, rgba(239, 68, 68, 0.09), transparent 65%),
    radial-gradient(ellipse 60% 45% at 88% 110%, rgba(56, 189, 248, 0.06), transparent 60%);
  background-attachment: fixed;
  color: var(--text);
  line-height: 1.5;
  -webkit-font-smoothing: antialiased;
  overflow: hidden;
}

.tnum { font-variant-numeric: tabular-nums; }
.mono { font-family: var(--font-mono); font-size: 12.5px; }
.muted { color: var(--muted); font-size: 13px; }
.truncate { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* Custom dark scrollbars */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.2); border-radius: 99px; }
::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.36); }

/* App Shell */
.app-shell {
  display: grid;
  grid-template-columns: 248px 1fr;
  height: 100vh;
  width: 100vw;
}

/* Sidebar */
.sidebar {
  background: rgba(10, 14, 22, 0.92);
  backdrop-filter: blur(16px);
  border-right: 1px solid var(--border);
  display: flex;
  flex-direction: column;
  padding: 18px 14px 14px;
  min-height: 0;
}

.brand {
  display: flex;
  align-items: center;
  gap: 11px;
  padding: 4px 8px 18px;
  border-bottom: 1px solid var(--border);
  margin-bottom: 14px;
}
.brand-mark {
  width: 36px;
  height: 36px;
  border-radius: 10px;
  background: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
  box-shadow: 0 4px 18px rgba(239, 68, 68, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.3);
  display: grid;
  place-items: center;
  flex-shrink: 0;
}
.brand-title { font-weight: 700; font-size: 15.5px; letter-spacing: -0.02em; line-height: 1.15; }
.brand-sub { font-size: 11px; color: var(--muted); letter-spacing: 0.02em; margin-top: 2px; }

.nav-section-label {
  font-size: 10.5px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted-2);
  padding: 6px 10px 6px;
}

.nav-list { display: flex; flex-direction: column; gap: 3px; }
.nav-btn {
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  background: transparent;
  border: 1px solid transparent;
  color: var(--muted);
  padding: 9px 11px;
  border-radius: 9px;
  cursor: pointer;
  font-size: 13.5px;
  font-weight: 500;
  text-align: left;
  transition: all 0.14s ease;
}
.nav-btn svg { width: 17px; height: 17px; opacity: 0.78; flex-shrink: 0; }
.nav-btn:hover { background: rgba(255, 255, 255, 0.04); color: var(--text); }
.nav-btn:hover svg { opacity: 1; }
.nav-btn.active {
  background: linear-gradient(90deg, rgba(239, 68, 68, 0.16), rgba(249, 115, 22, 0.07));
  border-color: rgba(239, 68, 68, 0.32);
  color: #fff;
  font-weight: 600;
}
.nav-btn.active svg { color: #fb7185; opacity: 1; }
.nav-count {
  margin-left: auto;
  font-size: 11px;
  padding: 1px 7px;
  border-radius: 99px;
  background: rgba(255, 255, 255, 0.06);
  color: var(--muted);
}

.sidebar-spacer { flex: 1; }

.sidebar-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 12px;
  display: flex;
  flex-direction: column;
  gap: 10px;
}
.sec-badge {
  display: flex;
  align-items: center;
  gap: 7px;
  font-size: 11.5px;
  font-weight: 600;
  color: #6ee7b7;
  background: rgba(16, 185, 129, 0.1);
  border: 1px solid rgba(16, 185, 129, 0.25);
  border-radius: 8px;
  padding: 6px 9px;
}
.sec-badge.warn {
  color: #fcd34d;
  background: rgba(245, 158, 11, 0.1);
  border-color: rgba(245, 158, 11, 0.28);
}
.sec-badge svg { width: 14px; height: 14px; flex-shrink: 0; }

.pool-head { display: flex; justify-content: space-between; font-size: 11.5px; color: var(--muted); }
.pool-val { color: var(--text); font-weight: 600; }

.copy-api-btn {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 6px;
  width: 100%;
  padding: 7px 10px;
  border-radius: 8px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.03);
  color: var(--text-2);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: all 0.14s ease;
}
.copy-api-btn:hover { background: var(--surface-2); border-color: var(--border-strong); color: #fff; }
.copy-api-btn svg { width: 13px; height: 13px; }

/* Main Column */
.main-col {
  display: flex;
  flex-direction: column;
  min-width: 0;
  min-height: 0;
  height: 100vh;
}

/* Top Bar */
.topbar {
  height: 60px;
  flex-shrink: 0;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 0 26px;
  background: rgba(9, 12, 19, 0.72);
  backdrop-filter: blur(14px);
  border-bottom: 1px solid var(--border);
}
.topbar-left { display: flex; align-items: baseline; gap: 12px; min-width: 0; }
.page-title { font-size: 16px; font-weight: 700; letter-spacing: -0.02em; margin: 0; }
.page-sub { font-size: 12.5px; color: var(--muted); }
.topbar-right { display: flex; align-items: center; gap: 10px; flex-shrink: 0; }

.status-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 12px;
  border-radius: 99px;
  font-size: 12px;
  font-weight: 600;
  background: var(--surface);
  border: 1px solid var(--border);
  color: var(--text-2);
}
.status-pill.live { border-color: rgba(16, 185, 129, 0.3); color: #a7f3d0; }
.status-pill.offline { border-color: rgba(239, 68, 68, 0.35); color: #fca5a5; }
.pulse-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--emerald);
  box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.65);
  animation: pulse 2.2s infinite;
}
.status-pill.offline .pulse-dot { background: var(--crimson); animation: none; }
@keyframes pulse {
  0% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.6); }
  70% { box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }
  100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }
}

/* Workspace Content */
.workspace {
  flex: 1;
  min-height: 0;
  overflow-y: auto;
  padding: 22px 26px 32px;
}
.workspace.chat-mode {
  overflow: hidden;
  padding: 16px 22px 18px;
}

.tab-view { display: none; max-width: 1360px; margin: 0 auto; }
.tab-view.active { display: block; }
#view-chat.active { display: flex; height: 100%; max-width: 1460px; gap: 16px; }

/* Cards & Grids */
.grid { display: grid; gap: 16px; }
.grid-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
.grid-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
.grid-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }

.card {
  background: linear-gradient(180deg, rgba(19, 25, 39, 0.92) 0%, rgba(14, 19, 30, 0.94) 100%);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 18px 20px;
  box-shadow: var(--shadow);
}
.card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 14px;
}
.card-title {
  margin: 0;
  font-size: 14px;
  font-weight: 650;
  letter-spacing: -0.01em;
  display: flex;
  align-items: center;
  gap: 8px;
}
.card-title svg { width: 16px; height: 16px; color: var(--muted); }

/* KPI Tiles */
.kpi-card {
  background: linear-gradient(180deg, rgba(20, 27, 42, 0.9) 0%, rgba(13, 18, 28, 0.95) 100%);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 15px 17px;
  box-shadow: var(--shadow);
  position: relative;
  overflow: hidden;
}
.kpi-card::before {
  content: "";
  position: absolute;
  top: 0; left: 0; right: 0;
  height: 2px;
  background: linear-gradient(90deg, var(--kpi-accent, var(--crimson)), transparent 85%);
  opacity: 0.75;
}
.kpi-label { font-size: 11.5px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }
.kpi-value { font-size: 22px; font-weight: 700; letter-spacing: -0.025em; margin-top: 6px; line-height: 1.15; }
.kpi-sub { font-size: 12px; color: var(--muted); margin-top: 5px; display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }

/* Badges & Pills */
.badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  font-size: 11px;
  font-weight: 600;
  padding: 3px 8px;
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.05);
  border: 1px solid var(--border);
  color: var(--text-2);
  white-space: nowrap;
}
.badge.amd { background: rgba(239, 68, 68, 0.13); border-color: rgba(239, 68, 68, 0.34); color: #fca5a5; }
.badge.st  { background: rgba(16, 185, 129, 0.13); border-color: rgba(16, 185, 129, 0.34); color: #6ee7b7; }
.badge.gg  { background: rgba(56, 189, 248, 0.13); border-color: rgba(56, 189, 248, 0.34); color: #7dd3fc; }
.badge.vio { background: rgba(167, 139, 250, 0.13); border-color: rgba(167, 139, 250, 0.34); color: #c4b5fd; }
.badge.amb { background: rgba(245, 158, 11, 0.13); border-color: rgba(245, 158, 11, 0.34); color: #fcd34d; }

/* GPU Cards with Rings & Sparklines */
.gpu-card {
  display: flex;
  flex-direction: column;
  gap: 14px;
}
.gpu-body {
  display: grid;
  grid-template-columns: auto 1fr;
  gap: 18px;
  align-items: center;
}
.rings-pair { display: flex; gap: 14px; }
.ring-box { display: flex; flex-direction: column; align-items: center; gap: 5px; }
.ring-svg { width: 78px; height: 78px; transform: rotate(-90deg); }
.ring-bg { fill: none; stroke: rgba(255, 255, 255, 0.07); stroke-width: 7; }
.ring-fg { fill: none; stroke-width: 7; stroke-linecap: round; transition: stroke-dashoffset 0.55s cubic-bezier(0.22, 1, 0.36, 1); }
.ring-wrap { position: relative; width: 78px; height: 78px; }
.ring-center {
  position: absolute; inset: 0;
  display: flex; flex-direction: column; align-items: center; justify-content: center;
  line-height: 1.1;
}
.ring-num { font-size: 15px; font-weight: 700; letter-spacing: -0.02em; }
.ring-unit { font-size: 10px; color: var(--muted); }
.ring-lbl { font-size: 11px; color: var(--muted); font-weight: 500; }

.gpu-stats-col { display: flex; flex-direction: column; gap: 10px; min-width: 0; }
.gpu-metrics-row { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; }
.mini-stat {
  background: rgba(7, 10, 16, 0.65);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 8px 10px;
}
.mini-stat .k { font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.05em; }
.mini-stat .v { font-size: 14.5px; font-weight: 700; margin-top: 2px; }

.spark-wrap {
  background: rgba(7, 10, 16, 0.55);
  border: 1px solid var(--border);
  border-radius: 9px;
  padding: 7px 10px 5px;
}
.spark-head { display: flex; justify-content: space-between; font-size: 10.5px; color: var(--muted); margin-bottom: 3px; }
.spark-svg { width: 100%; height: 34px; display: block; }

/* Progress Bars */
.bar-track {
  width: 100%;
  height: 7px;
  background: rgba(255, 255, 255, 0.06);
  border-radius: 99px;
  overflow: hidden;
}
.bar-fill {
  height: 100%;
  width: 0%;
  border-radius: 99px;
  background: linear-gradient(90deg, var(--crimson), var(--ember));
  transition: width 0.35s ease;
}
.bar-fill.cyan { background: linear-gradient(90deg, #0284c7, var(--cyan)); }
.bar-fill.emerald { background: linear-gradient(90deg, #059669, var(--emerald)); }

/* Spec Key-Value Table */
.spec-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 16px; }
.spec-item {
  padding: 8px 10px;
  border-radius: 8px;
  background: rgba(7, 10, 16, 0.48);
  border: 1px solid rgba(255, 255, 255, 0.045);
}
.spec-item.full { grid-column: 1 / -1; }
.spec-item .k { font-size: 11px; color: var(--muted); }
.spec-item .v { font-size: 13px; font-weight: 600; color: var(--text); margin-top: 2px; word-break: break-all; }

/* Buttons & Inputs */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  padding: 8px 14px;
  border-radius: 9px;
  border: 1px solid var(--border-strong);
  background: var(--surface-2);
  color: var(--text);
  font-family: var(--font-sans);
  font-weight: 600;
  font-size: 13px;
  cursor: pointer;
  transition: all 0.14s ease;
  white-space: nowrap;
}
.btn svg { width: 15px; height: 15px; }
.btn:hover:not(:disabled) { background: var(--surface-hover); border-color: rgba(255, 255, 255, 0.22); }
.btn.primary {
  background: linear-gradient(135deg, #ef4444 0%, #f97316 100%);
  border-color: transparent;
  color: #fff;
  box-shadow: 0 4px 16px rgba(239, 68, 68, 0.28);
}
.btn.primary:hover:not(:disabled) { filter: brightness(1.08); box-shadow: 0 6px 22px rgba(239, 68, 68, 0.38); }
.btn.danger { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.42); color: #fca5a5; }
.btn.danger:hover:not(:disabled) { background: rgba(239, 68, 68, 0.24); }
.btn.ghost { background: transparent; border-color: var(--border); color: var(--muted); }
.btn.ghost:hover:not(:disabled) { color: var(--text); background: rgba(255, 255, 255, 0.04); }
.btn.sm { padding: 5px 10px; font-size: 12px; border-radius: 7px; }
.btn:disabled { opacity: 0.45; cursor: not-allowed; }

input[type=text], input[type=password], select, textarea {
  width: 100%;
  background: rgba(7, 10, 16, 0.8);
  color: var(--text);
  border: 1px solid var(--border-strong);
  border-radius: 9px;
  padding: 9px 12px;
  font-family: var(--font-sans);
  font-size: 13.5px;
  outline: none;
  transition: border-color 0.15s, box-shadow 0.15s;
}
input:focus, select:focus, textarea:focus {
  border-color: rgba(249, 115, 22, 0.7);
  box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.13);
}
input[type=range] { width: 100%; accent-color: var(--ember); cursor: pointer; }

/* Tables */
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--border); }
th {
  color: var(--muted);
  font-weight: 600;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  background: rgba(7, 10, 16, 0.45);
}
tbody tr { transition: background 0.12s; }
tbody tr:hover { background: rgba(255, 255, 255, 0.025); }
tbody tr:last-child td { border-bottom: none; }

/* Chat Playground */
.chat-main {
  flex: 1;
  min-width: 0;
  display: flex;
  flex-direction: column;
  background: linear-gradient(180deg, rgba(16, 21, 33, 0.9) 0%, rgba(11, 15, 24, 0.94) 100%);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  box-shadow: var(--shadow);
  overflow: hidden;
}
.chat-stream {
  flex: 1;
  overflow-y: auto;
  padding: 20px 24px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.chat-empty {
  margin: auto;
  text-align: center;
  max-width: 560px;
  padding: 24px;
}
.chat-empty h2 { margin: 0 0 8px; font-size: 20px; letter-spacing: -0.02em; }
.starter-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 10px;
  margin-top: 18px;
}
.starter-chip {
  text-align: left;
  padding: 12px 14px;
  border-radius: 11px;
  background: rgba(255, 255, 255, 0.03);
  border: 1px solid var(--border);
  color: var(--text-2);
  font-size: 12.5px;
  line-height: 1.4;
  cursor: pointer;
  transition: all 0.14s ease;
}
.starter-chip:hover {
  background: rgba(239, 68, 68, 0.08);
  border-color: rgba(239, 68, 68, 0.34);
  color: #fff;
  transform: translateY(-1px);
}
.starter-chip strong { display: block; font-size: 13px; color: #fff; margin-bottom: 3px; }

.msg-row { display: flex; flex-direction: column; gap: 4px; max-width: 86%; }
.msg-row.user { align-self: flex-end; align-items: flex-end; }
.msg-row.asst { align-self: flex-start; align-items: flex-start; width: 100%; max-width: 92%; }
.msg-role { font-size: 11px; font-weight: 600; color: var(--muted); padding: 0 4px; }
.msg-bubble {
  padding: 12px 16px;
  border-radius: 13px;
  font-size: 14px;
  line-height: 1.62;
  word-wrap: break-word;
  max-width: 100%;
}
.msg-row.user .msg-bubble {
  background: linear-gradient(135deg, rgba(239, 68, 68, 0.22), rgba(249, 115, 22, 0.18));
  border: 1px solid rgba(239, 68, 68, 0.36);
  color: #fff;
  white-space: pre-wrap;
}
.msg-row.asst .msg-bubble {
  background: rgba(18, 24, 38, 0.92);
  border: 1px solid var(--border);
  color: var(--text);
  width: 100%;
}
.msg-meta {
  font-size: 11.5px;
  color: var(--muted);
  display: flex;
  gap: 10px;
  padding: 2px 4px;
}

/* Reasoning Accordion */
.think-details {
  margin-bottom: 10px;
  border-radius: 9px;
  background: rgba(167, 139, 250, 0.06);
  border: 1px solid rgba(167, 139, 250, 0.2);
  overflow: hidden;
}
.think-details summary {
  cursor: pointer;
  padding: 7px 11px;
  font-size: 12px;
  font-weight: 600;
  color: #c4b5fd;
  user-select: none;
  list-style: none;
  display: flex;
  align-items: center;
  gap: 7px;
}
.think-details summary::-webkit-details-marker { display: none; }
.think-body {
  padding: 8px 12px 10px;
  border-top: 1px solid rgba(167, 139, 250, 0.14);
  font-family: var(--font-mono);
  font-size: 12px;
  color: #a5b4fc;
  white-space: pre-wrap;
  max-height: 260px;
  overflow-y: auto;
}

/* Markdown & Code Blocks inside Assistant Messages */
.md-body p { margin: 0 0 10px; }
.md-body p:last-child { margin-bottom: 0; }
.md-body ul, .md-body ol { margin: 6px 0 10px 20px; padding: 0; }
.md-body li { margin: 3px 0; }
.md-body h1, .md-body h2, .md-body h3 { margin: 12px 0 6px; font-weight: 700; letter-spacing: -0.015em; }
.md-body h1 { font-size: 17px; }
.md-body h2 { font-size: 15.5px; }
.md-body h3 { font-size: 14px; }
.md-body code {
  font-family: var(--font-mono);
  font-size: 12.5px;
  background: rgba(255, 255, 255, 0.08);
  padding: 1.5px 5px;
  border-radius: 5px;
  color: #fda4af;
}
.code-block {
  margin: 10px 0;
  border-radius: 10px;
  overflow: hidden;
  border: 1px solid rgba(255, 255, 255, 0.09);
  background: #080b12;
}
.code-hdr {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 6px 12px;
  background: rgba(255, 255, 255, 0.04);
  border-bottom: 1px solid rgba(255, 255, 255, 0.06);
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--muted);
}
.code-copy {
  background: transparent;
  border: 1px solid rgba(255, 255, 255, 0.1);
  color: var(--text-2);
  font-size: 11px;
  padding: 2px 8px;
  border-radius: 5px;
  cursor: pointer;
}
.code-copy:hover { background: rgba(255, 255, 255, 0.08); color: #fff; }
.code-block pre {
  margin: 0;
  padding: 12px 14px;
  overflow-x: auto;
  font-family: var(--font-mono);
  font-size: 12.5px;
  line-height: 1.55;
  color: #e2e8f0;
}
.code-block pre code { background: none; padding: 0; color: inherit; }

/* Composer */
.composer-wrap {
  padding: 12px 16px 14px;
  border-top: 1px solid var(--border);
  background: rgba(9, 13, 21, 0.85);
}
.composer-box {
  display: flex;
  align-items: flex-end;
  gap: 10px;
  background: rgba(15, 21, 34, 0.95);
  border: 1px solid var(--border-strong);
  border-radius: 12px;
  padding: 8px 10px 8px 14px;
}
.composer-box:focus-within {
  border-color: rgba(249, 115, 22, 0.65);
  box-shadow: 0 0 0 3px rgba(249, 115, 22, 0.12);
}
.composer-box textarea {
  border: none;
  background: transparent;
  padding: 4px 0;
  resize: none;
  max-height: 140px;
  min-height: 24px;
  line-height: 1.45;
  box-shadow: none !important;
}
.composer-hint { font-size: 11px; color: var(--muted-2); margin-top: 6px; display: flex; justify-content: space-between; }

/* Chat Right Parameters Rail */
.chat-rail {
  width: 280px;
  flex-shrink: 0;
  background: linear-gradient(180deg, rgba(16, 21, 33, 0.9) 0%, rgba(11, 15, 24, 0.94) 100%);
  border: 1px solid var(--border);
  border-radius: var(--radius-lg);
  padding: 16px;
  display: flex;
  flex-direction: column;
  gap: 15px;
  overflow-y: auto;
  box-shadow: var(--shadow);
}
.param-group { display: flex; flex-direction: column; gap: 6px; }
.param-head { display: flex; justify-content: space-between; align-items: center; font-size: 12.5px; font-weight: 600; color: var(--text-2); }

/* Toggle Switch */
.switch { position: relative; display: inline-block; width: 38px; height: 21px; flex-shrink: 0; }
.switch input { opacity: 0; width: 0; height: 0; }
.slider {
  position: absolute; cursor: pointer; inset: 0;
  background: rgba(255, 255, 255, 0.12);
  border-radius: 99px;
  transition: 0.18s;
}
.slider::before {
  content: ""; position: absolute; height: 15px; width: 15px; left: 3px; bottom: 3px;
  background: #fff; border-radius: 50%; transition: 0.18s;
}
.switch input:checked + .slider { background: linear-gradient(135deg, var(--crimson), var(--ember)); }
.switch input:checked + .slider::before { transform: translateX(17px); }

/* Quantizer Studio */
.dropzone {
  border: 1.5px dashed rgba(148, 163, 184, 0.34);
  border-radius: var(--radius-lg);
  padding: 34px 20px;
  text-align: center;
  background: radial-gradient(circle at 50% 0%, rgba(249, 115, 22, 0.06), rgba(10, 14, 22, 0.55) 70%);
  cursor: pointer;
  transition: all 0.18s ease;
}
.dropzone:hover, .dropzone.over {
  border-color: var(--ember);
  background: radial-gradient(circle at 50% 0%, rgba(249, 115, 22, 0.14), rgba(16, 22, 34, 0.72) 70%);
}
.dropzone-icon {
  width: 48px; height: 48px; margin: 0 auto 10px;
  border-radius: 12px;
  background: rgba(249, 115, 22, 0.12);
  border: 1px solid rgba(249, 115, 22, 0.3);
  color: #fb923c;
  display: grid; place-items: center;
}

.fmt-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 10px; margin: 12px 0; }
.fmt-card {
  border: 1px solid var(--border);
  border-radius: 11px;
  padding: 13px 14px;
  cursor: pointer;
  background: rgba(8, 11, 18, 0.72);
  transition: all 0.15s ease;
  position: relative;
}
.fmt-card:hover { border-color: var(--border-strong); background: rgba(20, 27, 42, 0.8); }
.fmt-card.selected {
  border-color: rgba(249, 115, 22, 0.72);
  background: linear-gradient(135deg, rgba(239, 68, 68, 0.13), rgba(249, 115, 22, 0.08));
  box-shadow: 0 0 0 1px rgba(249, 115, 22, 0.28);
}
.fmt-card .title { font-weight: 700; font-size: 13.5px; display: flex; justify-content: space-between; align-items: center; gap: 6px; }
.fmt-card .desc { font-size: 12px; color: var(--muted); margin-top: 5px; line-height: 1.4; }

.prog-box {
  margin-top: 14px;
  padding: 14px 16px;
  border-radius: 12px;
  background: #080b12;
  border: 1px solid var(--border-strong);
  display: none;
}
.prog-box.show { display: block; }
.console-out {
  margin-top: 10px;
  padding: 10px 12px;
  border-radius: 8px;
  background: #05070c;
  border: 1px solid rgba(255, 255, 255, 0.06);
  font-family: var(--font-mono);
  font-size: 12px;
  color: #cbd5e1;
  white-space: pre-wrap;
  word-break: break-all;
}

.row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
.preset-chips { display: flex; gap: 7px; flex-wrap: wrap; margin-bottom: 12px; }
.chip-btn {
  padding: 4px 10px;
  border-radius: 99px;
  border: 1px solid var(--border);
  background: rgba(255, 255, 255, 0.03);
  color: var(--muted);
  font-size: 11.5px;
  cursor: pointer;
  transition: all 0.13s;
}
.chip-btn:hover { color: #fff; border-color: var(--border-strong); background: var(--surface-2); }

/* Toast */
.toast {
  position: fixed;
  bottom: 22px;
  right: 24px;
  padding: 10px 16px;
  border-radius: 10px;
  background: rgba(17, 24, 39, 0.96);
  border: 1px solid rgba(16, 185, 129, 0.45);
  color: #ecfdf5;
  font-size: 13px;
  font-weight: 500;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.5);
  opacity: 0;
  transform: translateY(10px);
  pointer-events: none;
  transition: all 0.2s ease;
  z-index: 100;
}
.toast.show { opacity: 1; transform: translateY(0); }
.toast.err { border-color: rgba(239, 68, 68, 0.55); color: #fee2e2; }

@media (max-width: 1100px) {
  .grid-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .chat-rail { display: none; }
}
@media (max-width: 820px) {
  .app-shell { grid-template-columns: 1fr; }
  .sidebar { display: none; }
  .grid-2, .grid-4 { grid-template-columns: 1fr; }
  .gpu-body { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="app-shell">
  <!-- LEFT SIDEBAR -->
  <aside class="sidebar">
    <div class="brand">
      <div class="brand-mark">
        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#fff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
          <polygon points="12 2 22 8.5 22 15.5 12 22 2 15.5 2 8.5 12 2"/>
          <line x1="12" y1="22" x2="12" y2="15.5"/>
          <polyline points="22 8.5 12 15.5 2 8.5"/>
        </svg>
      </div>
      <div>
        <div class="brand-title">ROCmFPX Studio</div>
        <div class="brand-sub">Native AMD HIP Engine</div>
      </div>
    </div>

    <div class="nav-section-label">Console</div>
    <nav class="nav-list">
      <button class="nav-btn active" data-view="overview">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="9" rx="1.5"/><rect x="14" y="3" width="7" height="5" rx="1.5"/><rect x="14" y="12" width="7" height="9" rx="1.5"/><rect x="3" y="16" width="7" height="5" rx="1.5"/></svg>
        Overview
      </button>
      <button class="nav-btn" data-view="chat">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        Playground
      </button>
      <button class="nav-btn" data-view="models">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/></svg>
        Local Models
        <span id="nav-model-cnt" class="nav-count tnum">—</span>
      </button>
      <button class="nav-btn" data-view="hf">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
        Hugging Face Hub
      </button>
      <button class="nav-btn" data-view="quantize">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg>
        Quantizer Studio
      </button>
    </nav>

    <div class="sidebar-spacer"></div>

    <div class="sidebar-card">
      <div id="sec-badge" class="sec-badge">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>
        <span id="sec-text">LAN &amp; Tailscale Only</span>
      </div>
      <div>
        <div class="pool-head">
          <span>VRAM Pool</span>
          <span id="sb-vram-val" class="pool-val tnum">—</span>
        </div>
        <div class="bar-track" style="margin-top:6px;">
          <div id="sb-vram-bar" class="bar-fill"></div>
        </div>
      </div>
      <button id="btn-copy-api" class="copy-api-btn">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
        Copy OpenAI /v1 URL
      </button>
    </div>
  </aside>

  <!-- MAIN WORKSPACE -->
  <div class="main-col">
    <header class="topbar">
      <div class="topbar-left">
        <h1 id="top-title" class="page-title">System Overview</h1>
        <span id="top-sub" class="page-sub">Real-time AMD Radeon telemetry &amp; speculative inference engine</span>
      </div>
      <div class="topbar-right">
        <span id="hdr-live" class="status-pill live"><span class="pulse-dot"></span><span id="hdr-live-text">Connecting...</span></span>
        <button id="top-cta" class="btn primary sm">Open Playground</button>
      </div>
    </header>

    <main id="workspace" class="workspace">
      <!-- VIEW 1: OVERVIEW -->
      <section id="view-overview" class="tab-view active">
        <div class="grid grid-4" style="margin-bottom:16px;">
          <div class="kpi-card" style="--kpi-accent:#ef4444;">
            <div class="kpi-label">Active Model</div>
            <div id="kpi-model" class="kpi-value truncate">—</div>
            <div id="kpi-model-sub" class="kpi-sub">Loading...</div>
          </div>
          <div class="kpi-card" style="--kpi-accent:#a78bfa;">
            <div class="kpi-label">Speculative Engine</div>
            <div id="kpi-spec" class="kpi-value">—</div>
            <div id="kpi-spec-sub" class="kpi-sub">—</div>
          </div>
          <div class="kpi-card" style="--kpi-accent:#38bdf8;">
            <div class="kpi-label">GPU Memory Pool</div>
            <div id="kpi-vram" class="kpi-value tnum">—</div>
            <div id="kpi-vram-sub" class="kpi-sub tnum">—</div>
          </div>
          <div class="kpi-card" style="--kpi-accent:#10b981;">
            <div class="kpi-label">Latest Throughput</div>
            <div id="kpi-tps" class="kpi-value tnum">Ready</div>
            <div id="kpi-tps-sub" class="kpi-sub">Run a prompt in Playground</div>
          </div>
        </div>

        <div id="gpu-cards" class="grid grid-2" style="margin-bottom:16px;"></div>

        <div class="grid grid-2">
          <div class="card">
            <div class="card-head">
              <h2 class="card-title">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/></svg>
                Engine Configuration
              </h2>
              <span id="active-fmt" class="badge st">ROCmFPX</span>
            </div>
            <div id="model-specs" class="spec-grid"></div>
          </div>

          <div class="card">
            <div class="card-head">
              <h2 class="card-title">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>
                Recent Inference Runs
              </h2>
              <span id="runs-count" class="badge tnum">0 runs</span>
            </div>
            <div id="recent-runs-wrap" style="overflow-x:auto;"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 2: CHAT PLAYGROUND -->
      <section id="view-chat" class="tab-view">
        <div class="chat-main">
          <div id="chat-stream" class="chat-stream">
            <div id="chat-empty" class="chat-empty">
              <h2>ROCmFPX Live Playground</h2>
              <p class="muted">Streaming directly from your local AMD GPU engine over SSE with syntax highlighting and live reasoning disclosure.</p>
              <div class="starter-grid">
                <button class="starter-chip" data-prompt="Write a concise, idiomatic Python quicksort function and state its average and worst-case time complexity.">
                  <strong>Python Quicksort</strong>
                  Test coding accuracy &amp; speculative speed
                </button>
                <button class="starter-chip" data-prompt="Write a minimal C++20 single-producer single-consumer lock-free ring buffer using std::atomic.">
                  <strong>C++20 Lock-Free Ring Buffer</strong>
                  Systems programming generation test
                </button>
                <button class="starter-chip" data-prompt="Compare Gated DeltaNet recurrent attention vs FlashAttention-2 in 4 concise bullet points.">
                  <strong>GDN vs FlashAttention-2</strong>
                  Architecture explanation benchmark
                </button>
                <button class="starter-chip" data-prompt="Explain how speculative decoding with a block-diffusion drafter guarantees lossless output quality.">
                  <strong>Lossless Speculative Decoding</strong>
                  Technical prose &amp; math reasoning
                </button>
              </div>
            </div>
          </div>

          <div class="composer-wrap">
            <div class="composer-box">
              <textarea id="chat-input" rows="1" placeholder="Send a message to the loaded ROCmFPX model..."></textarea>
              <button id="chat-stop" class="btn danger sm" style="display:none;">Stop</button>
              <button id="chat-send" class="btn primary sm">Send</button>
            </div>
            <div class="composer-hint">
              <span>Enter to send · Shift+Enter for new line</span>
              <span id="chat-speed-pill" class="mono tnum">Ready</span>
            </div>
          </div>
        </div>

        <aside class="chat-rail">
          <div class="card-head" style="margin-bottom:2px;">
            <span class="card-title" style="font-size:13px;">Generation Controls</span>
            <button id="chat-clear" class="btn ghost sm">Clear</button>
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Thinking Mode</span>
              <label class="switch">
                <input id="p-think" type="checkbox" checked>
                <span class="slider"></span>
              </label>
            </div>
            <div class="muted" style="font-size:11.5px;">Streams <code>&lt;think&gt;</code> trace in a collapsible reasoning panel.</div>
          </div>

          <div class="param-group">
            <div class="param-head"><span>Reasoning Effort</span></div>
            <select id="p-effort" style="padding:7px 10px; font-size:12.5px;">
              <option value="low">Low (brief, fastest)</option>
              <option value="medium" selected>Medium (balanced)</option>
              <option value="xhigh">High / xhigh (deep)</option>
            </select>
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Temperature</span>
              <span id="p-temp-val" class="mono tnum">0.70</span>
            </div>
            <input id="p-temp" type="range" min="0" max="1.2" step="0.05" value="0.7">
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Presence Penalty</span>
              <span id="p-pres-val" class="mono tnum">1.20</span>
            </div>
            <input id="p-pres" type="range" min="0" max="2.0" step="0.1" value="1.2">
            <div class="muted" style="font-size:11px;">Breaks repetition loops on 2-bit quants (0 = off).</div>
          </div>

          <div class="param-group">
            <div class="param-head">
              <span>Max Tokens</span>
              <span id="p-max-val" class="mono tnum">4096</span>
            </div>
            <input id="p-max" type="range" min="256" max="16384" step="256" value="4096">
          </div>

          <div class="param-group">
            <div class="param-head"><span>System Prompt</span></div>
            <textarea id="p-sys" rows="3" placeholder="Optional system instruction..." style="font-size:12.5px;"></textarea>
          </div>

          <div style="border-top:1px solid var(--border); padding-top:12px;">
            <div class="param-head" style="margin-bottom:8px;">
              <span>Live GPU Telemetry</span>
              <span class="badge amd" style="font-size:10px;">2s poll</span>
            </div>
            <div id="rail-gpus" style="display:flex; flex-direction:column; gap:9px;"></div>
          </div>
        </aside>
      </section>

      <!-- VIEW 3: LOCAL MODELS -->
      <section id="view-models" class="tab-view">
        <div class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Local Model Vault</h2>
              <div id="models-dir-label" class="muted mono" style="margin-top:3px; font-size:12px;">Scanning configured directories...</div>
            </div>
            <div class="row">
              <input id="models-search" type="text" placeholder="Filter models..." style="width:220px; padding:7px 11px;">
              <button id="btn-refresh-models" class="btn sm">Refresh</button>
            </div>
          </div>
          <div style="overflow-x:auto;">
            <table>
              <thead><tr><th>Model File</th><th>Container</th><th>Size</th><th style="text-align:right;">Actions</th></tr></thead>
              <tbody id="models-tbody"><tr><td colspan="4" class="muted">Scanning...</td></tr></tbody>
            </table>
          </div>
        </div>
      </section>

      <!-- VIEW 4: HUGGING FACE HUB -->
      <section id="view-hf" class="tab-view">
        <div class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">Hugging Face Model &amp; Quant Downloader</h2>
              <div class="muted" style="margin-top:3px;">Inspect any repository and stream <code>.safetensors</code> or <code>.gguf</code> weights directly to local storage.</div>
            </div>
          </div>
          <div class="preset-chips">
            <span class="muted" style="font-size:11.5px; align-self:center;">Quick inspect:</span>
            <button class="chip-btn" data-repo="unsloth/Qwen3.8-Flash-Next-GGUF">unsloth/Qwen3.8-Flash-Next-GGUF</button>
            <button class="chip-btn" data-repo="Qwen/Qwen3-30B-A3B">Qwen/Qwen3-30B-A3B</button>
            <button class="chip-btn" data-repo="openbmb/MiniCPM-V-4_5">openbmb/MiniCPM-V-4_5</button>
          </div>
          <div class="row" style="margin-bottom:12px;">
            <input id="hf-repo" type="text" placeholder="org/repository (e.g. unsloth/Qwen3.8-Flash-Next-GGUF)" style="flex:2; min-width:240px;">
            <input id="hf-token" type="password" placeholder="Optional HF token (hf_...)" style="flex:1; min-width:170px;">
            <button id="btn-hf-inspect" class="btn primary">Inspect Repo</button>
          </div>
          <div class="row" style="margin-bottom:14px;">
            <span class="muted" style="white-space:nowrap;">Destination folder:</span>
            <input id="hf-dest" type="text" placeholder="/mnt/storage/models" style="flex:1; min-width:220px;">
          </div>
          <div id="hf-files-wrap" style="overflow-x:auto;"></div>
          <div id="hf-prog" class="prog-box">
            <div class="row" style="justify-content:space-between; margin-bottom:8px;">
              <strong id="hf-prog-title">Downloading...</strong>
              <button id="btn-hf-cancel" class="btn danger sm">Cancel</button>
            </div>
            <div class="bar-track" style="height:9px;"><div id="hf-bar" class="bar-fill cyan"></div></div>
            <div id="hf-prog-meta" class="console-out tnum"></div>
          </div>
        </div>
      </section>

      <!-- VIEW 5: QUANTIZER STUDIO -->
      <section id="view-quantize" class="tab-view">
        <div class="card">
          <div class="card-head">
            <div>
              <h2 class="card-title">ROCmFPX Pre-Swizzle &amp; Quantizer Studio</h2>
              <div class="muted" style="margin-top:3px;">Drop a <code>.safetensors</code> or <code>.gguf</code> file to quantize or repack into AMD Tile-16 pre-swizzled <code>rocmfpx_v1</code> <code>.safetensors</code> (2.6× faster startup, zero speed loss).</div>
            </div>
          </div>

          <div id="dropzone" class="dropzone">
            <div class="dropzone-icon">
              <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
            </div>
            <div style="font-weight:700; font-size:15px;">Drop a <code>.safetensors</code> or <code>.gguf</code> checkpoint here</div>
            <div class="muted" style="margin-top:4px;">or click to browse — streams directly to disk without RAM bloat</div>
            <input id="file-picker" type="file" accept=".safetensors,.gguf" style="display:none;">
          </div>

          <div id="upload-prog" class="prog-box">
            <div class="row" style="justify-content:space-between; margin-bottom:8px;">
              <strong id="upload-title">Uploading...</strong>
              <span id="upload-pct" class="mono tnum">0%</span>
            </div>
            <div class="bar-track" style="height:9px;"><div id="upload-bar" class="bar-fill cyan"></div></div>
          </div>

          <div class="grid grid-2" style="margin-top:18px;">
            <div>
              <label class="muted" style="display:block; margin-bottom:5px; font-weight:600;">Input Model Path (.safetensors, HF dir, or .gguf)</label>
              <input id="q-input" type="text" placeholder="/mnt/storage/.../model.gguf or model.safetensors">
            </div>
            <div>
              <label class="muted" style="display:block; margin-bottom:5px; font-weight:600;">Output Pre-Swizzled .safetensors Path</label>
              <input id="q-output" type="text" placeholder="Auto-generated from input path">
            </div>
          </div>

          <div style="margin-top:18px; font-size:12px; font-weight:600; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted);">Target ROCmFPX Format</div>
          <div class="fmt-grid" id="fmt-grid">
            <div class="fmt-card selected" data-fmt="Q4_T_ROCMFPX">
              <div class="title">Q4_T_ROCMFPX <span class="badge st">4.3 bpw</span></div>
              <div class="desc">Near-lossless 4-bit ROCmTrellis codebook quantization.</div>
            </div>
            <div class="fmt-card" data-fmt="Q4_0_ROCMI4">
              <div class="title">Q4_0_ROCMI4 <span class="badge amd">4.25 bpw</span></div>
              <div class="desc">Maximum decode &amp; WMMA speed native AMD INT4.</div>
            </div>
            <div class="fmt-card" data-fmt="Q3_T_ROCMFPX">
              <div class="title">Q3_T_ROCMFPX <span class="badge vio">3.3 bpw</span></div>
              <div class="desc">Compact 3-bit ROCmTrellis (~25% smaller VRAM).</div>
            </div>
            <div class="fmt-card" data-fmt="Q2_T_ROCMFPX">
              <div class="title">Q2_T_ROCMFPX <span class="badge amb">2.3 bpw</span></div>
              <div class="desc">Ultra-compact 2-bit ROCmTrellis for massive MoEs.</div>
            </div>
            <div class="fmt-card" data-fmt="Q8_0">
              <div class="title">Q8_0 <span class="badge gg">8.5 bpw</span></div>
              <div class="desc">Reference-grade 8-bit quantization for drafters / heads.</div>
            </div>
            <div class="fmt-card" data-fmt="copy">
              <div class="title">Pre-Swizzle Repack <span class="badge st">Lossless</span></div>
              <div class="desc">Zero-loss GGUF &rarr; AMD_TILE16_SWIZ .safetensors (~1.1 GB/s).</div>
            </div>
          </div>

          <div class="row" style="margin:14px 0 18px; gap:22px;">
            <label class="row" style="cursor:pointer; font-size:13px;">
              <span class="switch"><input id="q-preswiz" type="checkbox" checked><span class="slider"></span></span>
              Pre-swizzle on disk (<code>AMD_TILE16_SWIZ</code>)
            </label>
            <label class="row" style="cursor:pointer; font-size:13px;">
              <span class="switch"><input id="q-hadamard" type="checkbox"><span class="slider"></span></span>
              Prism Hadamard-256 rotation (BF16/F16 sources)
            </label>
          </div>

          <div class="row">
            <button id="btn-start-quant" class="btn primary">Start Quantization Job</button>
            <button id="btn-cancel-quant" class="btn danger" style="display:none;">Cancel Job</button>
          </div>

          <div id="q-prog" class="prog-box">
            <div class="row" style="justify-content:space-between; margin-bottom:8px;">
              <strong id="q-prog-title">Quantizing...</strong>
              <span id="q-prog-pct" class="mono tnum">0.0%</span>
            </div>
            <div class="bar-track" style="height:9px;"><div id="q-bar" class="bar-fill"></div></div>
            <div id="q-prog-meta" class="console-out tnum"></div>
          </div>
        </div>
      </section>
    </main>
  </div>
</div>

<div id="toast" class="toast"></div>

<script>
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];

let selectedFmt = 'Q4_T_ROCMFPX';
let activeQuantJob = null;
let activeHfJob = null;
let chatHistory = [];
let chatAbort = null;
let defaultModelDir = '';
let localModelsCache = [];
let latestStatus = null;
const gpuHist = {}; // gpu_id -> { load: [], pwr: [] }

const VIEW_META = {
  overview: ['System Overview', 'Real-time AMD Radeon telemetry & speculative inference engine'],
  chat:     ['Live Playground', 'Streaming SSE chat with collapsible reasoning & hardware telemetry'],
  models:   ['Local Model Vault', 'Browse pre-swizzled .safetensors and .gguf checkpoints on disk'],
  hf:       ['Hugging Face Hub', 'Inspect remote repos and download weights directly to storage'],
  quantize: ['Quantizer Studio', 'Convert or pre-swizzle checkpoints into native AMD_TILE16_SWIZ .safetensors']
};

function toast(msg, isErr = false) {
  const el = $('#toast');
  el.textContent = msg;
  el.className = 'toast show' + (isErr ? ' err' : '');
  clearTimeout(toast._t);
  toast._t = setTimeout(() => el.classList.remove('show'), 2600);
}

function fmtBytes(b) {
  if (!b || b < 0) return '0 B';
  const u = ['B', 'KiB', 'MiB', 'GiB', 'TiB'];
  let i = 0; while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return b.toFixed(i >= 3 ? 2 : 1) + ' ' + u[i];
}
function fmtNum(n) { return Number(n || 0).toLocaleString(); }
function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

async function copyText(txt, label = 'Copied to clipboard') {
  try {
    await navigator.clipboard.writeText(txt);
    toast(label);
  } catch {
    const ta = document.createElement('textarea');
    ta.value = txt; document.body.appendChild(ta); ta.select();
    document.execCommand('copy'); ta.remove();
    toast(label);
  }
}

function switchView(view) {
  $$('.nav-btn').forEach(b => b.classList.toggle('active', b.dataset.view === view));
  $$('.tab-view').forEach(v => v.classList.toggle('active', v.id === 'view-' + view));
  $('#workspace').classList.toggle('chat-mode', view === 'chat');
  const meta = VIEW_META[view] || ['ROCmFPX Studio', ''];
  $('#top-title').textContent = meta[0];
  $('#top-sub').textContent = meta[1];
  $('#top-cta').style.display = (view === 'chat') ? 'none' : 'inline-flex';
  if (view === 'models') refreshModels();
  if (view === 'chat') setTimeout(() => $('#chat-input').focus(), 40);
}

$$('.nav-btn').forEach(btn => btn.addEventListener('click', () => switchView(btn.dataset.view)));
$('#top-cta').addEventListener('click', () => switchView('chat'));
$('#btn-copy-api').addEventListener('click', () => {
  copyText(window.location.origin + '/v1', 'Copied ' + window.location.origin + '/v1');
});

// SVG Radial Ring Helper (r=31, C=194.78)
function renderRing(pct, valueStr, unitStr, label, gradId, c1, c2) {
  const C = 194.78;
  const clamped = Math.max(0, Math.min(100, pct || 0));
  const off = C * (1 - clamped / 100);
  return `<div class="ring-box">
    <div class="ring-wrap">
      <svg class="ring-svg" viewBox="0 0 78 78">
        <defs><linearGradient id="${gradId}" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="${c1}"/><stop offset="100%" stop-color="${c2}"/>
        </linearGradient></defs>
        <circle class="ring-bg" cx="39" cy="39" r="31"/>
        <circle class="ring-fg" cx="39" cy="39" r="31" stroke="url(#${gradId})"
                stroke-dasharray="${C}" stroke-dashoffset="${off.toFixed(2)}"/>
      </svg>
      <div class="ring-center tnum">
        <span class="ring-num">${esc(valueStr)}</span>
        <span class="ring-unit">${esc(unitStr)}</span>
      </div>
    </div>
    <span class="ring-lbl">${esc(label)}</span>
  </div>`;
}

// Rolling Sparkline SVG Helper
function renderSparkline(vals, maxVal, strokeColor, fillId) {
  const w = 240, h = 34;
  const arr = vals.length >= 2 ? vals : [0, vals[0] || 0];
  const step = w / Math.max(1, arr.length - 1);
  const pts = arr.map((v, i) => {
    const x = (i * step).toFixed(1);
    const y = (h - 2 - (Math.max(0, Math.min(maxVal, v)) / maxVal) * (h - 5)).toFixed(1);
    return `${x},${y}`;
  });
  const line = pts.join(' ');
  const area = `0,${h} ${line} ${w},${h}`;
  return `<svg class="spark-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none">
    <defs><linearGradient id="${fillId}" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="${strokeColor}" stop-opacity="0.32"/>
      <stop offset="100%" stop-color="${strokeColor}" stop-opacity="0.0"/>
    </linearGradient></defs>
    <polygon points="${area}" fill="url(#${fillId})"/>
    <polyline points="${line}" fill="none" stroke="${strokeColor}" stroke-width="1.8" stroke-linejoin="round"/>
  </svg>`;
}

// Live Polling (/api/gpus + /api/status)
async function pollStatus() {
  try {
    const [gRes, sRes] = await Promise.all([fetch('/api/gpus'), fetch('/api/status')]);
    const gpusData = await gRes.json();
    const st = await sRes.json();
    latestStatus = st;

    const gpus = gpusData.gpus || [];
    const pill = $('#hdr-live');
    pill.className = 'status-pill live';
    $('#hdr-live-text').textContent = `${st.model_alias || 'Online'} · ${(st.spec_mode || 'none').toUpperCase()}`;

    // Security policy badge
    const isRestricted = st.access_policy !== 'public';
    const sb = $('#sec-badge');
    sb.className = 'sec-badge' + (isRestricted ? '' : ' warn');
    $('#sec-text').textContent = isRestricted ? 'LAN & Tailscale Only' : 'Public Access Enabled';

    if (st.model_dir && !defaultModelDir) {
      defaultModelDir = st.model_dir;
      if (!$('#hf-dest').value) $('#hf-dest').value = defaultModelDir;
    }

    // Aggregate VRAM Pool
    let totMb = 0, usedMb = 0;
    gpus.forEach(g => {
      totMb += g.vram_total_mb || 0;
      usedMb += g.vram_used_mb || 0;
      if (!gpuHist[g.id]) gpuHist[g.id] = { load: [], pwr: [] };
      gpuHist[g.id].load.push(Math.max(0, g.busy_pct || 0));
      gpuHist[g.id].pwr.push(Math.max(0, g.power_w || 0));
      if (gpuHist[g.id].load.length > 48) gpuHist[g.id].load.shift();
      if (gpuHist[g.id].pwr.length > 48) gpuHist[g.id].pwr.shift();
    });
    const poolPct = totMb > 0 ? (100 * usedMb / totMb) : 0;
    $('#sb-vram-val').textContent = `${(usedMb/1024).toFixed(1)} / ${(totMb/1024).toFixed(1)} GiB`;
    $('#sb-vram-bar').style.width = poolPct.toFixed(1) + '%';

    // Top 4 KPI Tiles
    $('#kpi-model').textContent = st.model_name || st.model_alias || 'Loaded';
    const fmtPretty = (st.container_format || 'gguf').replace('rocmfpx_safetensors', 'ROCmFPX SafeTensors').toUpperCase();
    $('#kpi-model-sub').innerHTML = `<span class="badge st">${esc(fmtPretty)}</span><span>${st.n_layer}L · ${st.n_expert || 0}E</span>`;

    const specLbl = (st.spec_mode || 'none').toUpperCase() + (st.draft_mode && st.draft_mode !== 'OFF' ? ' · ' + st.draft_mode : '');
    $('#kpi-spec').textContent = specLbl;
    $('#kpi-spec-sub').textContent = `Ctx ${fmtNum(st.max_seq_len)} · ${st.kv_type || 'F16'} KV`;

    $('#kpi-vram').textContent = `${(usedMb/1024).toFixed(1)} / ${(totMb/1024).toFixed(1)} GiB`;
    $('#kpi-vram-sub').textContent = `${poolPct.toFixed(1)}% utilized · ${((totMb - usedMb)/1024).toFixed(1)} GiB free across ${gpus.length} GPU${gpus.length === 1 ? '' : 's'}`;

    const recs = st.recent_runs || [];
    $('#runs-count').textContent = `${recs.length} run${recs.length === 1 ? '' : 's'}`;
    if (recs.length > 0) {
      const last = recs[recs.length - 1];
      const peak = Math.max(...recs.map(r => r.decode_tok_s || 0));
      $('#kpi-tps').textContent = `${last.decode_tok_s.toFixed(1)} tok/s`;
      $('#kpi-tps-sub').textContent = `Peak ${peak.toFixed(1)} tok/s · PP ${last.prefill_tok_s.toFixed(0)} tok/s`;
    }

    // GPU Hardware Cards
    $('#gpu-cards').innerHTML = gpus.map(g => {
      const vPct = g.vram_total_mb > 0 ? (100 * g.vram_used_mb / g.vram_total_mb) : 0;
      const busy = Math.max(0, g.busy_pct || 0);
      const temp = g.temp_c || 0;
      const tempCol = temp >= 80 ? '#ef4444' : (temp >= 65 ? '#f59e0b' : '#10b981');
      const freeGib = Math.max(0, (g.vram_total_mb - g.vram_used_mb) / 1024);
      const hist = gpuHist[g.id] || { load: [busy], pwr: [g.power_w || 0] };
      return `<div class="card gpu-card">
        <div class="card-head" style="margin-bottom:0;">
          <div style="min-width:0;">
            <div class="card-title">
              <span>GPU ${g.id}</span>
              <span style="color:var(--muted); font-weight:500;">·</span>
              <span class="truncate">${esc(g.name)}</span>
            </div>
          </div>
          <div class="row" style="gap:6px;">
            <span class="badge amd">${esc(g.arch)}${g.is_uma ? ' · UMA' : ''}</span>
            <span class="badge ${busy > 15 ? 'st' : ''}">${busy > 15 ? 'Active' : 'Idle'}</span>
          </div>
        </div>

        <div class="gpu-body">
          <div class="rings-pair">
            ${renderRing(vPct, vPct.toFixed(0) + '%', 'VRAM', `${(g.vram_used_mb/1024).toFixed(1)} GiB`, 'gvr' + g.id, '#ef4444', '#f97316')}
            ${renderRing(busy, busy + '%', 'LOAD', 'Compute', 'gld' + g.id, '#0284c7', '#38bdf8')}
          </div>
          <div class="gpu-stats-col">
            <div class="gpu-metrics-row tnum">
              <div class="mini-stat">
                <div class="k">Temp</div>
                <div class="v" style="color:${tempCol};">${temp > 0 ? temp.toFixed(0) + '°C' : '—'}</div>
              </div>
              <div class="mini-stat">
                <div class="k">Power</div>
                <div class="v">${g.power_w > 0 ? g.power_w.toFixed(0) + ' W' : '—'}</div>
              </div>
              <div class="mini-stat">
                <div class="k">Free VRAM</div>
                <div class="v">${freeGib.toFixed(1)} GiB</div>
              </div>
            </div>
            <div class="spark-wrap">
              <div class="spark-head tnum">
                <span>GPU Load History</span>
                <span>Now ${busy}% · ${(g.power_w || 0).toFixed(0)}W</span>
              </div>
              ${renderSparkline(hist.load, 100, '#38bdf8', 'spf' + g.id)}
            </div>
          </div>
        </div>
      </div>`;
    }).join('');

    // Chat Rail Mini GPU Bars
    $('#rail-gpus').innerHTML = gpus.map(g => {
      const vPct = g.vram_total_mb > 0 ? (100 * g.vram_used_mb / g.vram_total_mb) : 0;
      return `<div>
        <div class="pool-head tnum" style="margin-bottom:4px;">
          <span>GPU ${g.id} · ${g.temp_c > 0 ? g.temp_c.toFixed(0) + '°C' : ''} · ${g.busy_pct >= 0 ? g.busy_pct + '%' : ''}</span>
          <span class="pool-val">${(g.vram_used_mb/1024).toFixed(1)}G</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${vPct.toFixed(1)}%"></div></div>
      </div>`;
    }).join('');

    // Engine Configuration Specs
    $('#active-fmt').textContent = fmtPretty;
    const archDesc = `${st.architecture || '—'} · ${st.n_layer || 0}L · ${st.n_embd || 0}d`;
    const attnDesc = st.n_head ? `${st.n_head} Q / ${st.n_head_kv || 0} KV heads` : '—';
    const moeDesc  = st.n_expert ? `${st.n_expert} total / ${st.n_expert_used || 0} active` : 'Dense';
    const ctxDesc  = `${fmtNum(st.max_seq_len)} / ${fmtNum(st.context_native || st.max_seq_len)} (${st.kv_type || 'F16'} KV)`;
    $('#model-specs').innerHTML = `
      <div class="spec-item"><div class="k">Model Alias</div><div class="v mono">${esc(st.model_alias)}</div></div>
      <div class="spec-item"><div class="k">Architecture</div><div class="v mono">${esc(archDesc)}</div></div>
      <div class="spec-item"><div class="k">Attention / MoE</div><div class="v mono">${esc(attnDesc)} · ${esc(moeDesc)}</div></div>
      <div class="spec-item"><div class="k">Context &amp; KV</div><div class="v mono tnum">${esc(ctxDesc)}</div></div>
      <div class="spec-item"><div class="k">Speculative Decoding</div><div class="v mono">${esc(specLbl)}</div></div>
      <div class="spec-item"><div class="k">Network Access Policy</div><div class="v mono" style="color:${isRestricted ? '#6ee7b7' : '#fcd34d'};">${isRestricted ? 'Localhost + LAN + Tailscale' : 'Public Allowed'}</div></div>
      <div class="spec-item full">
        <div class="k" style="display:flex; justify-content:space-between; align-items:center;">
          <span>Loaded Checkpoint Path</span>
          <button class="code-copy" onclick="copyText('${esc(st.model_path).replace(/'/g,"\\'")}', 'Copied model path')">Copy</button>
        </div>
        <div class="v mono" style="font-size:11.5px; color:var(--text-2); margin-top:4px;">${esc(st.model_path)}</div>
      </div>`;

    // Recent Inference Runs Table
    if (recs.length === 0) {
      $('#recent-runs-wrap').innerHTML = `<div style="padding:26px 12px; text-align:center;">
        <div class="muted" style="margin-bottom:12px;">No completions recorded in this session yet.</div>
        <button class="btn sm primary" onclick="switchView('chat')">Run a Prompt in Playground</button>
      </div>`;
    } else {
      $('#recent-runs-wrap').innerHTML = `<table>
        <thead><tr><th>Prompt (Cached)</th><th>Gen</th><th>Prefill</th><th>Decode</th><th>Finish</th></tr></thead>
        <tbody class="mono tnum">${recs.slice(-7).reverse().map(r => {
          const cPct = r.prompt > 0 ? Math.round(100 * r.cached / r.prompt) : 0;
          return `<tr>
            <td>${r.prompt} <span class="muted">(${r.cached}${cPct > 0 ? ' · ' + cPct + '%' : ''})</span></td>
            <td>${r.gen}</td>
            <td>${r.prefill_tok_s.toFixed(0)} tok/s</td>
            <td><span class="badge st">${r.decode_tok_s.toFixed(1)} tok/s</span></td>
            <td><span class="badge">${esc(r.finish)}</span></td>
          </tr>`;
        }).join('')}</tbody></table>`;
    }
  } catch {
    $('#hdr-live').className = 'status-pill offline';
    $('#hdr-live-text').textContent = 'Disconnected';
  }
}
pollStatus();
setInterval(pollStatus, 2000);

// Local Models Browser
function renderLocalModels(filter = '') {
  const q = filter.trim().toLowerCase();
  const list = q ? localModelsCache.filter(m => m.name.toLowerCase().includes(q) || m.path.toLowerCase().includes(q)) : localModelsCache;
  if (!list.length) {
    $('#models-tbody').innerHTML = '<tr><td colspan="4" class="muted" style="padding:24px; text-align:center;">No matching .safetensors or .gguf checkpoints found.</td></tr>';
    return;
  }
  $('#models-tbody').innerHTML = list.map(m => {
    const isSt = (m.format || '').includes('safetensors');
    const safePath = esc(m.path).replace(/'/g, "\\'");
    return `<tr>
      <td><div style="font-weight:600;">${esc(m.name)}</div><div class="muted mono" style="font-size:11.5px;">${esc(m.path)}</div></td>
      <td><span class="badge ${isSt ? 'st' : 'gg'}">${esc(m.format)}</span></td>
      <td class="mono tnum">${fmtBytes(m.size_bytes)}</td>
      <td style="text-align:right; white-space:nowrap;">
        <button class="btn ghost sm" onclick="copyText('${safePath}', 'Copied path')">Copy</button>
        <button class="btn sm" onclick="sendToQuant('${safePath}')">Quantize / Repack</button>
      </td>
    </tr>`;
  }).join('');
}

async function refreshModels() {
  try {
    const res = await fetch('/api/models/local');
    const data = await res.json();
    localModelsCache = data.models || [];
    $('#nav-model-cnt').textContent = localModelsCache.length;
    $('#models-dir-label').textContent = 'Folders: ' + (data.dirs || []).join(' · ');
    renderLocalModels($('#models-search').value);
  } catch {}
}
refreshModels();
$('#btn-refresh-models').addEventListener('click', refreshModels);
$('#models-search').addEventListener('input', e => renderLocalModels(e.target.value));

window.sendToQuant = function(p) {
  $('#q-input').value = p;
  if (p.toLowerCase().endsWith('.gguf')) {
    $$('.fmt-card').forEach(x => x.classList.toggle('selected', x.dataset.fmt === 'copy'));
    selectedFmt = 'copy';
  }
  autoFillOutput();
  switchView('quantize');
  toast('Loaded path into Quantizer Studio');
};

// Format Picker Cards
$$('.fmt-card').forEach(c => c.addEventListener('click', () => {
  $$('.fmt-card').forEach(x => x.classList.remove('selected'));
  c.classList.add('selected');
  selectedFmt = c.dataset.fmt;
  autoFillOutput();
}));
function autoFillOutput() {
  const inp = $('#q-input').value.trim();
  if (!inp) return;
  const base = inp.replace(/\/+$/, '').replace(/\.(gguf|safetensors)$/i, '');
  const tag = (selectedFmt === 'copy') ? 'preswizzled' : selectedFmt;
  $('#q-output').value = base + '-' + tag + '.safetensors';
}
$('#q-input').addEventListener('input', autoFillOutput);

// Hugging Face Hub
$$('.chip-btn[data-repo]').forEach(b => b.addEventListener('click', () => {
  $('#hf-repo').value = b.dataset.repo;
  $('#btn-hf-inspect').click();
}));

$('#btn-hf-inspect').addEventListener('click', async () => {
  const repo = $('#hf-repo').value.trim();
  if (!repo) { toast('Enter a Hugging Face repo ID first', true); return; }
  $('#hf-files-wrap').innerHTML = '<div class="muted" style="padding:14px 4px;">Querying Hugging Face Hub API...</div>';
  try {
    const res = await fetch('/api/hf/inspect', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ repo_id: repo, token: $('#hf-token').value.trim() })
    });
    const data = await res.json();
    if (!res.ok || data.error) {
      $('#hf-files-wrap').innerHTML = `<div style="color:#fca5a5; padding:10px 4px;">Error: ${esc(data.error || 'Failed to inspect repository')}</div>`;
      return;
    }
    const files = data.files || [];
    if (!files.length) {
      $('#hf-files-wrap').innerHTML = '<div class="muted" style="padding:14px 4px;">No .safetensors or .gguf files found in this repo.</div>';
      return;
    }
    $('#hf-files-wrap').innerHTML = `<table>
      <thead><tr><th>Weight File</th><th>Size</th><th style="text-align:right;">Download</th></tr></thead>
      <tbody>${files.map(f => {
        const isSt = f.filename.toLowerCase().endsWith('.safetensors');
        return `<tr>
          <td><span class="mono">${esc(f.filename)}</span> <span class="badge ${isSt ? 'st' : 'gg'}" style="margin-left:6px;">${isSt ? 'SafeTensors' : 'GGUF'}</span></td>
          <td class="mono tnum">${f.size > 0 ? fmtBytes(f.size) : '—'}</td>
          <td style="text-align:right;"><button class="btn primary sm" onclick="startHfDownload('${esc(repo).replace(/'/g,"\\'")}','${esc(f.filename).replace(/'/g,"\\'")}')">Download</button></td>
        </tr>`;
      }).join('')}</tbody></table>`;
  } catch (e) {
    $('#hf-files-wrap').innerHTML = `<div style="color:#fca5a5;">Network error inspecting repo.</div>`;
  }
});

window.startHfDownload = async function(repo, filename) {
  const dest = $('#hf-dest').value.trim() || defaultModelDir;
  const res = await fetch('/api/hf/download', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ repo_id: repo, filename, dest_dir: dest, token: $('#hf-token').value.trim() })
  });
  const data = await res.json();
  if (!res.ok || !data.job_id) { toast(data.error || 'Download failed to start', true); return; }
  activeHfJob = data.job_id;
  $('#hf-prog').classList.add('show');
  $('#hf-prog-title').textContent = 'Downloading ' + filename;
  $('#hf-bar').className = 'bar-fill cyan';
  $('#hf-bar').style.width = '0%';
  $('#hf-prog-meta').textContent = 'Connecting to Hugging Face Hub...';
  const es = new EventSource('/api/jobs/' + data.job_id + '/stream');
  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    $('#hf-bar').style.width = (j.pct || 0).toFixed(1) + '%';
    $('#hf-prog-meta').textContent =
      `Progress: ${(j.pct||0).toFixed(1)}%  |  ${fmtBytes(j.bytes_done||0)} / ${fmtBytes(j.bytes_total||0)}  |  ${(j.mb_s||0).toFixed(1)} MB/s  |  ${j.status}` +
      (j.output_path ? `\nSaved to: ${j.output_path}` : '') +
      (j.error ? `\nError: ${j.error}` : '');
    if (j.status === 'done' || j.status === 'failed' || j.status === 'cancelled') {
      es.close(); activeHfJob = null;
      if (j.status === 'done') {
        $('#hf-bar').className = 'bar-fill emerald';
        toast('Download complete: ' + filename);
        refreshModels();
      }
    }
  };
};
$('#btn-hf-cancel').addEventListener('click', () => {
  if (activeHfJob) fetch('/api/jobs/' + activeHfJob + '/cancel', { method: 'POST' });
});

// Drag & Drop Upload + Quantizer
const dz = $('#dropzone');
const fp = $('#file-picker');
dz.addEventListener('click', () => fp.click());
dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
dz.addEventListener('dragleave', () => dz.classList.remove('over'));
dz.addEventListener('drop', e => {
  e.preventDefault(); dz.classList.remove('over');
  if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadModelFile(e.dataTransfer.files[0]);
});
fp.addEventListener('change', () => { if (fp.files[0]) uploadModelFile(fp.files[0]); });

function uploadModelFile(file) {
  $('#upload-prog').classList.add('show');
  $('#upload-title').textContent = `Uploading ${file.name} (${fmtBytes(file.size)})`;
  $('#upload-bar').className = 'bar-fill cyan';
  $('#upload-bar').style.width = '0%';
  const xhr = new XMLHttpRequest();
  xhr.open('POST', '/api/upload', true);
  xhr.setRequestHeader('Content-Type', 'application/octet-stream');
  xhr.setRequestHeader('X-Filename', file.name);
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      const p = 100 * e.loaded / e.total;
      $('#upload-bar').style.width = p.toFixed(1) + '%';
      $('#upload-pct').textContent = p.toFixed(1) + '%';
    }
  };
  xhr.onload = () => {
    try {
      const data = JSON.parse(xhr.responseText);
      if (xhr.status === 200 && data.path) {
        $('#upload-title').textContent = 'Uploaded to ' + data.path;
        $('#upload-bar').className = 'bar-fill emerald';
        $('#q-input').value = data.path;
        autoFillOutput();
        toast('Upload complete');
      } else {
        $('#upload-title').textContent = 'Upload failed: ' + (data.error || xhr.statusText);
        toast(data.error || 'Upload failed', true);
      }
    } catch { toast('Upload failed', true); }
  };
  xhr.send(file);
}

$('#btn-start-quant').addEventListener('click', async () => {
  const input_path = $('#q-input').value.trim();
  const output_path = $('#q-output').value.trim();
  if (!input_path || !output_path) { toast('Specify both input and output paths', true); return; }
  const res = await fetch('/api/quantize', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      input_path, output_path,
      quant_type: selectedFmt,
      preswizzle: $('#q-preswiz').checked,
      hadamard: $('#q-hadamard').checked ? 256 : 0
    })
  });
  const data = await res.json();
  if (!res.ok || !data.job_id) { toast(data.error || 'Failed to launch quantizer', true); return; }
  activeQuantJob = data.job_id;
  $('#btn-start-quant').disabled = true;
  $('#btn-cancel-quant').style.display = 'inline-flex';
  $('#q-prog').classList.add('show');
  $('#q-bar').className = 'bar-fill';
  $('#q-bar').style.width = '0%';
  $('#q-prog-title').textContent = `Quantizing → ${selectedFmt}`;
  const es = new EventSource('/api/jobs/' + data.job_id + '/stream');
  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    $('#q-bar').style.width = (j.pct || 0).toFixed(1) + '%';
    $('#q-prog-pct').textContent = (j.pct || 0).toFixed(1) + '%';
    $('#q-prog-meta').textContent =
      `Tensors: ${j.done||0}/${j.total||0}  |  ${fmtBytes(j.bytes_done||0)} / ${fmtBytes(j.bytes_total||0)}  |  ${(j.mb_s||0).toFixed(0)} MB/s\n` +
      `Status : ${j.detail || j.status}` +
      (j.status === 'done' ? `\n\nLaunch : rocmfpx-engine -m "${j.output_path}"` : '') +
      (j.error ? `\nError  : ${j.error}` : '');
    if (j.status === 'done' || j.status === 'failed' || j.status === 'cancelled') {
      es.close(); activeQuantJob = null;
      $('#btn-start-quant').disabled = false;
      $('#btn-cancel-quant').style.display = 'none';
      if (j.status === 'done') {
        $('#q-bar').className = 'bar-fill emerald';
        $('#q-prog-title').textContent = 'Quantization Complete';
        toast('Quantization complete!');
        refreshModels();
      } else {
        $('#q-prog-title').textContent = 'Job ' + j.status;
      }
    }
  };
});
$('#btn-cancel-quant').addEventListener('click', () => {
  if (activeQuantJob) fetch('/api/jobs/' + activeQuantJob + '/cancel', { method: 'POST' });
});

// Safe Lightweight Markdown Renderer (Code blocks w/ Copy + Headings + Inline Code + Bold + Lists)
function renderMarkdown(src) {
  const fences = [];
  let text = String(src || '').replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
    const id = fences.length;
    fences.push({ lang: lang || 'code', code: code.replace(/\n$/, '') });
    return `@@FENCE_${id}@@`;
  });
  // Handle unclosed streaming fence cleanly
  const openIdx = text.indexOf('```');
  if (openIdx >= 0) {
    const tail = text.slice(openIdx + 3);
    const nl = tail.indexOf('\n');
    const lang = nl >= 0 ? tail.slice(0, nl).trim() : 'code';
    const code = nl >= 0 ? tail.slice(nl + 1) : '';
    const id = fences.length;
    fences.push({ lang: lang || 'code', code });
    text = text.slice(0, openIdx) + `@@FENCE_${id}@@`;
  }

  let html = esc(text);
  html = html.replace(/`([^`\n]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/^### (.+)$/gm, '<h3>$1</h3>');
  html = html.replace(/^## (.+)$/gm, '<h2>$1</h2>');
  html = html.replace(/^# (.+)$/gm, '<h1>$1</h1>');
  html = html.replace(/^(?:-|\*) (.+)$/gm, '<li>$1</li>');
  html = html.replace(/(<li>[\s\S]*?<\/li>)(?=\s*(?!<li>))/g, '<ul>$1</ul>');
  html = html.split(/\n{2,}/).map(p => {
    const t = p.trim();
    if (!t || /^<(h[1-3]|ul|li)/.test(t) || /^@@FENCE_\d+@@$/.test(t)) return t;
    return '<p>' + t.replace(/\n/g, '<br>') + '</p>';
  }).join('\n');

  html = html.replace(/@@FENCE_(\d+)@@/g, (_, idx) => {
    const f = fences[Number(idx)];
    const b64 = btoa(unescape(encodeURIComponent(f.code)));
    return `<div class="code-block">
      <div class="code-hdr"><span>${esc(f.lang)}</span><button class="code-copy" onclick="copyB64('${b64}')">Copy</button></div>
      <pre><code>${esc(f.code)}</code></pre>
    </div>`;
  });
  return html;
}
window.copyB64 = function(b64) {
  copyText(decodeURIComponent(escape(atob(b64))), 'Code copied');
};

// Chat Playground Controls
$('#p-temp').addEventListener('input', e => $('#p-temp-val').textContent = Number(e.target.value).toFixed(2));
$('#p-pres').addEventListener('input', e => $('#p-pres-val').textContent = Number(e.target.value).toFixed(2));
$('#p-max').addEventListener('input', e => $('#p-max-val').textContent = e.target.value);
$('#p-think').addEventListener('change', e => { $('#p-effort').disabled = !e.target.checked; });

const chatInput = $('#chat-input');
chatInput.addEventListener('input', () => {
  chatInput.style.height = 'auto';
  chatInput.style.height = Math.min(140, chatInput.scrollHeight) + 'px';
});

$$('.starter-chip').forEach(ch => ch.addEventListener('click', () => {
  chatInput.value = ch.dataset.prompt;
  sendChat();
}));

function appendMsg(role, text) {
  const emp = $('#chat-empty');
  if (emp) emp.style.display = 'none';
  const row = document.createElement('div');
  row.className = 'msg-row ' + role;
  const rLbl = document.createElement('div');
  rLbl.className = 'msg-role';
  rLbl.textContent = role === 'user' ? 'You' : (latestStatus?.model_name || 'ROCmFPX Assistant');
  const bubble = document.createElement('div');
  bubble.className = 'msg-bubble';
  const body = document.createElement('div');
  body.className = role === 'asst' ? 'md-body' : '';
  body.textContent = text;
  bubble.appendChild(body);
  const meta = document.createElement('div');
  meta.className = 'msg-meta mono tnum';
  row.appendChild(rLbl);
  row.appendChild(bubble);
  row.appendChild(meta);
  $('#chat-stream').appendChild(row);
  $('#chat-stream').scrollTop = $('#chat-stream').scrollHeight;
  return { row, bubble, body, meta };
}

$('#chat-clear').addEventListener('click', () => {
  if (chatAbort) chatAbort.abort();
  chatHistory = [];
  $$('#chat-stream .msg-row').forEach(n => n.remove());
  if ($('#chat-empty')) $('#chat-empty').style.display = 'block';
  $('#chat-speed-pill').textContent = 'Ready';
});

$('#chat-stop').addEventListener('click', () => { if (chatAbort) chatAbort.abort(); });

async function sendChat() {
  const txt = chatInput.value.trim();
  if (!txt || chatAbort) return;
  chatInput.value = '';
  chatInput.style.height = 'auto';

  const reqMsgs = [];
  const sys = $('#p-sys').value.trim();
  if (sys) reqMsgs.push({ role: 'system', content: sys });
  chatHistory.push({ role: 'user', content: txt });
  reqMsgs.push(...chatHistory);

  appendMsg('user', txt);
  const el = appendMsg('asst', '');
  el.body.innerHTML = '<span class="muted">Thinking...</span>';

  let thinkDet = null, thinkBody = null, thinkSum = null;
  let fullC = '', fullR = '', tokEst = 0, usageTok = 0, finishReason = '';
  const maxTokReq = Number($('#p-max').value);
  const tempReq   = Number($('#p-temp').value);
  const presReq   = Number($('#p-pres').value);
  const thinkOn   = $('#p-think').checked;
  const effortReq = $('#p-effort').value;
  const t0 = performance.now();
  let tFirst = 0;

  chatAbort = new AbortController();
  $('#chat-send').disabled = true;
  $('#chat-stop').style.display = 'inline-flex';
  $('#chat-speed-pill').textContent = 'Streaming...';

  try {
    const reqBody = {
      model: latestStatus?.model_alias || 'rocmfpx',
      messages: reqMsgs,
      stream: true,
      temperature: tempReq,
      presence_penalty: presReq,
      max_tokens: maxTokReq,
      chat_template_kwargs: {
        enable_thinking: thinkOn,
        reasoning_effort: effortReq
      }
    };
    if (tempReq > 0) {
      reqBody.top_p = thinkOn ? 0.95 : 0.80;
      reqBody.top_k = 20;
    }
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      signal: chatAbort.signal,
      body: JSON.stringify(reqBody)
    });
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const reader = res.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf('\n\n')) >= 0) {
        const chunk = buf.slice(0, idx); buf = buf.slice(idx + 2);
        const line = chunk.split('\n').find(l => l.startsWith('data: '));
        if (!line) continue;
        const payload = line.slice(6).trim();
        if (payload === '[DONE]') continue;
        try {
          const obj = JSON.parse(payload);
          if (obj.usage && obj.usage.completion_tokens) usageTok = Number(obj.usage.completion_tokens);
          const ch0 = obj.choices && obj.choices[0];
          if (ch0 && ch0.finish_reason) finishReason = String(ch0.finish_reason);
          const d = ch0 && ch0.delta;
          if (d) {
            if (!tFirst && (d.content || d.reasoning_content)) tFirst = performance.now();
            if (d.reasoning_content) {
              fullR += d.reasoning_content; tokEst++;
              if (!thinkDet) {
                thinkDet = document.createElement('details');
                thinkDet.className = 'think-details';
                thinkDet.open = true;
                thinkSum = document.createElement('summary');
                thinkSum.textContent = 'Reasoning trace (live)...';
                thinkBody = document.createElement('div');
                thinkBody.className = 'think-body';
                thinkDet.appendChild(thinkSum);
                thinkDet.appendChild(thinkBody);
                el.bubble.insertBefore(thinkDet, el.body);
              }
              thinkBody.textContent = fullR;
              thinkBody.scrollTop = thinkBody.scrollHeight;
            }
            if (d.content) {
              if (thinkDet && thinkDet.open && fullC === '') {
                thinkDet.open = false;
                thinkSum.textContent = 'Reasoning trace (click to expand)';
              }
              fullC += d.content; tokEst++;
              el.body.innerHTML = renderMarkdown(fullC);
            }
            const dtLive = Math.max(0.05, (performance.now() - (tFirst || t0)) / 1000);
            $('#chat-speed-pill').textContent = `${(tokEst / dtLive).toFixed(1)} tok/s · ${tokEst} chunks`;
            $('#chat-stream').scrollTop = $('#chat-stream').scrollHeight;
          }
        } catch {}
      }
    }
    if (!fullC && fullR) {
      if (finishReason === 'length') {
        el.body.innerHTML = `<div style="color:#fcd34d; font-size:12.5px; padding:8px 10px; border-radius:8px; background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.28);"><strong>Reached Max Tokens (${maxTokReq}) during reasoning.</strong> Raise Max Tokens, set Reasoning Effort to Low, or toggle Thinking Mode off.</div>`;
      } else if (finishReason === 'stop') {
        el.body.innerHTML = `<div style="color:#fcd34d; font-size:12.5px; padding:8px 10px; border-radius:8px; background:rgba(245,158,11,0.1); border:1px solid rgba(245,158,11,0.28);"><strong>Early stop token emitted during reasoning.</strong> Pure 2-bit quants can occasionally terminate early inside <code>&lt;think&gt;</code>; try Low effort, Presence Penalty 1.2–1.5, or a hybrid quant (e.g. HYBRID-I4-E8).</div>`;
      } else {
        el.body.innerHTML = '<span class="muted">(Stopped during reasoning)</span>';
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') {
      el.body.innerHTML = `<span style="color:#fca5a5;">Request error: ${esc(e.message)}</span>`;
      toast('Chat request failed', true);
    } else if (!fullC && fullR) {
      el.body.innerHTML = '<span class="muted">(Stopped by user during reasoning)</span>';
    }
  } finally {
    const dtTot = Math.max(0.05, (performance.now() - t0) / 1000);
    const dtGen = Math.max(0.05, (performance.now() - (tFirst || t0)) / 1000);
    const ttft  = tFirst ? ((tFirst - t0) / 1000).toFixed(2) + 's' : '—';
    const nTok  = usageTok > 0 ? usageTok : tokEst;
    const tps   = nTok > 0 ? (nTok / dtGen).toFixed(1) : '0.0';
    if (thinkSum) thinkSum.textContent = 'Reasoning trace (click to expand)';
    el.meta.textContent = `${tps} tok/s · ${nTok} tok · TTFT ${ttft} · ${dtTot.toFixed(2)}s` + (finishReason ? ` · ${finishReason}` : '');
    $('#chat-speed-pill').textContent = `${tps} tok/s`;
    if (fullC) chatHistory.push({ role: 'assistant', content: fullC });
    chatAbort = null;
    $('#chat-send').disabled = false;
    $('#chat-stop').style.display = 'none';
    pollStatus();
  }
}

$('#chat-send').addEventListener('click', sendChat);
chatInput.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
});
</script>
</body>
</html>
)ROCMFPX_UI";

} // namespace rocmfpx
