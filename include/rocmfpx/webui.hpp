#pragma once

namespace rocmfpx {

// Embedded zero-dependency Web Dashboard + Hugging Face Quant Downloader + Drag-and-Drop .safetensors Quantizer (MIT).
static constexpr const char * ROCMFPX_WEBUI_HTML = R"ROCMFPX_UI(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ROCmFPX Engine — AMD Dashboard &amp; Quantizer</title>
<style>
:root {
  --bg: #0b0e14;
  --panel: #131823;
  --panel2: #192030;
  --border: #263044;
  --text: #e6edf7;
  --muted: #8b9bb4;
  --accent: #ef4444;
  --accent2: #f97316;
  --green: #22c55e;
  --blue: #38bdf8;
  --purple: #a78bfa;
  --radius: 12px;
}
* { box-sizing: border-box; }
body {
  margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
  background: var(--bg); color: var(--text); line-height: 1.5;
}
header {
  display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
  padding: 14px 24px; background: var(--panel); border-bottom: 1px solid var(--border);
  position: sticky; top: 0; z-index: 20;
}
.brand { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 18px; }
.logo {
  width: 32px; height: 32px; border-radius: 8px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--accent), var(--accent2)); color: #fff; font-weight: 900; font-size: 15px;
}
.pill {
  font-size: 12px; padding: 3px 10px; border-radius: 999px; background: var(--panel2);
  border: 1px solid var(--border); color: var(--muted); font-weight: 600;
}
.pill.live { color: var(--green); border-color: rgba(34,197,94,0.4); }
.pill.amd  { color: #fca5a5; border-color: rgba(239,68,68,0.4); }
nav { display: flex; gap: 6px; flex-wrap: wrap; }
nav button {
  background: transparent; color: var(--muted); border: 1px solid transparent;
  padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 13px;
  transition: all .15s;
}
nav button:hover { color: var(--text); background: var(--panel2); }
nav button.active {
  color: #fff; background: linear-gradient(135deg, rgba(239,68,68,.25), rgba(249,115,22,.2));
  border-color: rgba(239,68,68,.55);
}
main { max-width: 1240px; margin: 20px auto; padding: 0 20px 40px; }
.tab { display: none; }
.tab.active { display: block; }
.grid { display: grid; gap: 16px; }
.grid-2 { grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); }
.grid-3 { grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
.card {
  background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 18px 20px;
}
.card h2 { margin: 0 0 12px; font-size: 15px; color: var(--text); display: flex; align-items: center; justify-content: space-between; }
.card h3 { margin: 0 0 8px; font-size: 14px; color: var(--muted); font-weight: 600; }
.muted { color: var(--muted); font-size: 13px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px; }
.bar-wrap { width: 100%; height: 10px; background: #0d121c; border-radius: 999px; overflow: hidden; border: 1px solid var(--border); }
.bar-fill { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--accent2)); transition: width .2s ease; }
.bar-fill.blue { background: linear-gradient(90deg, #0284c7, var(--blue)); }
.bar-fill.green { background: linear-gradient(90deg, #16a34a, var(--green)); }
.kv-row { display: flex; justify-content: space-between; padding: 5px 0; border-bottom: 1px solid rgba(38,48,68,.45); font-size: 13px; }
.kv-row:last-child { border-bottom: none; }
input[type=text], input[type=password], select, textarea {
  width: 100%; background: #0d121c; color: var(--text); border: 1px solid var(--border);
  border-radius: 8px; padding: 9px 12px; font-size: 13.5px; outline: none;
}
input:focus, select:focus, textarea:focus { border-color: var(--accent2); }
.btn {
  display: inline-flex; align-items: center; gap: 6px; padding: 9px 16px; border-radius: 8px;
  border: 1px solid var(--border); background: var(--panel2); color: var(--text);
  font-weight: 600; font-size: 13px; cursor: pointer; transition: all .15s;
}
.btn:hover { border-color: #4b5d7e; background: #222c42; }
.btn.primary {
  background: linear-gradient(135deg, var(--accent), var(--accent2));
  border-color: transparent; color: #fff;
}
.btn.primary:hover { filter: brightness(1.08); }
.btn.danger { background: rgba(239,68,68,.15); border-color: rgba(239,68,68,.5); color: #fca5a5; }
.btn:disabled { opacity: .45; cursor: not-allowed; }
.row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 9px 10px; border-bottom: 1px solid rgba(38,48,68,.6); }
th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }
.badge {
  display: inline-block; font-size: 11px; padding: 2px 8px; border-radius: 6px; font-weight: 700;
  background: var(--panel2); border: 1px solid var(--border); color: var(--text);
}
.badge.st { background: rgba(34,197,94,.14); border-color: rgba(34,197,94,.45); color: #86efac; }
.badge.gg { background: rgba(56,189,248,.14); border-color: rgba(56,189,248,.45); color: #7dd3fc; }
.dropzone {
  border: 2px dashed #3b4b6b; border-radius: var(--radius); padding: 34px 20px; text-align: center;
  background: rgba(25,32,48,.5); cursor: pointer; transition: all .15s;
}
.dropzone.over { border-color: var(--accent2); background: rgba(249,115,22,.1); }
.fmt-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin: 12px 0; }
.fmt-card {
  border: 1px solid var(--border); border-radius: 10px; padding: 12px; cursor: pointer;
  background: #0e131e; transition: all .15s;
}
.fmt-card:hover { border-color: #4b5d7e; }
.fmt-card.selected { border-color: var(--accent2); background: rgba(249,115,22,.12); }
.fmt-card .title { font-weight: 700; font-size: 13.5px; }
.fmt-card .desc { font-size: 12px; color: var(--muted); margin-top: 3px; }
.chat-box {
  height: 320px; overflow-y: auto; background: #0d121c; border: 1px solid var(--border);
  border-radius: 10px; padding: 14px; display: flex; flex-direction: column; gap: 10px; margin-bottom: 10px;
}
.msg { padding: 10px 13px; border-radius: 10px; max-width: 88%; white-space: pre-wrap; font-size: 13.5px; }
.msg.user { align-self: flex-end; background: rgba(239,68,68,.2); border: 1px solid rgba(239,68,68,.4); }
.msg.asst { align-self: flex-start; background: var(--panel2); border: 1px solid var(--border); }
.think { font-size: 12px; color: var(--muted); border-left: 2px solid var(--purple); padding-left: 8px; margin-bottom: 6px; }
.prog-box {
  margin-top: 14px; padding: 14px; border-radius: 10px; background: #0d121c; border: 1px solid var(--border);
  display: none;
}
.prog-box.show { display: block; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <div class="logo">RX</div>
    <span>ROCmFPX Engine</span>
    <span class="pill amd">AMD RDNA2 · RDNA3 · Strix/Halo/Gorgon · RDNA4</span>
    <span id="hdr-live" class="pill live">● Live</span>
  </div>
  <nav>
    <button class="active" data-tab="dashboard">Dashboard &amp; Chat</button>
    <button data-tab="models">Local Models</button>
    <button data-tab="hf">Hugging Face Download</button>
    <button data-tab="quantize">Drag &amp; Drop Quantizer</button>
  </nav>
</header>

<main>
  <!-- TAB 1: DASHBOARD & CHAT -->
  <section id="tab-dashboard" class="tab active">
    <div id="gpu-cards" class="grid grid-2" style="margin-bottom:16px;"></div>
    <div class="grid grid-2">
      <div class="card">
        <h2>Active Model &amp; Engine <span id="active-fmt" class="badge st">Loaded</span></h2>
        <div id="model-info" class="muted">Loading engine status...</div>
        <h3 style="margin-top:16px;">Recent Completions</h3>
        <div id="recent-runs" class="muted">No requests yet.</div>
      </div>
      <div class="card">
        <h2>Live Chat Playground <span id="chat-speed" class="pill">Ready</span></h2>
        <div id="chat-log" class="chat-box"></div>
        <div class="row">
          <input id="chat-input" type="text" placeholder="Ask the loaded AMD ROCmFPX model anything..." style="flex:1;">
          <button id="chat-send" class="btn primary">Send</button>
          <button id="chat-clear" class="btn">Clear</button>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2: LOCAL MODELS -->
  <section id="tab-models" class="tab">
    <div class="card">
      <h2>
        <span>Local Models (.safetensors &amp; .gguf)</span>
        <button id="btn-refresh-models" class="btn">Refresh</button>
      </h2>
      <p class="muted" id="models-dir-label" style="margin-top:0;"></p>
      <div style="overflow-x:auto;">
        <table>
          <thead><tr><th>Model File</th><th>Format</th><th>Size</th><th>Action</th></tr></thead>
          <tbody id="models-tbody"><tr><td colspan="4" class="muted">Scanning...</td></tr></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3: HUGGING FACE DOWNLOADER -->
  <section id="tab-hf" class="tab">
    <div class="card">
      <h2>Hugging Face Quant &amp; Model Downloader</h2>
      <p class="muted" style="margin-top:0;">Paste any Hugging Face repo ID to browse `.safetensors` and `.gguf` files and download them straight to your local model folder with a live progress bar.</p>
      <div class="row" style="margin-bottom:12px;">
        <input id="hf-repo" type="text" placeholder="e.g. openbmb/MiniCPM-V-4_5 or Qwen/Qwen3-30B-A3B" style="flex:2; min-width:240px;">
        <input id="hf-token" type="password" placeholder="Optional HF token (hf_...)" style="flex:1; min-width:160px;">
        <button id="btn-hf-inspect" class="btn primary">Inspect Repo</button>
      </div>
      <div class="row" style="margin-bottom:12px;">
        <label class="muted">Save into folder:</label>
        <input id="hf-dest" type="text" placeholder="/mnt/storage/models" style="flex:1; min-width:220px;">
      </div>
      <div id="hf-files-wrap" style="overflow-x:auto;"></div>
      <div id="hf-prog" class="prog-box">
        <div class="row" style="justify-content:space-between; margin-bottom:6px;">
          <strong id="hf-prog-title">Downloading...</strong>
          <button id="btn-hf-cancel" class="btn danger" style="padding:4px 10px;">Cancel</button>
        </div>
        <div class="bar-wrap"><div id="hf-bar" class="bar-fill blue"></div></div>
        <div id="hf-prog-meta" class="muted mono" style="margin-top:6px;"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4: DRAG & DROP QUANTIZER -->
  <section id="tab-quantize" class="tab">
    <div class="card">
      <h2>Drag &amp; Drop .safetensors / .gguf Quantizer</h2>
      <p class="muted" style="margin-top:0;">Drop a `.safetensors` or `.gguf` file below (or pick any local model path) to quantize or pre-swizzle into our native AMD `AMD_TILE16_SWIZ` `.safetensors` format for instant loading and full ROCmFPX speed.</p>

      <div id="dropzone" class="dropzone">
        <div style="font-size:28px; margin-bottom:6px;">⬇</div>
        <div style="font-weight:700;">Drag &amp; drop a <code>.safetensors</code> or <code>.gguf</code> file here</div>
        <div class="muted" style="margin-top:4px;">or click to choose a file from your computer (streams directly to disk)</div>
        <input id="file-picker" type="file" accept=".safetensors,.gguf" style="display:none;">
      </div>

      <div id="upload-prog" class="prog-box">
        <div class="row" style="justify-content:space-between; margin-bottom:6px;">
          <strong id="upload-title">Uploading...</strong>
          <span id="upload-pct" class="mono">0%</span>
        </div>
        <div class="bar-wrap"><div id="upload-bar" class="bar-fill blue"></div></div>
      </div>

      <div class="grid grid-2" style="margin-top:16px;">
        <div>
          <label class="muted">Input Model Path (.safetensors, HF folder, or .gguf)</label>
          <input id="q-input" type="text" placeholder="/mnt/storage/.../model.safetensors or model.gguf" style="margin-top:4px;">
        </div>
        <div>
          <label class="muted">Output Pre-Swizzled .safetensors Path</label>
          <input id="q-output" type="text" placeholder="Auto-filled from input path" style="margin-top:4px;">
        </div>
      </div>

      <h3 style="margin-top:16px;">Choose Output Format</h3>
      <div class="fmt-grid" id="fmt-grid">
        <div class="fmt-card selected" data-fmt="Q4_T_ROCMFPX">
          <div class="title">Q4_T_ROCMFPX</div>
          <div class="desc">Best quality · 4-bit ROCmTrellis (near-lossless)</div>
        </div>
        <div class="fmt-card" data-fmt="Q4_0_ROCMI4">
          <div class="title">Q4_0_ROCMI4</div>
          <div class="desc">Fastest decode · Native AMD 4-bit INT4</div>
        </div>
        <div class="fmt-card" data-fmt="Q3_T_ROCMFPX">
          <div class="title">Q3_T_ROCMFPX</div>
          <div class="desc">Compact · 3-bit ROCmTrellis (~25% smaller)</div>
        </div>
        <div class="fmt-card" data-fmt="Q2_T_ROCMFPX">
          <div class="title">Q2_T_ROCMFPX</div>
          <div class="desc">Ultra-compact · 2-bit ROCmTrellis</div>
        </div>
        <div class="fmt-card" data-fmt="copy">
          <div class="title">Pre-Swizzle Repack</div>
          <div class="desc">Zero-loss GGUF → SafeTensors (5–10× faster load)</div>
        </div>
      </div>

      <div class="row" style="margin:12px 0 16px;">
        <label class="row" style="cursor:pointer;"><input id="q-preswiz" type="checkbox" checked> Pre-swizzle weights on disk (<code>AMD_TILE16_SWIZ</code>)</label>
        <label class="row" style="cursor:pointer;"><input id="q-hadamard" type="checkbox"> Prism Hadamard-256 rotation (for BF16/F16 quantization)</label>
      </div>

      <div class="row">
        <button id="btn-start-quant" class="btn primary">Start Quantizing</button>
        <button id="btn-cancel-quant" class="btn danger" style="display:none;">Cancel Job</button>
      </div>

      <div id="q-prog" class="prog-box">
        <div class="row" style="justify-content:space-between; margin-bottom:6px;">
          <strong id="q-prog-title">Quantizing...</strong>
          <span id="q-prog-pct" class="mono">0.0%</span>
        </div>
        <div class="bar-wrap"><div id="q-bar" class="bar-fill"></div></div>
        <div id="q-prog-meta" class="muted mono" style="margin-top:6px;"></div>
      </div>
    </div>
  </section>
</main>

<script>
const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
let selectedFmt = 'Q4_T_ROCMFPX';
let activeQuantJob = null;
let activeHfJob = null;
let chatHistory = [];
let defaultModelDir = '';

function fmtBytes(b) {
  if (!b || b < 0) return '0 B';
  const u = ['B','KiB','MiB','GiB','TiB'];
  let i = 0; while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return b.toFixed(i >= 3 ? 2 : 1) + ' ' + u[i];
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
}

// Tabs
$$('nav button').forEach(btn => btn.addEventListener('click', () => {
  $$('nav button').forEach(b => b.classList.remove('active'));
  $$('.tab').forEach(t => t.classList.remove('active'));
  btn.classList.add('active');
  $('#tab-' + btn.dataset.tab).classList.add('active');
  if (btn.dataset.tab === 'models') refreshModels();
}));

// Format picker cards
$$('.fmt-card').forEach(c => c.addEventListener('click', () => {
  $$('.fmt-card').forEach(x => x.classList.remove('selected'));
  c.classList.add('selected');
  selectedFmt = c.dataset.fmt;
  autoFillOutput();
}));

function autoFillOutput() {
  const inp = $('#q-input').value.trim();
  if (!inp) return;
  let base = inp.replace(/\/+$/, '').replace(/\.(gguf|safetensors)$/i, '');
  const tag = (selectedFmt === 'copy') ? 'preswizzled' : selectedFmt;
  $('#q-output').value = base + '-' + tag + '.safetensors';
}
$('#q-input').addEventListener('input', autoFillOutput);

// Live GPU + Status Polling
async function pollStatus() {
  try {
    const [gRes, sRes] = await Promise.all([fetch('/api/gpus'), fetch('/api/status')]);
    const gpus = await gRes.json();
    const st = await sRes.json();
    $('#hdr-live').textContent = '● Live · ' + (st.model_alias || 'Ready');
    if (st.model_dir && !defaultModelDir) {
      defaultModelDir = st.model_dir;
      if (!$('#hf-dest').value) $('#hf-dest').value = defaultModelDir;
    }

    // Render GPU cards
    $('#gpu-cards').innerHTML = (gpus.gpus || []).map(g => {
      const pct = g.vram_total_mb > 0 ? Math.min(100, 100 * g.vram_used_mb / g.vram_total_mb) : 0;
      return `<div class="card">
        <h2>
          <span>GPU ${g.id} · ${esc(g.name)}</span>
          <span class="pill amd">${esc(g.arch)}${g.is_uma ? ' · UMA' : ''}</span>
        </h2>
        <div class="kv-row"><span>VRAM</span><span class="mono">${(g.vram_used_mb/1024).toFixed(2)} / ${(g.vram_total_mb/1024).toFixed(2)} GiB (${pct.toFixed(1)}%)</span></div>
        <div class="bar-wrap" style="margin:6px 0 10px;"><div class="bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
        <div class="row muted mono">
          ${g.temp_c > 0 ? `<span>Temp: ${g.temp_c.toFixed(0)}°C</span>` : ''}
          ${g.power_w > 0 ? `<span>Power: ${g.power_w.toFixed(1)} W</span>` : ''}
          ${g.busy_pct >= 0 ? `<span>GPU Load: ${g.busy_pct}%</span>` : ''}
        </div>
      </div>`;
    }).join('');

    // Render Model Info
    $('#active-fmt').textContent = (st.container_format || 'gguf').toUpperCase();
    $('#model-info').innerHTML = `
      <div class="kv-row"><span>Model</span><span class="mono">${esc(st.model_name || st.model_alias)}</span></div>
      <div class="kv-row"><span>Architecture</span><span class="mono">${esc(st.architecture)} (${st.n_layer}L · ${st.n_embd}d · ${st.n_expert || 0}E)</span></div>
      <div class="kv-row"><span>Context Window</span><span class="mono">${st.max_seq_len} tokens (KV: ${esc(st.kv_type)})</span></div>
      <div class="kv-row"><span>Speculative Mode</span><span class="mono">${esc(st.spec_mode)}</span></div>
      <div class="kv-row"><span>Weights Path</span><span class="mono" style="word-break:break-all;">${esc(st.model_path)}</span></div>`;

    const recs = st.recent_runs || [];
    if (recs.length === 0) {
      $('#recent-runs').innerHTML = '<div class="muted">No completions recorded yet.</div>';
    } else {
      $('#recent-runs').innerHTML = recs.slice(-5).reverse().map(r =>
        `<div class="kv-row mono"><span>prompt ${r.prompt} (cached ${r.cached}) → gen ${r.gen}</span><span>PP ${r.prefill_tok_s.toFixed(0)} · TG ${r.decode_tok_s.toFixed(1)} tok/s</span></div>`
      ).join('');
    }
  } catch (e) {
    $('#hdr-live').textContent = '● Offline';
  }
}
pollStatus();
setInterval(pollStatus, 2500);

// Local Models Browser
async function refreshModels() {
  const res = await fetch('/api/models/local');
  const data = await res.json();
  $('#models-dir-label').textContent = 'Scanning: ' + (data.dirs || []).join(', ');
  const list = data.models || [];
  if (!list.length) {
    $('#models-tbody').innerHTML = '<tr><td colspan="4" class="muted">No .safetensors or .gguf models found in configured model folders.</td></tr>';
    return;
  }
  $('#models-tbody').innerHTML = list.map(m => {
    const isSt = m.format.includes('safetensors');
    return `<tr>
      <td><div style="font-weight:600;">${esc(m.name)}</div><div class="muted mono">${esc(m.path)}</div></td>
      <td><span class="badge ${isSt ? 'st' : 'gg'}">${esc(m.format)}</span></td>
      <td class="mono">${fmtBytes(m.size_bytes)}</td>
      <td><button class="btn" onclick="sendToQuant('${esc(m.path).replace(/'/g,"\\'")}')">Quantize / Repack</button></td>
    </tr>`;
  }).join('');
}
window.sendToQuant = function(p) {
  $('#q-input').value = p;
  if (p.toLowerCase().endsWith('.gguf')) {
    $$('.fmt-card').forEach(x => x.classList.toggle('selected', x.dataset.fmt === 'copy'));
    selectedFmt = 'copy';
  }
  autoFillOutput();
  $$('nav button').forEach(b => b.classList.toggle('active', b.dataset.tab === 'quantize'));
  $$('.tab').forEach(t => t.classList.toggle('active', t.id === 'tab-quantize'));
};
$('#btn-refresh-models').addEventListener('click', refreshModels);

// Hugging Face Inspector + Downloader
$('#btn-hf-inspect').addEventListener('click', async () => {
  const repo = $('#hf-repo').value.trim();
  if (!repo) return;
  $('#hf-files-wrap').innerHTML = '<div class="muted">Fetching repository files from Hugging Face...</div>';
  const res = await fetch('/api/hf/inspect', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ repo_id: repo, token: $('#hf-token').value.trim() })
  });
  const data = await res.json();
  if (!res.ok || data.error) {
    $('#hf-files-wrap').innerHTML = `<div style="color:#fca5a5;">Error: ${esc(data.error || 'Failed to inspect repo')}</div>`;
    return;
  }
  const files = data.files || [];
  if (!files.length) {
    $('#hf-files-wrap').innerHTML = '<div class="muted">No .safetensors or .gguf files found in this repo.</div>';
    return;
  }
  $('#hf-files-wrap').innerHTML = `<table>
    <thead><tr><th>File</th><th>Size</th><th>Action</th></tr></thead>
    <tbody>${files.map(f => `<tr>
      <td class="mono">${esc(f.filename)}</td>
      <td class="mono">${f.size > 0 ? fmtBytes(f.size) : '—'}</td>
      <td><button class="btn primary" style="padding:5px 12px;" onclick="startHfDownload('${esc(repo).replace(/'/g,"\\'")}','${esc(f.filename).replace(/'/g,"\\'")}')">Download</button></td>
    </tr>`).join('')}</tbody></table>`;
});

window.startHfDownload = async function(repo, filename) {
  const dest = $('#hf-dest').value.trim() || defaultModelDir;
  const res = await fetch('/api/hf/download', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ repo_id: repo, filename, dest_dir: dest, token: $('#hf-token').value.trim() })
  });
  const data = await res.json();
  if (!res.ok || !data.job_id) { alert(data.error || 'Download failed to start'); return; }
  activeHfJob = data.job_id;
  $('#hf-prog').classList.add('show');
  $('#hf-prog-title').textContent = 'Downloading ' + filename;
  $('#hf-bar').style.width = '0%';
  $('#hf-prog-meta').textContent = 'Starting...';
  const es = new EventSource('/api/jobs/' + data.job_id + '/stream');
  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    $('#hf-bar').style.width = (j.pct || 0).toFixed(1) + '%';
    $('#hf-prog-meta').textContent = `${(j.pct||0).toFixed(1)}% · ${fmtBytes(j.bytes_done||0)} / ${fmtBytes(j.bytes_total||0)} · ${(j.mb_s||0).toFixed(1)} MB/s · ${j.status}${j.output_path ? ' → ' + j.output_path : ''}${j.error ? ' · ' + j.error : ''}`;
    if (j.status === 'done' || j.status === 'failed' || j.status === 'cancelled') {
      es.close(); activeHfJob = null;
      if (j.status === 'done') $('#hf-bar').className = 'bar-fill green';
    }
  };
};
$('#btn-hf-cancel').addEventListener('click', () => {
  if (activeHfJob) fetch('/api/jobs/' + activeHfJob + '/cancel', { method: 'POST' });
});

// Drag & Drop Streaming Upload + Quantizer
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
  $('#upload-title').textContent = 'Uploading ' + file.name + ' (' + fmtBytes(file.size) + ')';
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
        $('#upload-title').textContent = 'Uploaded → ' + data.path;
        $('#upload-bar').className = 'bar-fill green';
        $('#q-input').value = data.path;
        autoFillOutput();
      } else {
        $('#upload-title').textContent = 'Upload error: ' + (data.error || xhr.statusText);
      }
    } catch { $('#upload-title').textContent = 'Upload failed'; }
  };
  xhr.send(file);
}

$('#btn-start-quant').addEventListener('click', async () => {
  const input_path = $('#q-input').value.trim();
  const output_path = $('#q-output').value.trim();
  if (!input_path || !output_path) { alert('Please select or enter an input and output path.'); return; }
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
  if (!res.ok || !data.job_id) { alert(data.error || 'Failed to launch quantizer'); return; }
  activeQuantJob = data.job_id;
  $('#btn-start-quant').disabled = true;
  $('#btn-cancel-quant').style.display = 'inline-flex';
  $('#q-prog').classList.add('show');
  $('#q-bar').className = 'bar-fill';
  $('#q-bar').style.width = '0%';
  $('#q-prog-title').textContent = 'Quantizing → ' + selectedFmt;
  const es = new EventSource('/api/jobs/' + data.job_id + '/stream');
  es.onmessage = (ev) => {
    const j = JSON.parse(ev.data);
    $('#q-bar').style.width = (j.pct || 0).toFixed(1) + '%';
    $('#q-prog-pct').textContent = (j.pct || 0).toFixed(1) + '%';
    $('#q-prog-meta').textContent =
      `[${j.done||0}/${j.total||0}] ${fmtBytes(j.bytes_done||0)} / ${fmtBytes(j.bytes_total||0)} · ${(j.mb_s||0).toFixed(0)} MB/s · ${j.detail||''}` +
      (j.status === 'done' ? `\nREADY: rocmfpx-engine -m "${j.output_path}"` : '') +
      (j.error ? `\nERROR: ${j.error}` : '');
    if (j.status === 'done' || j.status === 'failed' || j.status === 'cancelled') {
      es.close(); activeQuantJob = null;
      $('#btn-start-quant').disabled = false;
      $('#btn-cancel-quant').style.display = 'none';
      if (j.status === 'done') {
        $('#q-bar').className = 'bar-fill green';
        $('#q-prog-title').textContent = 'Quantization Complete!';
      } else {
        $('#q-prog-title').textContent = 'Job ' + j.status;
      }
    }
  };
});
$('#btn-cancel-quant').addEventListener('click', () => {
  if (activeQuantJob) fetch('/api/jobs/' + activeQuantJob + '/cancel', { method: 'POST' });
});

// Live Chat Playground
function appendMsg(role, text, think) {
  const div = document.createElement('div');
  div.className = 'msg ' + role;
  if (think) {
    const th = document.createElement('div'); th.className = 'think'; th.textContent = think; div.appendChild(th);
  }
  const body = document.createElement('div'); body.textContent = text; div.appendChild(body);
  $('#chat-log').appendChild(div);
  $('#chat-log').scrollTop = $('#chat-log').scrollHeight;
  return { div, body };
}
$('#chat-clear').addEventListener('click', () => { chatHistory = []; $('#chat-log').innerHTML = ''; });
async function sendChat() {
  const txt = $('#chat-input').value.trim();
  if (!txt) return;
  $('#chat-input').value = '';
  chatHistory.push({ role: 'user', content: txt });
  appendMsg('user', txt);
  const el = appendMsg('asst', '');
  let thinkEl = null, fullC = '', fullR = '';
  const t0 = performance.now(); let tokEst = 0;
  $('#chat-speed').textContent = 'Generating...';
  const res = await fetch('/v1/chat/completions', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ messages: chatHistory, stream: true, max_tokens: 1024 })
  });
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
        const d = obj.choices && obj.choices[0] && obj.choices[0].delta;
        if (d) {
          if (d.reasoning_content) {
            fullR += d.reasoning_content; tokEst++;
            if (!thinkEl) { thinkEl = document.createElement('div'); thinkEl.className = 'think'; el.div.insertBefore(thinkEl, el.body); }
            thinkEl.textContent = fullR;
          }
          if (d.content) { fullC += d.content; tokEst++; el.body.textContent = fullC; }
          $('#chat-log').scrollTop = $('#chat-log').scrollHeight;
        }
      } catch {}
    }
  }
  const dt = (performance.now() - t0) / 1000;
  $('#chat-speed').textContent = tokEst > 0 ? `${(tokEst / Math.max(0.05, dt)).toFixed(1)} tok/s` : 'Done';
  chatHistory.push({ role: 'assistant', content: fullC });
  pollStatus();
}
$('#chat-send').addEventListener('click', sendChat);
$('#chat-input').addEventListener('keydown', e => { if (e.key === 'Enter') sendChat(); });
</script>
</body>
</html>
)ROCMFPX_UI";

} // namespace rocmfpx
