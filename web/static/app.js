// SettleAI voice demo front-end. Plain JS, no build step. Server text is always inserted with textContent.
const $ = (id) => document.getElementById(id);
const MAX_RECORD_MS = 25000;
const state = { callId: null, busy: false, recorder: null, chunks: [], recStart: 0, recTimer: null,
  audio: null, audioCtx: null, raf: null, borrower: null, limits: null };

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined && text !== null) e.textContent = text;
  return e;
}
function svg(path, viewBox = '0 0 24 24') {
  const s = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
  s.setAttribute('viewBox', viewBox);
  s.innerHTML = path; // static markup only, never server text
  return s;
}
async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON error page */ }
  if (!res.ok) throw new Error((body && body.detail) || `Request failed (${res.status})`);
  return body;
}
function hash(s) { let h = 2166136261; for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619); return h >>> 0; }
// [background, text] pairs from the page palette: lime, ink, muted purple, greys
const AVATAR_COLORS = [['#c8f135', '#0d0d0f'], ['#0d0d0f', '#c8f135'], ['#6c5d93', '#ffffff'], ['#ece9f4', '#6c5d93'],
  ['#e4e4ea', '#0d0d0f'], ['#dcf77a', '#2f3a05']];
function initials(name) { return name.split(/\s+/).map((p) => p[0]).slice(0, 2).join('').toUpperCase(); }
const GATE_LABELS = { OPEN_COMPLAINT: 'Open complaint', DISPUTE: 'Disputed debt', LEGAL_HOLD: 'Legal hold',
  DO_NOT_CONTACT: 'Do not contact', FREQ_CAP_DAY: 'Daily call limit reached', FREQ_CAP_WEEK: 'Weekly call limit reached',
  OUTSIDE_WINDOW: 'Outside 08:00–19:00' };
const LANG = { en: 'English', hi: 'Hindi', hinglish: 'Hinglish' };
const inr = (x) => (x === null || x === undefined || Number.isNaN(Number(x))) ? '–' : `₹${Math.round(Number(x)).toLocaleString('en-IN')}`;
const cap = (t) => (t ? String(t).replace(/^./, (c) => c.toUpperCase()) : '–');
function loanCell(label, value, cls = '') { const d = el('div', cls); d.append(el('small', '', label), el('b', '', value)); return d; }
const now = () => new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

// ---------------- navigation ----------------
document.querySelectorAll('.nav-item').forEach((b) => b.addEventListener('click', () => {
  document.querySelectorAll('.nav-item, .view').forEach((x) => x.classList.remove('active'));
  b.classList.add('active');
  $(`view-${b.dataset.view}`).classList.add('active');
}));

// ---------------- status ----------------
async function loadStatus() {
  const s = await api('/api/status');
  state.limits = s;
  $('calls-left').textContent = s.calls_left_today;
  $('budget-left').textContent = `$${s.budget_remaining_usd.toFixed(2)} of $${s.daily_budget_usd.toFixed(2)}`;
  $('budget-meter').style.width = `${Math.max(0, Math.min(100, (s.budget_remaining_usd / s.daily_budget_usd) * 100))}%`;
  $('m-stt').textContent = s.stt_model; $('m-tts').textContent = s.tts_model; $('m-agent').textContent = s.agent_model;
  $('limits').textContent = `$${s.daily_budget_usd.toFixed(2)} per day across all visitors, ${s.calls_per_visitor_per_day} calls per ` +
    `visitor per day, ${s.max_concurrent_calls} calls at once, 5 minutes per call and 25 seconds per recording.`;
}

// ---------------- ops + borrower picker ----------------
async function loadOps() {
  const o = await api('/api/ops');
  $('sim-now').textContent = new Date(o.sim_now).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata',
    dateStyle: 'medium', timeStyle: 'short' }) + ' IST';
  const pct = Math.round((o.contactable / o.total) * 100);
  $('ring').style.setProperty('--p', pct);
  $('ring-label').textContent = `${pct}%`;
  $('stat-blocked').textContent = o.total - o.contactable;
  $('stat-top').textContent = o.call_list.length ? o.call_list[0].propensity.toFixed(2) : '–';
  document.querySelector('#view-ops .stat h4').textContent = `${o.contactable} of ${o.total} can be called`;

  const gate = $('gate'); gate.replaceChildren();
  const max = Math.max(...Object.values(o.blocked_reasons), 1);
  for (const [code, n] of Object.entries(o.blocked_reasons)) {
    const row = el('div', 'bar-row');
    const label = GATE_LABELS[code] || code.toLowerCase().replace(/_/g, ' ').replace(/^./, (c) => c.toUpperCase());
    const track = el('div', 'track'); const fill = el('span'); fill.style.width = `${(n / max) * 100}%`; track.append(fill);
    row.append(el('span', '', label), el('b', '', n), track);
    gate.append(row);
  }

  const tb = $('call-list').querySelector('tbody'); tb.replaceChildren();
  for (const r of o.call_list) {
    const tr = el('tr');
    const rank = el('td'); rank.append(el('span', 'rank', r.rank));
    const who = el('td', 'who'); who.append(el('b', '', r.name), el('span', '', r.borrower_id));
    const p = el('td'); const pc = el('div', 'p-cell'); const tr2 = el('div', 'track'); const f = el('span');
    f.style.width = `${r.propensity * 100}%`; tr2.append(f); pc.append(el('span', '', r.propensity.toFixed(2)), tr2); p.append(pc);
    tr.append(rank, who, p, el('td', '', r.dpd), el('td', '', LANG[r.preferred_language] || r.preferred_language));
    tb.append(tr);
  }

  const cards = $('borrowers'); cards.replaceChildren();
  for (const b of o.demo_borrowers) {
    const c = el('button', 'b-card');
    const [bg, fg] = AVATAR_COLORS[hash(b.name) % AVATAR_COLORS.length];
    const av = el('div', 'avatar', initials(b.name)); av.style.background = bg; av.style.color = fg;
    const top = el('div', 'b-top'); const nm = el('div');
    nm.append(el('div', 'b-name', b.name), el('div', 'muted small', b.borrower_id)); top.append(av, nm);
    const tags = el('div', 'b-tags');
    tags.append(el('span', 'tag dpd', `${cap(b.loan_type)} loan`), el('span', 'tag', LANG[b.preferred_language] || b.preferred_language));
    const sec = el('div', 'b-secret');
    const dob = el('div'); dob.append(el('span', '', 'DOB '), document.createTextNode(b.dob));
    const acc = el('div'); acc.append(el('span', '', 'Digits '), document.createTextNode(b.loan_last4));
    sec.append(dob, acc);
    const loan = el('div', 'b-loan');
    loan.append(loanCell('Borrowed', inr(b.principal)), loanCell(`${b.dpd} days late`, inr(b.overdue), 'due'));
    c.append(top, tags, loan, sec);
    c.addEventListener('click', () => startCall(b));
    cards.append(c);
  }
}

// ---------------- orb + audio levels ----------------
function setOrb(mode, status) {
  const orb = $('stage-orb');
  orb.className = `orb orb-md ${mode}`;
  orb.style.setProperty('--level', 0);
  if (status !== undefined) $('stage-status').textContent = status;
}
function audioCtx() {
  if (!state.audioCtx) state.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
  return state.audioCtx;
}
function followLevel(sourceNode) {
  cancelAnimationFrame(state.raf);
  const an = audioCtx().createAnalyser(); an.fftSize = 256;
  sourceNode.connect(an);
  const data = new Uint8Array(an.frequencyBinCount);
  const orb = $('stage-orb');
  const tick = () => {
    an.getByteTimeDomainData(data);
    let peak = 0; for (const v of data) peak = Math.max(peak, Math.abs(v - 128));
    orb.style.setProperty('--level', Math.min(1, peak / 64).toFixed(3));
    state.raf = requestAnimationFrame(tick);
  };
  tick();
  return an;
}
function stopLevel() { cancelAnimationFrame(state.raf); $('stage-orb').style.setProperty('--level', 0); }

function wavSeconds(b64) {
  try {
    const head = atob(b64.slice(0, 64));
    const u = (i) => head.charCodeAt(i);
    const rate = u(24) | (u(25) << 8) | (u(26) << 16) | (u(27) << 24);
    const bytesPerSec = u(28) | (u(29) << 8) | (u(30) << 16) | (u(31) << 24);
    return Math.max(0, (b64.length * 0.75 - 44) / (bytesPerSec || rate * 2));
  } catch { return 0; }
}

function play(b64, chip) {
  return new Promise((resolve) => {
    if (state.audio) state.audio.pause();
    document.querySelectorAll('.voice-chip.playing').forEach((c) => c.classList.remove('playing'));
    const a = new Audio(`data:audio/wav;base64,${b64}`);
    state.audio = a;
    try { followLevel(audioCtx().createMediaElementSource(a)).connect(audioCtx().destination); }
    catch { /* analyser unavailable: audio still plays through the element */ }
    const done = () => { stopLevel(); if (chip) chip.classList.remove('playing'); if (state.callId) setOrb('idle', 'Your turn'); resolve(); };
    a.onended = done; a.onerror = done;
    if (chip) chip.classList.add('playing');
    setOrb('speaking', 'Speaking…');
    a.play().catch(() => { msg('Your browser blocked audio playback. Click anywhere on the page, then continue.'); done(); });
  });
}

// ---------------- transcript ----------------
function scrollDown() { const t = $('transcript'); t.scrollTop = t.scrollHeight; }
function sys(text) { $('transcript').append(el('div', 'sys', text)); scrollDown(); }
function addYou(text, lang) {
  const m = el('div', 'm-you');
  m.append(el('div', 'm-text', text), el('div', 'm-meta', `${now()}${lang ? ` · heard as ${lang}` : ''}`));
  $('transcript').append(m); scrollDown();
}
function addAgent(text, b64) {
  const m = el('div', 'm-agent');
  const body = el('div');
  const meta = el('div', 'm-meta'); meta.append(el('b', '', 'Agent'), document.createTextNode(now()));
  body.append(meta, el('div', 'm-text', text));
  let chip = null;
  if (b64) {
    chip = el('button', 'voice-chip'); chip.type = 'button'; chip.title = 'Play again';
    const playBtn = el('span', 'play'); playBtn.append(svg('<path d="M8 5v14l11-7z"/>'));
    const wave = el('span', 'wave'); let h = hash(text);
    for (let i = 0; i < 26; i++) { h = Math.imul(h ^ (h >>> 13), 1274126177) >>> 0; const bar = el('i'); bar.style.height = `${5 + (h % 17)}px`; bar.style.animationDelay = `${(i % 7) * 0.08}s`; wave.append(bar); }
    const secs = wavSeconds(b64);
    chip.append(playBtn, wave, el('small', '', secs ? `0:${String(Math.round(secs)).padStart(2, '0')}` : ''));
    chip.addEventListener('click', () => { if (!state.busy) play(b64, chip); });
    body.append(chip);
  }
  m.append(el('div', 'orb orb-xs'), body);
  $('transcript').append(m); scrollDown();
  return chip;
}
function addPending(label) {
  const m = el('div', 'm-agent m-pending');
  const body = el('div'); const meta = el('div', 'm-meta'); meta.append(el('b', '', 'Agent'), document.createTextNode(label));
  const dots = el('div', 'm-text dots'); dots.append(el('i'), el('i'), el('i'));
  body.append(meta, dots); m.append(el('div', 'orb orb-xs'), body);
  $('transcript').append(m); scrollDown();
  return m;
}

// ---------------- insights ----------------
function renderLatency(t, waitedMs) {
  const box = $('latency'); box.replaceChildren();
  const total = el('div', 'lat-total');
  total.append(el('b', '', `${(waitedMs / 1000).toFixed(1)}s`), el('span', 'muted small', 'caller waited'));
  const parts = [['Speech → text', 'var(--stt)', t.stt], [`Claude ×${t.llm_calls}`, 'var(--llm)', t.llm],
    ['Text → speech', 'var(--tts)', t.tts]];
  const other = Math.max(0, waitedMs - t.stt - t.llm - t.tts);
  parts.push(['Network + other', 'var(--net)', other]);
  const sum = parts.reduce((a, p) => a + p[2], 0) || 1;
  const bar = el('div', 'lat-bar'); const legend = el('div', 'lat-legend');
  for (const [label, color, ms] of parts) {
    const s = el('span'); s.style.width = `${(ms / sum) * 100}%`; s.style.background = color; bar.append(s);
    const k = el('span', 'k'); const dot = el('i'); dot.style.background = color; k.append(dot, document.createTextNode(label));
    legend.append(k, el('span', 'v', `${(ms / 1000).toFixed(2)}s`));
  }
  box.append(total, bar, legend);
}
const STATE_LABELS = [['verified', 'Verified'], ['promise', 'Promise to pay'], ['payment_links', 'Payment link sent'],
  ['callback', 'Callback booked'], ['dispute', 'Dispute'], ['complaint', 'Complaint'],
  ['escalation', 'Escalated to human'], ['collection_stopped', 'Collection stopped']];
const ALERTS = ['dispute', 'complaint', 'escalation', 'collection_stopped'];
function renderState(s) {
  const box = $('state'); box.replaceChildren();
  for (const [k, label] of STATE_LABELS) {
    const v = s ? s[k] : null; const on = Array.isArray(v) ? v.length > 0 : !!v;
    box.append(el('span', `st ${on ? (ALERTS.includes(k) ? 'alert' : 'on') : ''}`, `${on ? '✓ ' : ''}${label}`));
  }
  if (s && s.verification_attempts && !s.verified) box.append(el('span', 'st alert', `Failed checks: ${s.verification_attempts}`));
}
function addTools(tools) {
  const list = $('tools');
  if (tools.length) list.querySelector('.empty')?.remove();
  for (const t of tools) {
    const li = el('li');
    const ic = el('span', `t-ic ${t.is_error ? 'err' : 'ok'}`, t.is_error ? '✕' : '✓');
    const body = el('div'); body.append(el('div', 't-name', t.name));
    const inp = Object.keys(t.input || {}).length ? JSON.stringify(t.input) : '';
    if (inp) body.append(el('div', 't-detail', inp));
    const res = JSON.stringify(t.result);
    body.append(el('div', `t-detail ${t.is_error ? 'refused' : ''}`, `${t.is_error ? 'Refused: ' : '→ '}${res.length > 160 ? res.slice(0, 160) + '…' : res}`));
    li.append(ic, body); list.prepend(li);
  }
}

// ---------------- call flow ----------------
function msg(text) { $('call-msg').textContent = text || ''; }
function setBusy(v) {
  state.busy = v;
  const live = !!state.callId && !v;
  const recording = state.recorder && state.recorder.state === 'recording';
  $('mic').disabled = !live && !recording;
  $('text-input').disabled = !live; $('send').disabled = !live;
  $('hangup').disabled = !state.callId;
}
function renderLoan(b) {
  const box = $('loan'); box.replaceChildren();
  const kept = b.past_promises_made ? `${b.past_promises_kept ?? 0} of ${b.past_promises_made} kept` : 'None before';
  box.append(
    loanCell(`Overdue now · ${b.dpd} days late`, inr(b.overdue), 'due full'),
    loanCell('Loan type', cap(b.loan_type)), loanCell('Borrowed', inr(b.principal)),
    loanCell('Monthly EMI', inr(b.emi_amount)), loanCell('Still to repay', inr(b.outstanding)),
    loanCell('Past promises', kept), loanCell('Lives in', b.state || '–'),
    loanCell('Verify with', `DOB ${b.dob} · digits ${b.loan_last4}`, 'full'));
}
function resetCallView(b) {
  renderLoan(b);
  $('call-who').textContent = `Call with ${b.name}`;
  $('cheat').textContent = `You're ${b.name} · DOB ${b.dob} · account digits ${b.loan_last4}`;
  $('transcript').replaceChildren();
  $('tools').replaceChildren(el('li', 'muted small empty', 'No tool calls yet.'));
  $('latency').replaceChildren(el('p', 'muted small', 'Appears after the first reply.'));
  renderState(null); $('cost').textContent = '$0.000'; msg('');
}

async function startCall(b) {
  audioCtx(); // unlock audio on this click
  state.borrower = b;
  $('picker').classList.add('hidden'); $('call').classList.remove('hidden');
  window.scrollTo({ top: 0 });
  resetCallView(b);
  setOrb('thinking', 'Ringing…');
  sys('You pick up and say “Hello?”');
  const pending = addPending('connecting');
  setBusy(true);
  try {
    const t0 = performance.now();
    const r = await api('/api/calls', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ borrower_id: b.borrower_id }) });
    state.callId = r.call_id; pending.remove();
    setBusy(true);
    await showTurn(r, t0, false);
  } catch (e) {
    pending.remove(); sys(e.message); state.callId = null; setOrb('ended', 'Call not connected');
  } finally { setBusy(false); loadStatus().catch(() => {}); }
}

async function showTurn(r, t0, showYou) {
  if (r.empty) { msg(r.warning); setOrb('idle', 'Your turn'); return; }
  if (showYou && r.borrower_text) addYou(r.borrower_text, r.stt && r.stt.language);
  const chip = r.reply ? addAgent(r.reply, r.audio_wav_b64) : null;
  addTools(r.tools || []);
  renderState(r.state);
  $('cost').textContent = `$${r.cost_usd.call.toFixed(3)}`;
  msg(r.warning);
  renderLatency(r.timings_ms, performance.now() - t0);
  if (r.audio_wav_b64) await play(r.audio_wav_b64, chip);
  if (r.ended) endCall(r.outcome); else setOrb('idle', 'Your turn');
}

function endCall(outcome) {
  sys(`Call ended · outcome ${outcome || 'n/a'}`);
  state.callId = null; setBusy(false);
  setOrb('ended', outcome ? `Call ended · ${outcome}` : 'Call ended');
  loadStatus().catch(() => {});
}

async function hangup() {
  if (state.audio) state.audio.pause();
  if (state.recorder && state.recorder.state === 'recording') { state.recorder.onstop = null; state.recorder.stop(); }
  if (!state.callId) return;
  const id = state.callId;
  try { const r = await api(`/api/calls/${id}/hangup`, { method: 'POST' }); endCall(r.outcome); }
  catch { endCall(); }
}

async function sendTurn(path, init, showYou, pendingLabel) {
  setBusy(true); msg(''); setOrb('thinking', 'Thinking…');
  const pending = addPending(pendingLabel);
  try {
    const t0 = performance.now();
    const r = await api(path, init);
    pending.remove(); await showTurn(r, t0, showYou);
  } catch (e) {
    pending.remove(); msg(e.message);
    if (/not found|budget/i.test(e.message)) endCall(); else setOrb('idle', 'Your turn');
  } finally { setBusy(false); }
}

function sendText(text) {
  if (!state.callId || state.busy || !text) return;
  addYou(text);
  sendTurn(`/api/calls/${state.callId}/text`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text }) }, false, 'thinking');
}

async function toggleMic() {
  const rec = state.recorder;
  if (rec && rec.state === 'recording') { rec.stop(); return; }
  if (!state.callId || state.busy) return;
  if (state.audio) state.audio.pause();
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch { msg('Microphone not available or not allowed. You can type instead.'); return; }
  state.chunks = [];
  const r = new MediaRecorder(stream);
  state.recorder = r;
  r.ondataavailable = (e) => e.data.size && state.chunks.push(e.data);
  r.onstop = () => {
    clearTimeout(state.recTimer); stream.getTracks().forEach((t) => t.stop()); stopLevel();
    $('mic').classList.remove('recording');
    const seconds = (performance.now() - state.recStart) / 1000;
    const blob = new Blob(state.chunks, { type: r.mimeType });
    if (seconds < 0.4 || !blob.size) { msg('That was too short. Tap, speak, then tap again.'); setOrb('idle', 'Your turn'); setBusy(false); return; }
    sendTurn(`/api/calls/${state.callId}/audio?seconds=${seconds.toFixed(1)}`,
      { method: 'POST', headers: { 'Content-Type': blob.type || 'audio/webm' }, body: blob }, true, 'listening');
  };
  r.start(); state.recStart = performance.now();
  try { followLevel(audioCtx().createMediaStreamSource(stream)); } catch { /* level meter is optional */ }
  setOrb('listening', 'Listening… tap again when done');
  $('mic').classList.add('recording');
  $('mic').disabled = false; $('text-input').disabled = true; $('send').disabled = true;
  state.recTimer = setTimeout(() => r.state === 'recording' && r.stop(), MAX_RECORD_MS);
}

$('mic').addEventListener('click', toggleMic);
$('text-form').addEventListener('submit', (e) => {
  e.preventDefault(); const t = $('text-input').value.trim(); $('text-input').value = ''; sendText(t);
});
$('hangup').addEventListener('click', hangup);
$('back').addEventListener('click', async () => {
  await hangup();
  $('call').classList.add('hidden'); $('picker').classList.remove('hidden');
});

// Closing or reloading the tab hangs up, so an abandoned call doesn't hold one of the few concurrent slots.
window.addEventListener('pagehide', () => { if (state.callId) navigator.sendBeacon(`/api/calls/${state.callId}/hangup`); });

loadStatus().catch((e) => { $('budget-left').textContent = e.message; });
loadOps().catch((e) => { $('borrowers').textContent = `Couldn't load borrowers: ${e.message}`; });
