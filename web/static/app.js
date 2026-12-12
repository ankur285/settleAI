// SettleAI voice demo front-end. Plain JS, no build step. All server text is inserted with textContent.
const $ = (id) => document.getElementById(id);
const MAX_RECORD_MS = 25000;
let callId = null, busy = false, recorder = null, chunks = [], recStart = 0, recTimer = null, audioEl = null;

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON error page */ }
  if (!res.ok) throw new Error((body && body.detail) || `Request failed (${res.status})`);
  return body;
}

// ---------- tabs ----------
document.querySelectorAll('.tab').forEach((t) => t.addEventListener('click', () => {
  document.querySelectorAll('.tab, .tab-panel').forEach((x) => x.classList.remove('active'));
  t.classList.add('active');
  $(`tab-${t.dataset.tab}`).classList.add('active');
}));

// ---------- status ----------
async function loadStatus() {
  const s = await api('/api/status');
  $('status').replaceChildren(
    el('div', '', `Daily demo budget left: `), el('b', '', `$${s.budget_remaining_usd.toFixed(2)} of $${s.daily_budget_usd.toFixed(2)}`),
    el('div', '', `Your calls left today: ${s.calls_left_today}`));
  $('m-stt').textContent = s.stt_model; $('m-tts').textContent = s.tts_model; $('m-agent').textContent = s.agent_model;
  $('limits').textContent = `To keep costs low: $${s.daily_budget_usd.toFixed(2)} total per day across all visitors, ` +
    `${s.calls_left_today} calls per visitor per day, ${s.max_concurrent_calls} calls at once, 5 minutes per call, ` +
    `25 seconds per recording.`;
}

// ---------- ops + borrower picker ----------
async function loadOps() {
  const o = await api('/api/ops');
  $('sim-now').textContent = new Date(o.sim_now).toLocaleString('en-IN', { timeZone: 'Asia/Kolkata' }) + ' IST';
  const gate = $('gate');
  gate.replaceChildren(el('div', 'big', `${o.contactable} / ${o.total}`), el('div', 'hint', 'borrowers can be called right now'));
  for (const [code, n] of Object.entries(o.blocked_reasons)) {
    const row = el('div', 'gate-row'); row.append(el('span', '', code), el('span', '', n)); gate.append(row);
  }
  const tb = $('call-list').querySelector('tbody'); tb.replaceChildren();
  for (const r of o.call_list) {
    const tr = el('tr');
    [r.rank, `${r.name} (${r.borrower_id})`, r.propensity.toFixed(2), r.dpd, r.preferred_language]
      .forEach((v) => tr.append(el('td', '', v)));
    tb.append(tr);
  }
  const cards = $('borrowers'); cards.replaceChildren();
  for (const b of o.demo_borrowers) {
    const c = el('div', 'card');
    c.append(el('div', 'name', b.name), el('div', 'meta', `${b.dpd_bucket} days overdue · prefers ${b.preferred_language}`),
      el('div', 'secret', `Verify with DOB ${b.dob} and account digits ${b.loan_last4}`));
    c.addEventListener('click', () => startCall(b));
    cards.append(c);
  }
}

// ---------- call ----------
function addBubble(who, text, cls = '') {
  const b = el('div', `bubble ${who} ${cls}`);
  b.append(el('span', 'who', who === 'agent' ? 'Agent' : 'You'), document.createTextNode(text));
  $('transcript').append(b); $('transcript').scrollTop = 1e9;
  return b;
}
function sys(text) { $('transcript').append(el('div', 'sys', text)); $('transcript').scrollTop = 1e9; }
function setBusy(v) {
  busy = v;
  const live = !!callId && !v;
  $('mic').disabled = !live && !(recorder && recorder.state === 'recording');
  $('text-input').disabled = !live; $('send').disabled = !live;
}
function msg(text) { $('call-msg').textContent = text || ''; }

async function startCall(b) {
  msg(''); $('picker').classList.add('hidden'); $('call').classList.remove('hidden');
  $('call-who').textContent = `Call to ${b.name}`; $('hangup').textContent = 'Hang up';
  $('cheat').textContent = `You're ${b.name}. DOB ${b.dob} · account digits ${b.loan_last4}`;
  $('transcript').replaceChildren(); $('tools').replaceChildren(); $('state').replaceChildren();
  $('cost').textContent = '$0.0000';
  sys('Ringing… you pick up and say "Hello?"');
  const pending = addBubble('agent', 'connecting…', 'pending');
  setBusy(true);
  try {
    const t0 = performance.now();
    const r = await api('/api/calls', { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ borrower_id: b.borrower_id }) });
    callId = r.call_id; pending.remove(); await showTurn(r, t0, false);
  } catch (e) {
    pending.remove(); sys(e.message); callId = null; $('hangup').textContent = 'Back';
  } finally { setBusy(false); loadStatus().catch(() => {}); }
}

async function showTurn(r, t0, showYou = true) {
  if (r.empty) { msg(r.warning); return; }
  if (showYou && r.borrower_text) {
    const lang = r.stt && r.stt.language ? ` [heard as ${r.stt.language}]` : '';
    addBubble('you', r.borrower_text + lang);
  }
  if (r.reply) addBubble('agent', r.reply);
  for (const t of r.tools) {
    const li = el('li');
    li.append(el('span', 'name', t.name), el('span', t.is_error ? 'err' : 'ok', t.is_error ? ' ✗ refused' : ' ✓'),
      el('div', 'detail', `in: ${JSON.stringify(t.input)}`), el('div', 'detail', `out: ${JSON.stringify(t.result).slice(0, 220)}`));
    $('tools').append(li);
  }
  renderState(r.state);
  $('cost').textContent = `$${r.cost_usd.call.toFixed(4)}`;
  msg(r.warning);
  let waited = performance.now() - t0;
  if (r.audio_wav_b64) {
    waited = performance.now() - t0;  // caller hears the first audio now
    renderLatency(r.timings_ms, r.stt, waited);
    await play(r.audio_wav_b64);
  } else {
    renderLatency(r.timings_ms, r.stt, waited);
  }
  if (r.ended) endCall(r.outcome);
}

function renderLatency(t, stt, waitedMs) {
  const rows = [['Speech→text', 'stt', t.stt], [`Claude ×${t.llm_calls}`, 'llm', t.llm], ['Text→speech', 'tts', t.tts],
    ['Caller waited', 'wait', Math.round(waitedMs)]];
  const max = Math.max(...rows.map((r) => r[2]), 1);
  const box = $('latency'); box.replaceChildren();
  for (const [label, cls, ms] of rows) {
    const row = el('div', 'row'); const bar = el('div', `bar ${cls}`);
    bar.style.width = `${Math.max(2, (ms / max) * 100)}%`;
    const track = el('div'); track.append(bar);
    row.append(el('span', '', label), track, el('span', 'num', `${(ms / 1000).toFixed(2)}s`));
    box.append(row);
  }
  box.append(el('p', 'hint', '"Caller waited" is from the end of your turn to the first sound of the reply, ' +
    'including network time. The three stages run one after another; streaming them is the next step.'));
}

const STATE_LABELS = [['verified', 'Verified'], ['promise', 'Promise to pay'], ['payment_links', 'Payment link sent'],
  ['callback', 'Callback booked'], ['dispute', 'Dispute logged'], ['complaint', 'Complaint logged'],
  ['escalation', 'Escalated to human'], ['collection_stopped', 'Collection stopped']];
function renderState(s) {
  const box = $('state'); box.replaceChildren();
  for (const [k, label] of STATE_LABELS) {
    const v = s[k]; const on = Array.isArray(v) ? v.length > 0 : !!v;
    const alert = on && ['dispute', 'complaint', 'escalation', 'collection_stopped'].includes(k);
    box.append(el('span', `chip ${on ? (alert ? 'alert' : 'on') : ''}`, label));
  }
  if (s.verification_attempts && !s.verified) box.append(el('span', 'chip alert', `Failed checks: ${s.verification_attempts}`));
}

function play(b64) {
  return new Promise((resolve) => {
    if (audioEl) audioEl.pause();
    audioEl = new Audio(`data:audio/wav;base64,${b64}`);
    audioEl.onended = resolve; audioEl.onerror = resolve;
    audioEl.play().catch(() => { msg('Your browser blocked audio playback. Click anywhere, then continue.'); resolve(); });
  });
}

function endCall(outcome) {
  sys(`Call ended · outcome: ${outcome || 'n/a'}`);
  callId = null; setBusy(false); $('hangup').textContent = 'New call';
  loadStatus().catch(() => {});
}

async function sendText(text) {
  if (!callId || busy || !text) return;
  setBusy(true); msg('');
  const pending = addBubble('agent', 'thinking…', 'pending');
  try {
    const t0 = performance.now();
    addBubble('you', text);
    const r = await api(`/api/calls/${callId}/text`, { method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }) });
    pending.remove(); await showTurn(r, t0, false);
  } catch (e) { pending.remove(); msg(e.message); if (/not found|budget/i.test(e.message)) endCall(); }
  finally { setBusy(false); }
}

async function sendAudio(blob, seconds) {
  setBusy(true); msg('');
  const pending = addBubble('agent', 'listening… thinking…', 'pending');
  try {
    const t0 = performance.now();
    const r = await api(`/api/calls/${callId}/audio?seconds=${seconds.toFixed(1)}`,
      { method: 'POST', headers: { 'Content-Type': blob.type || 'audio/webm' }, body: blob });
    pending.remove(); await showTurn(r, t0, true);
  } catch (e) { pending.remove(); msg(e.message); if (/not found|budget/i.test(e.message)) endCall(); }
  finally { setBusy(false); }
}

async function toggleMic() {
  if (recorder && recorder.state === 'recording') { recorder.stop(); return; }
  if (!callId || busy) return;
  if (audioEl) audioEl.pause();
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch { msg('Microphone not available or not allowed. You can type instead.'); return; }
  chunks = [];
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  recorder.onstop = () => {
    clearTimeout(recTimer); stream.getTracks().forEach((t) => t.stop());
    $('mic').classList.remove('recording'); $('mic').textContent = '🎙 Tap to speak';
    const seconds = (performance.now() - recStart) / 1000;
    const blob = new Blob(chunks, { type: recorder.mimeType });
    if (seconds < 0.4 || !blob.size) { msg('That was too short. Tap, speak, then tap again.'); setBusy(false); return; }
    sendAudio(blob, seconds);
  };
  recorder.start(); recStart = performance.now();
  $('mic').classList.add('recording'); $('mic').textContent = '■ Tap when done';
  $('mic').disabled = false; $('text-input').disabled = true; $('send').disabled = true;
  recTimer = setTimeout(() => recorder.state === 'recording' && recorder.stop(), MAX_RECORD_MS);
}

$('mic').addEventListener('click', toggleMic);
$('text-form').addEventListener('submit', (e) => {
  e.preventDefault(); const t = $('text-input').value.trim(); $('text-input').value = ''; sendText(t);
});
$('hangup').addEventListener('click', async () => {
  if (audioEl) audioEl.pause();
  if (callId) {
    try { const r = await api(`/api/calls/${callId}/hangup`, { method: 'POST' }); endCall(r.outcome); }
    catch (e) { endCall(); }
    return;
  }
  $('call').classList.add('hidden'); $('picker').classList.remove('hidden'); $('hangup').textContent = 'Hang up'; msg('');
});

loadStatus().catch((e) => { $('status').textContent = e.message; });
loadOps().catch((e) => { $('borrowers').textContent = `Couldn't load borrowers: ${e.message}`; });
