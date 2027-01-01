'use strict';
// The console's page. It keeps no state of its own but what is typed: all it
// shows is polled from the API, and every button runs a warmctl command.

const $ = id => document.getElementById(id);
const S = { host: null, live: null, storage: null, catalog: null, model: null, source: 'hub', range: '15m', filter: 'fits', found: [], next: '', author: '', all: false, fits: !!localStorage.fits, view: 'serve' };

// ── HTML ────────────────────────────────────────────────────────────────
class Raw { constructor(s) { this.s = s; } }
const esc = v => v instanceof Raw ? v.s : Array.isArray(v) ? v.map(esc).join('') : v === null || v === undefined || v === false ? ''
  : String(v).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const html = (parts, ...values) => new Raw(parts.reduce((out, p, i) => out + p + (i < values.length ? esc(values[i]) : ''), ''));

// put brings an element's content to what it should be and touches only the
// nodes that differ: a button redrawn between press and release would lose
// the click, and a field its focus.
function put(el, content) {
  const s = esc(content);
  if (el.shown === s) return;
  el.shown = s;
  const t = document.createElement('template');
  t.innerHTML = s;
  patch(el, t.content);
}
function patch(el, want) {
  const next = [...want.childNodes];
  next.forEach((n, i) => {
    const old = el.childNodes[i];
    if (!old) { el.append(n); return; }
    if (old.nodeName !== n.nodeName) { old.replaceWith(n); return; }
    if (n.nodeType !== Node.ELEMENT_NODE) { if (old.nodeValue !== n.nodeValue) old.nodeValue = n.nodeValue; return; }
    for (const a of [...old.attributes]) if (!n.hasAttribute(a.name)) old.removeAttribute(a.name);
    for (const a of n.attributes) if (old.getAttribute(a.name) !== a.value) old.setAttribute(a.name, a.value);
    patch(old, n);
  });
  while (el.childNodes.length > next.length) el.lastChild.remove();
}
// sync keeps one child of list per item, by key; draw updates it in place.
function sync(list, items, key, make, draw) {
  const old = new Map([...list.children].map(c => [c.dataset.key, c]));
  items.forEach((item, i) => {
    const k = String(key(item));
    let el = old.get(k);
    if (!el) { el = make(item); el.dataset.key = k; }
    old.delete(k);
    draw(el, item);
    if (list.children[i] !== el) list.insertBefore(el, list.children[i] || null);
  });
  old.forEach(el => { el.close?.(); el.remove(); });
}
const row = () => { const el = document.createElement('div'); el.className = 'item'; el.innerHTML = '<div class="row"></div>'; return el; };
const pill = (kind, text, title) => html`<span class="pill ${kind}" title="${title || ''}">${text}</span>`;
const command = text => html`<div class="command"><code>${text}</code><button type="button" class="plain" data-act="copy-near">Copy</button></div>`;

// ── Formats ─────────────────────────────────────────────────────────────
const gib = n => n >= 2 ** 30 * 100 ? (n / 2 ** 30).toFixed(0) + ' GiB' : n >= 2 ** 30 / 10 ? (n / 2 ** 30).toFixed(1) + ' GiB' : (n / 2 ** 20).toFixed(0) + ' MiB';
const span = s => s < 60 ? s.toFixed(1) + ' s' : s < 3600 ? `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s` : s < 86400 ? `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min` : `${Math.floor(s / 86400)} d ${Math.floor(s % 86400 / 3600)} h`;
const millis = s => s ? s < 1 ? (s * 1000).toFixed(s < .1 ? 1 : 0) + ' ms' : s.toFixed(2) + ' s' : '–';
const count = n => n >= 1e6 ? (n / 1e6).toFixed(1) + 'M' : n >= 1e4 ? (n / 1e3).toFixed(0) + 'k' : String(Math.round(n));
const params = n => n >= 1e12 ? (n / 1e12).toFixed(1) + 'T' : n >= 1e9 ? (n / 1e9).toFixed(n < 1e10 ? 1 : 0) + 'B' : (n / 1e6).toFixed(0) + 'M';
const short = name => name.replace(/^NVIDIA /, '').replace(/ Blackwell.*$/, '');
const port = listen => listen.slice(listen.lastIndexOf(':') + 1);
const open = listen => /^(0\.0\.0\.0|\[::\]|):/.test(listen);
const plural = (n, what) => `${n} ${what}${n === 1 ? '' : 's'}`;
const quote = s => /^[\w./:@-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`;

// ── API ─────────────────────────────────────────────────────────────────
async function api(path, body) {
  const r = await fetch('api/' + path, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Warmctl': '1' }, body: JSON.stringify(body) });
  const out = await r.json().catch(() => ({}));
  if (r.status === 401 && path !== 'login') showLogin();
  if (!r.ok) throw new Error(out.error || `HTTP ${r.status}`);
  return out;
}
// readEvents reads the event stream that answers a POST.
async function readEvents(path, body, signal, on) {
  const r = await fetch('api/' + path, { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Warmctl': '1' }, body: JSON.stringify(body), signal });
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  for (let rest = ''; ;) {
    const { value, done } = await reader.read();
    if (done) return;
    const blocks = (rest + value).split('\n\n');
    rest = blocks.pop();
    for (const b of blocks) {
      const m = /^event: (\w+)\ndata: (.*)$/s.exec(b);
      if (m) on(m[1], JSON.parse(m[2]));
    }
  }
}

let noticeTimer;
function notice(text, bad) {
  $('noticeText').textContent = text;
  $('notice').hidden = false;
  $('notice').classList.toggle('bad', !!bad);
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { $('notice').hidden = true; }, bad ? 12000 : 4000);
}
const attempt = async fn => { try { return await fn(); } catch (e) { if (e.name !== 'AbortError') notice(e.message, true); } };

// ── Jobs ────────────────────────────────────────────────────────────────
const isReady = j => j.kind === 'up' && j.serving && j.state === 'running';
const jobsOf = kinds => (S.live?.jobs || []).filter(j => kinds.includes(j.kind));
const names = { up: 'Start', down: 'Stop', build: 'Build', pull: 'Pull', push: 'Push', mirror: 'Mirror', verify: 'Verify', compress: 'Compress', gc: 'Clean' };
const verbs = { up: 'Starting', down: 'Stopping', build: 'Building', pull: 'Pulling', push: 'Pushing', mirror: 'Mirroring', verify: 'Verifying', compress: 'Compressing', gc: 'Cleaning' };
const states = { running: ['', 'Running'], done: ['good', 'Done'], failed: ['bad', 'Failed'], canceled: ['serious', 'Canceled'] };
const stateOf = j => pill(states[j.state][0], j.state === 'running' && !j.canceled.startsWith('0001') ? 'Stopping' : states[j.state][1]);

function makeJob(j) {
  const el = document.createElement('div');
  el.className = 'panel job';
  el.innerHTML = '<div class="job-head"></div><div class="stack"></div><pre class="log" hidden></pre>';
  el.close = () => { el.stream?.close(); el.stream = null; };
  return el;
}
function drawJob(el, j) {
  el.classList.toggle('over', j.state !== 'running');
  const end = j.state === 'done', model = j.request.source.startsWith('hf://');
  put(el.querySelector('.job-head'), html`<strong title="${j.command}">${j.state === 'running' ? verbs[j.kind] : names[j.kind]} ${j.title}</strong>${j.state !== 'running' && stateOf(j)}<span class="time">${span(j.seconds)}</span><div class="actions">
    ${end && (j.kind === 'build' || j.kind === 'pull' && !model) && html`<button class="go" data-act="serve" data-source="${j.result}">Serve now</button>`}
    ${end && j.kind === 'pull' && model && html`<button class="go" data-act="build-dir" data-dir="${j.result}">Build</button>`}
    <button class="plain" data-act="job-log" data-id="${j.id}">${el.wanted ? 'Hide log' : 'Log'}</button>
    ${j.state === 'running' ? html`<button data-act="cancel" data-id="${j.id}">Cancel</button>` : html`<button class="plain" data-act="dismiss" data-id="${j.id}">Dismiss</button>`}</div>`);
  const t = j.task;
  put(el.querySelector('.stack'), html`${(j.state === 'running' ? j.stages.length : j.begins.length) > 1 && phases(j)}${t && html`<div class="muted">${t.text}</div>${t.total > 0 && html`<progress max="${t.total}" value="${t.done}"></progress>`}`}${j.error && html`<div class="job-error">${j.error}</div>`}`);
  // Open by itself while it runs; a browser has few connections, so one.
  if (el.wanted === undefined) el.wanted = j.state === 'running' && !document.querySelector('.job[data-streaming]');
  if (el.wanted && !el.stream) follow(el, j.id);
}
function follow(el, id) {
  const log = el.querySelector('.log');
  log.textContent = ''; log.hidden = false;
  el.dataset.streaming = '1';
  el.stream = new EventSource(`api/jobs/${id}/events`);
  el.stream.addEventListener('log', e => {
    const low = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
    log.append(JSON.parse(e.data).join('\n') + '\n');
    if (low) log.scrollTop = log.scrollHeight;
  });
  const stop = () => { el.stream?.close(); delete el.dataset.streaming; };
  el.stream.addEventListener('end', () => { stop(); poll(); });
  el.stream.onopen = () => { log.textContent = ''; };
}
function drawJobs() {
  document.querySelectorAll('[data-jobs]').forEach(box => {
    const hidden = box.closest('.view').hidden;
    // A card is for what runs, what went wrong, and what can be used next.
    const list = hidden ? [] : jobsOf(box.dataset.jobs.split(' ')).filter(j => !isReady(j) && (j.state === 'running' ||
      (j.state === 'failed' || j.state === 'done' && ['build', 'pull'].includes(j.kind)) && Date.now() - Date.parse(j.ended) < 10 * 60e3));
    // Outside Storage a download matters while a model waits for it.
    sync(box, list.filter(j => j.kind !== 'pull' || S.view === 'storage' || j.state !== 'done'), j => j.id, makeJob, drawJob);
  });
  const countOf = (id, n) => { $(id).hidden = !n; $(id).textContent = n; };
  countOf('navServe', S.live.instances.length);
  countOf('navBuild', jobsOf(['build']).filter(j => j.state === 'running').length);
  countOf('navStorage', jobsOf(['pull', 'push', 'mirror', 'verify', 'compress', 'gc']).filter(j => j.state === 'running').length);
  put($('activity'), S.live.jobs.length ? S.live.jobs.map(j => html`<tr><td title="${j.command}">${names[j.kind]} ${j.title}</td><td>${stateOf(j)}</td><td class="num">${j.state !== 'running' && span((Date.parse(j.ended) - Date.parse(j.started)) / 1000)}</td><td class="num">${new Date(j.started).toLocaleString([], { dateStyle: 'short', timeStyle: 'short' })}</td></tr>`) : html`<tr><td class="muted">Nothing yet</td></tr>`);
}
async function run(request) {
  const j = await api('jobs', request);
  const view = { up: 'serve', build: 'build' }[j.kind] || 'storage';
  if (S.view !== view) location.hash = view;
  await poll();
  return j;
}

// ── Serve ───────────────────────────────────────────────────────────────
function drawServe() {
  const h = S.host, gpus = S.live.gpus, list = S.live.instances;
  const fails = h ? h.checks.filter(c => c.status === 'fail') : [];
  const kinds = [...new Set(gpus.map(g => short(g.name)))].join(', ');
  put($('serveHead'), html`<h1 class="${(fails.length || !gpus.length) && 'bad'}">${!gpus.length ? 'No GPU on this host' : fails.length ? `${plural(fails.length, 'check')} to fix` : list.length ? `Serving ${list.length === 1 ? list[0].id : plural(list.length, 'model')}` : 'Ready to serve'}</h1><p>${gpus.length ? `${gpus.length}× ${kinds}` : S.live.gpu_error}</p>`);
  put($('attention'), fails.length > 0 && html`<section class="panel attention">${fails.map(checkRow)}${fixAll(h)}</section>`);
  drawTiles();
  sync($('running'), list, i => i.id + i.started, row, drawInstance);
  $('runningPanel').hidden = !list.length && !S.live.instance_error;
  $('runningError').hidden = !S.live.instance_error; $('runningError').textContent = S.live.instance_error;
  drawReady();
}
function drawTiles() {
  const gpus = S.live.gpus, sum = key => gpus.reduce((n, g) => n + g[key], 0) * 2 ** 20;
  const host = S.history?.host, speed = S.history?.speed, start = S.live.jobs.find(isReady) || S.live.jobs.find(j => j.kind === 'up' && j.serving);
  const tile = (name, value, of, line) => html`<div><span>${name}</span><strong>${value}${of && html`<small> / ${of}</small>`}</strong>${line}</div>`;
  put($('tiles'), html`${tile('Tokens per second', speed ? count(latest(speed) || 0) : '–', '', spark(speed))}
    ${tile('GPU memory', (sum('used_mib') / 2 ** 30).toFixed(0), `${(sum('memory_mib') / 2 ** 30).toFixed(0)} GiB`, spark(host?.series.used, sum('memory_mib')))}
    ${tile('GPU load', gpus.length ? units.pct(gpus.reduce((n, g) => n + g.util, 0) / gpus.length) : '–', '', spark(host?.series.util, 100))}
    ${tile('Last start', start ? span(start.seconds) : '–', '', start && html`<div class="spark-bar" title="${start.title}">${phaseBar(start)}</div>`)}`);
}
// readHistory feeds the tiles; the charts of an open panel ask for their own.
async function readHistory() {
  if (S.view !== 'serve' && S.view !== 'host') return;
  const all = await Promise.all([api('history?range=' + (S.view === 'host' ? S.range : '15m')), ...S.view === 'serve' ? S.live.instances.map(i => api(`instances/${encodeURIComponent(i.id)}/history`).catch(() => null)) : []]);
  const [host, ...engines] = all, lists = engines.map(e => e?.series.generated).filter(Boolean);
  S.history = { host, speed: host.t.map((_, i) => { const vs = lists.map(l => l[i]).filter(v => v !== null && v !== undefined); return vs.length ? vs.reduce((a, b) => a + b, 0) : null; }) };
  if (S.view === 'host') drawHostCharts(); else drawTiles();
}
function drawInstance(el, i) {
  const job = S.live.jobs.find(j => j.id === i.job);
  const net = open(i.listen);
  put(el.firstElementChild, html`<div class="name"><span class="dot good" title="serving"></span><strong title="${i.snapshot}">${i.id}</strong></div>
    <span class="side" title="serves for">${span((Date.now() - Date.parse(i.started)) / 1000).replace(/\.\d s| \d+ s$/, m => m.startsWith('.') ? ' s' : '')}</span>
    <span class="side" title="${net ? 'Open to the network, without a password' : 'Answers this host alone'}">${net && html`<i class="dot serious"></i> `}:${port(i.listen)}</span>
    <div class="actions"><button class="go" data-act="drawer" data-tab="test">Test</button><button data-act="drawer" data-tab="metrics">Metrics</button><button data-act="stop" data-id="${i.id}">Stop</button></div>`);
  el.instance = i; el.job = job;
}
const tabs = { test: 'Test', metrics: 'Metrics', connect: 'Connect', log: 'Log' };
function openDrawer(el, tab) {
  let d = el.querySelector('.drawer');
  if (d && d.dataset.tab === tab) { el.close(); return; }
  if (!d) {
    d = document.createElement('div');
    d.className = 'drawer';
    d.innerHTML = '<div class="drawer-head"><div class="seg tabs"></div><div class="seg ranges"></div><button class="plain" data-act="drawer-close" aria-label="Close">✕</button></div>' + Object.keys(tabs).map(t => `<div data-pane="${t}" class="stack" hidden></div>`).join('');
    el.append(d);
    d.querySelector('[data-pane=test]').innerHTML = `<textarea aria-label="Prompt">Explain in two sentences why restoring a warm engine beats a cold start.</textarea>
      <div class="inline"><button class="primary" data-act="ask">Send</button><label class="opt">tokens <input type="number" name="max" value="256" min="1" max="8192"></label><label class="opt">temperature <input type="number" name="temp" value="0" min="0" max="2" step="0.1"></label></div>
      <div class="answer" aria-live="polite"></div><div class="facts"></div>`;
    el.close = () => { clearInterval(el.timer); el.abort?.abort(); el.charts?.close(); el.charts = null; d.remove(); el.close = null; };
  }
  d.dataset.tab = tab;
  d.querySelector('.ranges').hidden = tab !== 'metrics';
  put(d.querySelector('.ranges'), rangeButtons(el.range || '15m', 'range'));
  put(d.querySelector('.tabs'), Object.entries(tabs).map(([k, v]) => html`<button data-act="tab" data-tab="${k}" aria-pressed="${k === tab}">${v}</button>`));
  d.querySelectorAll('[data-pane]').forEach(p => { p.hidden = p.dataset.pane !== tab; });
  clearInterval(el.timer);
  const pane = d.querySelector(`[data-pane=${tab}]`);
  const draw = { metrics: () => drawMetrics(el, pane), log: () => drawLog(el, pane), connect: () => drawConnect(el, pane) }[tab];
  if (draw) { draw(); if (tab !== 'connect') el.timer = setInterval(draw, tab === 'log' ? 2000 : 5000); }
}
async function ask(el) {
  const pane = el.querySelector('[data-pane=test]'), out = pane.querySelector('.answer'), facts = pane.querySelector('.facts'), button = pane.querySelector('[data-act=ask]');
  if (el.abort) { el.abort.abort(); return; }
  el.abort = new AbortController();
  button.textContent = 'Stop'; out.textContent = ''; put(facts, '');
  const add = (text, kind) => {
    if (!out.lastChild || out.lastChild.className !== kind) { const s = document.createElement('span'); s.className = kind; out.append(s); }
    out.lastChild.append(text); out.scrollTop = out.scrollHeight;
  };
  try {
    await readEvents(`instances/${encodeURIComponent(el.instance.id)}/chat`, { messages: [{ role: 'user', content: pane.querySelector('textarea').value }], max_tokens: +pane.querySelector('[name=max]').value || 256, temperature: +pane.querySelector('[name=temp]').value || 0 }, el.abort.signal, (event, v) => {
      if (event === 'text' || event === 'thought') add(v, event);
      if (event === 'error') add(v, 'job-error');
      if (event === 'done') put(facts, html`<div><span>First token</span><strong class="big">${v.ttft_ms.toFixed(0)} ms</strong></div><div><span>Speed</span><strong class="big">${v.tokens_per_second.toFixed(0)} tok/s</strong></div><div><span>Tokens</span><strong class="big">${v.completion_tokens}${v.finish === 'length' && html`<small> cut</small>`}</strong></div><div><span>Total</span><strong class="big">${millis(v.total_ms / 1000)}</strong></div>`);
    });
  } catch (e) { if (e.name !== 'AbortError') add(e.message, 'job-error'); }
  el.abort = null; button.textContent = 'Send';
}
const engineCharts = [
  { title: 'Tokens per second', unit: 'rate', series: { generated: 'out', prompt: 'in' } },
  { title: 'Requests', unit: 'count', series: { running: 'running', waiting: 'waiting' }, stack: true },
  { title: 'First token', unit: 'secs', series: { ttft_p50: 'p50', ttft_p95: 'p95' } },
  { title: 'Next token', unit: 'secs', series: { token_p50: 'p50', token_p95: 'p95' } },
  { title: 'KV cache', unit: 'pct', series: { kv: 'KV cache' }, full: 100 },
  { title: 'Whole request', unit: 'secs', series: { e2e_p50: 'p50', e2e_p95: 'p95' } },
];
const rangeButtons = (now, act) => ['15m', '1h', '6h'].map(r => html`<button type="button" data-act="${act}" data-to="${r}" aria-pressed="${r === now}">${r}</button>`);
async function drawMetrics(el, pane) {
  let h;
  try { h = await api(`instances/${encodeURIComponent(el.instance.id)}/history?range=${el.range || '15m'}`); } catch (e) { if (!el.charts) put(pane, html`<div class="job-error">${e.message}</div>`); return; }
  if (!el.close) return;
  if (!el.charts) {
    pane.shown = null;
    pane.innerHTML = '<div class="start"></div><div class="charts"></div>';
    el.charts = charts(pane.querySelector('.charts'), engineCharts);
  }
  put(pane.querySelector('.start'), el.job && phases(el.job));
  el.charts.draw(h);
}
async function drawLog(el, pane) {
  try {
    const { text } = await api(`instances/${encodeURIComponent(el.instance.id)}/log`);
    if (!pane.firstChild?.classList?.contains('log')) pane.innerHTML = '<pre class="log"></pre>';
    const log = pane.firstChild, low = log.scrollHeight - log.scrollTop - log.clientHeight < 30;
    if (log.textContent !== text) { log.textContent = text; if (low) log.scrollTop = log.scrollHeight; }
  } catch (e) { pane.textContent = ''; pane.shown = null; put(pane, html`<div class="job-error">${e.message}</div>`); }
}
async function drawConnect(el, pane) {
  const i = el.instance, p = port(i.listen), net = open(i.listen), m = await attempt(() => api(`instances/${encodeURIComponent(i.id)}/metrics`));
  const model = m?.model || i.model, base = `http://${net ? S.host?.name || 'HOST' : '127.0.0.1'}:${p}/v1`;
  const snippet = (title, text) => html`<div class="ctrl"><small>${title}</small>${command(text)}</div>`;
  put(pane, html`${!net && snippet('Tunnel', `ssh -N -L ${p}:127.0.0.1:${p} ${target()}`)}
    ${snippet('Python', `from openai import OpenAI\n\nclient = OpenAI(base_url="${base}", api_key="none")\nstream = client.chat.completions.create(\n    model=${JSON.stringify(model)},\n    messages=[{"role": "user", "content": "Hello!"}],\n    stream=True,\n)\nfor chunk in stream:\n    if chunk.choices:\n        print(chunk.choices[0].delta.content or "", end="")`)}
    ${snippet('curl', `curl ${base}/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '${JSON.stringify({ model, messages: [{ role: 'user', content: 'Hello!' }] })}'`)}`);
}
const target = () => S.host ? `${S.host.user && S.host.user !== 'root' ? S.host.user : 'USER'}@${['127.0.0.1', 'localhost'].includes(location.hostname) ? S.host.name : location.hostname}` : 'HOST';

// A pulled snapshot lies in a directory named by its digest.
const nameOf = s => s.dir.includes('/pulled/') ? s.id || s.model : s.dir.split('/').pop();
function drawReady() {
  if (!S.storage) return;
  const local = S.storage.snapshots.filter(s => !s.reason).map(s => ({ key: s.dir, name: nameOf(s), about: s.dir, size: gib(s.stored), source: s.dir }));
  const pulled = S.storage.snapshots.filter(s => s.dir.includes('/pulled/')).length;
  const rows = (S.catalog?.rows || []).filter(r => r.fits);
  const hide = rows.filter(r => r.status === 'pulled').length <= pulled;
  const remote = rows.filter(r => !(hide && r.status === 'pulled')).map(r => ({ key: r.model + r.tag, name: r.title || r.model, about: `${r.model}, ${r.license}`, size: `${r.status === 'pulled' ? '' : '↓ '}${r.gib.toFixed(1)} GiB`, source: r.model, ask: r.gated && !r.accepted, license: r.license }));
  const list = [...local, ...remote];
  sync($('ready'), list, r => r.key, row, (el, r) => put(el.firstElementChild, html`<strong title="${r.about}">${r.name}</strong><span class="side" title="${r.size.startsWith('↓') ? 'downloads first' : 'on disk'}">${r.size}</span>
    <div class="actions"><button class="go" data-act="${r.ask ? 'serve-sheet' : 'serve'}" data-source="${r.source}" data-license="${r.ask && r.license}">Serve</button><button data-act="serve-sheet" data-source="${r.source}" data-license="${r.ask && r.license}" aria-label="Options for ${r.name}" title="GPUs, port and checks">⋯</button></div>`));
  $('readyEmpty').hidden = list.length > 0;
  $('readyEmpty').textContent = !S.catalog ? 'Reading the catalog…' : S.catalog.error ? `The catalog did not answer: ${S.catalog.error}` : 'Nothing fits this GPU yet. Build one.';
}

// ── Sheets ──────────────────────────────────────────────────────────────
function sheet(title, about, body) {
  $('sheetTitle').textContent = title; $('sheetAbout').textContent = about; $('sheetAbout').hidden = !about;
  $('sheetBody').innerHTML = esc(body);
  if (!$('sheet').open) $('sheet').showModal();
  return $('sheetBody');
}
const strip = html`<p class="job-error" id="sheetError" role="alert" hidden></p>`;
// preview keeps the very command a form will run on the button that copies it.
function preview(button, read) {
  let wanted = 0, timer;
  return () => {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      const mine = ++wanted, r = await api('command', read()).catch(e => ({ error: e.message }));
      if (mine !== wanted) return;
      button.dataset.command = r.command || ''; button.title = r.command || r.error; button.disabled = !r.command;
    }, 120);
  };
}
function submit(form, read) {
  form.addEventListener('submit', async e => {
    e.preventDefault();
    const button = form.querySelector('.primary');
    button.disabled = true;
    try { const r = read(); await (r.kind === 'up' ? serve(r) : run(r)); if ($('sheetBody').contains(form)) $('sheet').close(); } catch (err) { $('sheetError').hidden = false; $('sheetError').textContent = err.message; }
    button.disabled = false;
  });
}
const serve = async request => {
  const { source } = request, here = S.storage?.snapshots.find(s => s.dir === source);
  const row = S.catalog?.rows?.find(r => r.fits && r.model === source), download = !source.startsWith('/') && row?.status !== 'pulled';
  const j = await claim(request, here?.ranks || parseInt(row?.platform) || 1, here ? nameOf(here) : row?.title || source, download && (row ? `${row.gib.toFixed(0)} GiB` : true));
  if (j) notice(`Starting ${j.title}`);
};
// claim runs a job that needs GPUs, in the place of what holds them when too
// few are free. It returns no job when it has to ask first.
async function claim(request, need, name, download) {
  await poll();
  const enough = () => S.live.gpus.filter(g => !g.busy).length >= need;
  if (request.gpus || enough() || S.live.gpus.length < need) return run(request);
  const list = S.live.instances, build = request.kind === 'build';
  if (!list.length) {
    const job = jobsOf(['build', 'up']).find(j => j.state === 'running');
    throw new Error(job ? `The GPU is busy: ${verbs[job.kind].toLowerCase()} ${job.title}` : 'The GPU is busy with a program that warmctl did not start');
  }
  const body = sheet(`Replace ${list.length > 1 ? 'a model' : list[0].id}?`, `The GPU is busy. ${name} ${download ? `downloads${download === true ? '' : ` ${download}`} first, then ` : ''}${build ? 'builds' : 'serves'} in its place.`,
    html`<form class="stack">${list.length > 1 && html`<div class="ctrl"><label>Stop</label><select name="stop">${list.map(i => html`<option>${i.id}</option>`)}<option value="">all</option></select></div>`}
      <div class="foot"><button type="button" data-act="sheet-close">Keep</button><button class="primary">Replace</button></div></form>`);
  body.firstElementChild.addEventListener('submit', e => {
    e.preventDefault();
    const one = list.length > 1 ? e.target.elements.stop.value : list[0].id;
    $('sheet').close(); location.hash = build ? 'build' : 'serve';
    attempt(() => replace(request, list.filter(i => !one || i.id === one), download, enough));
  });
}
const wait = ms => new Promise(r => setTimeout(r, ms));
// replace downloads before it stops anything: what serves goes on until then.
async function replace(request, old, download, enough) {
  if (download) {
    const { id } = await api('jobs', { kind: 'pull', source: request.source, plain_http: !!request.plain_http });
    let j;
    do { await wait(1000); await poll(); j = S.live.jobs.find(j => j.id === id); } while (j?.state === 'running');
    if (j?.state !== 'done') return; // its card says why
    refresh(true);
  }
  for (const i of old) if (S.live.instances.some(now => now.id === i.id)) await api(`instances/${encodeURIComponent(i.id)}/stop`, {});
  for (let n = 0; !enough(); n++) {
    if (n > 90) throw new Error(`${old.map(i => i.id).join(', ')} stopped, but the GPU is not free yet`);
    await wait(700); await poll();
  }
  await run(request);
}
function serveSheet(source = '', license = '') {
  const gpus = S.live.gpus;
  const body = sheet('Serve', '', html`<form class="stack">
    <div class="ctrl"><label>Snapshot</label><input name="source" value="${source}" placeholder="/path or oci://registry/repo:tag" spellcheck="false" required></div>
    <div class="ctrl"><label>GPUs</label><div class="chips inline">${gpus.map(g => html`<button type="button" data-gpu="${g.index}" aria-pressed="false" ${g.busy ? 'disabled' : ''} title="${g.name}${g.busy ? ', busy' : ''}">${g.index}</button>`)}</div></div>
    <div class="fields three"><div class="ctrl"><label>Open to</label><select name="from"><option value="127.0.0.1">this host</option><option value="0.0.0.0">the network</option></select></div><div class="ctrl"><label>Port</label><input name="port" type="number" min="1" max="65535" placeholder="auto"></div><div class="ctrl"><label>Name</label><input name="id" placeholder="auto" spellcheck="false"></div></div>
    <div class="note" id="openNote" hidden>The API has no password. Put a firewall in front.</div>
    <div class="inline checks"><label class="check"><input type="checkbox" name="accept_license"><span>Accept ${license || 'the license'}</span></label><label class="check" title="Serve even if the check answer differs from the snapshot’s"><input type="checkbox" name="no_verify"><span>Skip the check</span></label><label class="check"><input type="checkbox" name="plain_http"><span>Plain HTTP registry</span></label></div>
    ${strip}<div class="foot"><button type="button" class="plain" data-act="copy-command" id="sheetCommand">Copy command</button><button class="primary">Serve</button></div></form>`);
  const form = body.firstElementChild, f = form.elements;
  const read = () => {
    const host = f.from.value, p = f.port.value;
    return { kind: 'up', source: f.source.value, id: f.id.value, gpus: [...form.querySelectorAll('[data-gpu][aria-pressed=true]')].map(b => b.dataset.gpu).join(','), listen: p || host !== '127.0.0.1' ? `${host}:${p || 8000}` : '', accept_license: f.accept_license.checked, no_verify: f.no_verify.checked, plain_http: f.plain_http.checked };
  };
  const show = preview($('sheetCommand'), read);
  form.addEventListener('input', () => { $('openNote').hidden = f.from.value !== '0.0.0.0'; show(); });
  form.querySelectorAll('[data-gpu]').forEach(b => b.addEventListener('click', () => { b.setAttribute('aria-pressed', b.getAttribute('aria-pressed') !== 'true'); show(); }));
  submit(form, read); show();
}
function copySheet(source, name, kinds) {
  const about = { push: '', mirror: '', compress: 'A zstd copy, for network storage' };
  const body = sheet(kinds.length > 1 ? `Push ${name}` : `${kinds[0][0].toUpperCase()}${kinds[0].slice(1)} ${name}`, about[kinds[0]], html`<form class="stack">
    <div class="ctrl"><label>${kinds[0] === 'compress' ? 'New directory' : 'To'}</label><input name="to" required spellcheck="false" value="${kinds[0] === 'compress' ? source.replace(/\/$/, '') + '-zstd' : ''}" placeholder="${kinds[0] === 'mirror' ? 'oci://harbor.acme/warmctl or /mnt/shared/warmctl' : 'oci://registry/repo:tag or dir:/mnt/shared/snaps/'}"></div>
    ${kinds[0] === 'mirror' && html`<label class="check"><input type="checkbox" name="all_platforms"><span>For every GPU</span></label>`}
    ${kinds[0] !== 'compress' && html`<label class="check"><input type="checkbox" name="plain_http"><span>Plain HTTP registry</span></label>`}
    ${strip}<div class="foot"><button type="button" class="plain" data-act="copy-command" id="sheetCommand">Copy command</button><button class="primary">${kinds[0][0].toUpperCase() + kinds[0].slice(1)}</button></div></form>`);
  const form = body.firstElementChild, f = form.elements;
  const read = () => ({ kind: kinds[0], source, id: name, to: f.to.value, all_platforms: !!f.all_platforms?.checked, plain_http: !!f.plain_http?.checked });
  const show = preview($('sheetCommand'), read);
  form.addEventListener('input', show); submit(form, read); show();
}
function tokenSheet() {
  const has = S.host?.hf_token;
  const body = sheet('Hugging Face token', has === 'host' ? 'This host has one. Another replaces it until the console stops.' : 'Kept in memory until the console stops.', tokenForm(has === 'console'));
  body.querySelector('form').addEventListener('submit', () => $('sheet').close());
}
const tokenForm = clear => html`<form class="token-form inline"><input type="password" name="token" placeholder="hf_…" aria-label="Hugging Face token" autocomplete="off" style="flex:1"><button class="primary">Save</button>${clear && html`<button class="plain" name="clear">Forget it</button>`}</form>`;
function confirmSheet(title, about, verb, fn) {
  const body = sheet(title, about, html`<div class="sheet-foot"><button data-act="sheet-close">Keep</button><button class="danger" id="confirmYes">${verb}</button></div>`);
  body.querySelector('#confirmYes').addEventListener('click', () => { $('sheet').close(); attempt(fn); });
}

// ── Build ───────────────────────────────────────────────────────────────
// The registry names its models without their makers.
const makers = [[/^qw/, 'Qwen'], [/^deepseek/, 'deepseek-ai'], [/^gemma/, 'google'], [/^gpt-oss/, 'openai'], [/^llama/, 'meta-llama'], [/^(mi|de|magi)stral|^ministral/, 'mistralai'],
  [/^glm/, 'zai-org'], [/^kimi/, 'moonshotai'], [/^minimax/, 'MiniMaxAI'], [/nemotron/, 'nvidia'], [/^t-(lite|pro)/, 't-tech'], [/^yandexgpt/, 'yandex']];
const makerOf = model => makers.find(([re]) => re.test(model))?.[1] || '';
const chips = { Qwen: 'Qwen', 'deepseek-ai': 'DeepSeek', google: 'Google', openai: 'OpenAI', 'meta-llama': 'Meta', mistralai: 'Mistral' };
const typed = () => $('searchForm').elements.q.value.trim().replace(/^hf:\/\//, '').replace(/^https:\/\/huggingface\.co\//, '').replace(/\/$/, '');

let searching = 0;
async function search(more) {
  const mine = ++searching, list = $('found').closest('.hf-list');
  const ask = new URLSearchParams({ q: typed(), author: S.author, all: S.all ? 1 : '', fits: S.fits ? 1 : '', cursor: more ? S.next : '' });
  S.searched = true; list.classList.add('busy');
  let r;
  try { r = await api('hf/search?' + ask); } catch (e) { r = { models: [], next: '', error: e.message }; }
  if (mine !== searching) return;
  const had = new Set(more ? S.found.map(f => f.id) : []);
  S.found = [...more ? S.found : [], ...r.models.filter(f => !had.has(f.id))]; S.next = r.next; S.searchError = r.error;
  list.classList.remove('busy');
  if (!more) list.scrollTop = 0;
  drawFound();
}
const moreFound = () => { if (S.next && S.source === 'hub' && !$('found').closest('.busy')) search(true); };
let typing;
$('searchForm').addEventListener('input', e => {
  clearTimeout(typing);
  typing = setTimeout(search, 300);
  drawFound();
  if (e.inputType === 'insertFromPaste') inspectTyped();
});
$('found').closest('.hf-list').addEventListener('scroll', e => { const l = e.target; if (l.scrollHeight - l.scrollTop - l.clientHeight < 300) moreFound(); });
// inspectTyped opens a model named in full, whatever the search makes of it.
function inspectTyped() { const q = typed(); if (/^[\w.-]+\/[\w.-]+$/.test(q)) inspect('hf://' + q); }

const modelRow = (source, org, name, about, note, side, dot) => html`<tr class="${S.model?.source === source && 'on'}" data-act="inspect" data-source="${source}"><td><div class="who">${logo(org, name)}<div><button class="link-btn" title="${about}">${name}</button><small>${org}${note}</small></div></div></td>
  ${side}<td class="fits">${dot}</td></tr>`;
function drawFound() {
  $('chips').hidden = S.source === 'dir';
  put($('chips'), html`${Object.entries(chips).map(([org, name]) => html`<button type="button" class="chip" data-act="author" data-to="${org}" aria-pressed="${S.author === org}">${logo(org, name)}${name}</button>`)}<button type="button" class="chip end" data-act="only-fits" aria-pressed="${S.fits}" title="Only models that fit this host"><span class="dot good"></span>Fits</button><button type="button" class="chip" data-act="all-types" aria-pressed="${S.all}" title="Also embeddings, speech and GGUF">All types</button>`);
  if (S.source === 'dir') {
    const have = (S.storage?.models || []).filter(m => m.complete);
    put($('found'), have.length ? have.map(m => { const [org, name] = m.repo.includes('/') ? m.repo.split('/') : ['', m.repo]; return modelRow(m.dir, org, name, m.dir, '', html`<td class="num"></td><td class="num">${gib(m.bytes)}</td>`, ''); }) : html`<tr><td class="muted">No model on this host</td></tr>`);
    return;
  }
  const q = typed().toLowerCase().split('/').pop();
  const ready = (S.catalog?.rows || []).filter(r => r.fits && (!S.author || makerOf(r.model) === S.author) && `${r.title} ${r.model}`.toLowerCase().includes(q));
  put($('found'), html`${ready.length > 0 && html`<tr class="group"><td colspan="4">Ready, no build</td></tr>${ready.map(r => html`<tr><td><div class="who">${logo(makerOf(r.model), r.title || r.model)}<div><strong title="${r.model}, ${r.license}">${r.title || r.model}</strong><small>${makerOf(r.model)}</small></div></div></td><td class="num">${r.gib.toFixed(0)} GiB</td>
      <td colspan="2" class="num"><button class="go" data-act="${r.gated && !r.accepted ? 'serve-sheet' : 'serve'}" data-source="${r.model}" data-license="${r.gated && !r.accepted && r.license}">Serve</button></td></tr>`)}<tr class="group"><td colspan="4">${typed() || S.author ? 'Hugging Face' : 'Trending'}</td></tr>`}
    ${S.found.map(f => { const [org, name] = f.id.split('/'); return modelRow('hf://' + f.id, name ? org : '', name || org, `${f.id}, ${count(f.downloads)} downloads a month`, f.gated ? ', gated' : '', html`<td class="num">${f.params > 0 && params(f.params)}</td><td class="num">${f.weights > 0 && html`<span title="Weights, an estimate">≈ ${gib(f.weights)}</span>`}</td>`,
      f.fits !== null && html`<span class="dot ${f.fits ? 'good' : 'none'}" title="${f.fits ? f.parallel > 1 ? `Fits on ${f.parallel} GPUs` : 'Fits' : 'Does not fit'}"></span>`); })}
    ${S.searchError ? html`<tr><td colspan="4" class="job-error">${S.searchError}</td></tr>` : S.next ? html`<tr><td colspan="4"><button type="button" class="plain" data-act="more">More</button></td></tr>` : !S.found.length && S.searched && !$('found').closest('.busy') && html`<tr><td colspan="4" class="muted">${S.fits ? 'Nothing that fits' : 'Nothing found'}</td></tr>`}`);
}
let inspecting = 0;
async function inspect(source) {
  const mine = ++inspecting;
  S.model = { source, loading: true }; drawFound(); drawModel();
  let m;
  try { m = await api('model?source=' + encodeURIComponent(source)); } catch (e) { m = { source, error: e.message }; }
  if (mine !== inspecting) return;
  S.model = m;
  if (!m.error) {
    const f = $('buildForm').elements;
    f.output.value = m.output.split('/').pop();
    f.gpus.value = m.plan.fits && m.plan.parallel > 1 ? m.plan.gpus : '';
    f.parallel.value = m.plan.parallel > 1 ? m.plan.parallel : '';
    f.context.value = '';
  }
  drawFound(); drawModel(); buildPreview();
  $('chosen').scrollIntoView({ block: 'nearest', behavior: 'smooth' }); // on a phone it is below the list
}
function drawModel() {
  const m = S.model, el = $('detail');
  $('buildForm').hidden = !m || m.loading || !!m.error || !!m.needs_token;
  if (!m) return put(el, html`<p class="empty">Choose a model</p>`);
  if (m.loading) return put(el, html`<p class="empty">Reading ${m.source}…</p>`);
  if (m.error) return put(el, html`<div class="note bad"><span>${m.error}</span></div>`);
  const c = m.config, p = m.plan;
  const fact = (name, value) => value ? html`<div><span>${name}</span><strong>${value}</strong></div>` : '';
  const [org, name] = m.repo.includes('/') ? m.repo.split('/') : ['', m.repo];
  put(el, html`<div class="who big">${logo(org, name)}<div><h3 title="${m.local || m.commit}">${name}</h3><small>${org ? html`<a href="https://huggingface.co/${m.repo}" target="_blank" rel="noopener noreferrer">${org} ↗</a>` : m.local}</small></div></div>
    ${m.needs_token && html`<div class="note bad">${m.refusal}${tokenForm(false)}</div>`}
    ${m.bytes > 0 && html`<div class="facts">${fact(m.local ? 'On disk' : 'Download', gib(m.bytes))}${fact('Context', c.context && count(c.context))}${fact('Weights', c.quantization || c.dtype)}</div>
    <div class="fit"><div><strong>${p.fits ? p.parallel > 1 ? `Needs ${p.parallel} GPUs` : 'Fits' : 'Does not fit'}</strong>${p.have > 0 && html`<span title="Weights and the engine, an estimate">${gib(p.need)} / ${gib(p.have)}${p.parallel > 1 ? ' each' : ''}</span>`}</div>
    ${p.have > 0 && html`<div class="meter ${!p.fits && 'over'}"><i style="width:${Math.min(100, 100 * p.need / p.have).toFixed(0)}%"></i></div>`}</div>`}`);
  const f = $('buildForm').elements;
  f.context.placeholder = c.context || 'auto';
}
function readBuild() {
  const f = $('buildForm').elements, flags = [];
  if (+f.parallel.value > 1) flags.push('--tensor-parallel-size', f.parallel.value);
  if (f.context.value) flags.push('--max-model-len', f.context.value);
  const m = S.model;
  return { kind: 'build', source: m && !m.loading && !m.error ? m.local || m.source : '', output: f.output.value, gpus: f.gpus.value, to: f.to.value, compress: f.compress.checked, plain_http: f.plain_http.checked, vllm: [...flags, f.extra.value].join(' ').trim() };
}
// indices reads "0-3,6".
const indices = s => s.split(',').flatMap(p => { const [a, b = a] = p.split('-').map(Number); return Number.isInteger(a) && Number.isInteger(b) && b - a < 64 ? Array.from({ length: Math.max(0, b - a + 1) }, (_, i) => a + i) : []; });
function buildNotes() {
  const m = S.model, f = $('buildForm').elements, notes = [];
  let stop = !m || m.loading || !!m.error;
  const bad = text => { notes.push(html`<div class="note bad">${text}</div>`); stop = true; };
  const warn = text => notes.push(html`<div class="note">${text}</div>`);
  if (!stop) {
    const gpus = S.live.gpus, chosen = f.gpus.value.trim() ? indices(f.gpus.value).map(i => gpus.find(g => g.index === i)) : gpus.filter(g => !g.busy).slice(0, +f.parallel.value || 1);
    const ranks = +f.parallel.value || 1;
    if (m.needs_token) stop = true;
    if (f.compress.checked && f.to.value.trim()) bad('Compress or push, not both.');
    if (m.exists && f.output.value === m.output.split('/').pop()) bad('This name is taken.');
    if (chosen.some(g => !g)) bad('This host has no such GPU.');
    else {
      if (chosen.length < ranks) warn(chosen.length ? `Needs ${plural(ranks, 'GPU')}, ${chosen.length} chosen or free.` : S.live.instances.length ? `The GPU serves ${S.live.instances.map(i => i.id).join(', ')}. Build asks before it stops it.` : 'No GPU is free.');
      if (chosen.some(g => g.busy)) warn('A chosen GPU is busy.');
      if (ranks === 1 && chosen.length === 1 && chosen[0].fabric) warn('This GPU is on an NVLink fabric: the snapshot will not restore on 1-GPU hosts.');
    }
    if (!m.plan.fits && m.plan.reason) warn(`${m.plan.reason}.`);
    if (!m.local && m.disk_free && m.bytes * 2.2 > m.disk_free) warn(`Takes about ${gib(m.bytes * 2.2)} of disk, ${gib(m.disk_free)} free.`);
  }
  put($('buildNotes'), notes);
  $('buildButton').textContent = m && !m.local && !m.error ? 'Download & Build' : 'Build';
  return stop;
}
const showBuild = preview($('buildCommand'), readBuild);
function buildPreview() {
  const stop = buildNotes();
  $('buildButton').disabled = stop;
  if (S.model && !S.model.loading && !S.model.error) showBuild(); else $('buildCommand').disabled = true;
}
function setSource(to) {
  S.source = to;
  press('source', to);
  $('searchForm').hidden = to !== 'hub'; $('dirForm').hidden = to !== 'dir';
  drawFound();
}
function buildDir(dir) { location.hash = 'build'; setSource('dir'); $('dirInput').value = dir; inspect(dir); }

// ── Storage ─────────────────────────────────────────────────────────────
function drawStorage() {
  const st = S.storage;
  if (!st) return;
  const g = st.garbage;
  $('gcButton').hidden = !g.loose;
  $('gcButton').textContent = `Clean ${gib(g.bytes)}`;
  press('snapFilter', S.filter);
  drawDisk();
  const local = st.snapshots.map(s => ({ key: s.dir, local: s, text: `${nameOf(s)} ${s.model} ${s.dir}` }));
  const remote = (S.catalog?.rows || []).map(c => ({ key: 'catalog:' + c.model + c.tag, remote: c, text: `${c.model} ${c.title} ${c.tag}` }));
  const q = $('snapSearch').value.toLowerCase();
  const list = [...local.filter(r => S.filter !== 'fits' || !r.local.reason), ...S.filter === 'local' ? [] : remote.filter(r => S.filter === 'all' || r.remote.fits)].filter(r => r.text.toLowerCase().includes(q));
  sync($('snapshots'), list, r => r.key, row, (el, r) => r.local ? drawLocal(el, r.local) : drawRemote(el, r.remote));
  $('snapEmpty').hidden = list.length > 0;
  $('snapEmpty').textContent = S.filter !== 'local' && S.catalog?.error ? `The catalog did not answer: ${S.catalog.error}` : !S.catalog ? 'Reading the catalog…' : 'Nothing here';
  sync($('models'), st.models, m => m.dir, row, (el, m) => put(el.firstElementChild, html`<strong title="${m.dir}">${m.repo}</strong><span class="side">${gib(m.bytes)}</span>
    <div class="actions">${m.complete ? html`<button class="go" data-act="build-dir" data-dir="${m.dir}">Build</button>` : html`<button class="go" data-act="pull" data-source="hf://${m.repo}">Resume</button>`}<button data-act="delete-model" data-dir="${m.dir}" data-name="${m.repo}">Delete</button></div>`));
  $('modelsPanel').hidden = !st.models.length;
  // Of the models on disk, the build offers those that are whole.
  if (S.source === 'dir' && S.view === 'build') drawFound();
}
function drawLocal(el, s) {
  const name = nameOf(s), d = html`data-source="${s.dir}" data-name="${name}"`;
  put(el.firstElementChild, html`<div class="name"><span class="dot ${s.reason ? '' : 'good'}" title="${s.reason || 'on disk'}"></span><strong title="${s.dir}">${name}</strong></div><span class="from">${s.platform.replace(/-\d+\.\d+.*$/, '')}</span><span class="side">${gib(s.stored)}</span>
    <div class="actions">${!s.reason && html`<button class="go" data-act="serve" ${d}>Serve</button>`}<button data-act="snapshot" aria-label="Details of ${name}">⋯</button></div>`);
  const drawer = el.querySelector('.drawer');
  if (drawer) put(drawer, html`${s.reason && html`<div class="note">${s.reason}</div>`}<div class="facts"><div><span>Driver</span><strong>${s.driver}</strong></div><div><span>vLLM</span><strong>${s.vllm}</strong></div><div><span>GPUs</span><strong>${s.ranks}</strong></div><div><span>Built</span><strong>${new Date(s.created).toLocaleDateString()}</strong></div></div><small><code>${s.dir}</code></small>
    <div class="inline"><button data-act="verify" ${d}>Verify</button>${!s.encoded && html`<button data-act="push" ${d}>Push</button><button data-act="compress" ${d}>Compress</button>`}<button data-act="manifest" ${d}>Manifest</button><button data-act="delete-snapshot" ${d}>Delete</button></div>`);
}
function drawRemote(el, c) {
  const d = html`data-source="${c.model}:${c.tag}" data-name="${c.model}"`;
  put(el.firstElementChild, html`<div class="name"><span class="dot none" title="${c.status}"></span><strong title="${c.model}:${c.tag}">${c.title || c.model}</strong></div><span class="from">${c.platform}</span><span class="side">${c.gib.toFixed(1)} GiB</span>
    <div class="actions">${c.fits && c.status !== 'pulled' && html`<button class="go" data-act="pull" ${d}>Pull</button>`}<button data-act="mirror" data-source="${c.model}" data-name="${c.model}">Mirror</button></div>`);
}
function drawDisk() {
  const st = S.storage, h = S.host;
  if (!h || !h.disk_size) return;
  const snaps = st.snapshots.reduce((n, s) => n + s.stored, 0), models = st.models.reduce((n, m) => n + m.bytes, 0), loose = st.garbage.bytes;
  const parts = [['Snapshots', snaps], ['Models', models], ['Unused', loose], ['Other', Math.max(0, h.disk_size - h.disk_free - snaps - models - loose)]];
  put($('disk'), html`<div class="disk-bar">${parts.map(([name, n], i) => n > 0 && html`<i class="k${i + 1}" style="width:${(100 * n / h.disk_size).toFixed(2)}%" title="${name}: ${gib(n)}"></i>`)}</div>
    <ul class="legend">${parts.map(([name, n], i) => html`<li><span class="key block k${i + 1}"></span>${name}<b>${gib(n)}</b></li>`)}<li><span class="key block"></span>Free<b>${gib(h.disk_free)}</b></li></ul>`);
}

// ── Host ────────────────────────────────────────────────────────────────
const checkRow = c => html`<div class="checkrow"><span><i class="dot ${{ ok: 'good', warn: 'serious', fail: 'bad' }[c.status]}"></i>${c.name}</span><span>${c.detail}</span>${c.fix && command(c.fix)}</div>`;
const fixAll = h => h.checks.filter(c => c.fix).length > 1 && html`<div class="pad"><div class="command"><code>${h.fix}</code><button type="button" class="primary" data-act="copy-near">Copy fix command</button></div></div>`;
function drawHost() {
  const h = S.host;
  if (!h) return;
  const fails = h.checks.filter(c => c.status === 'fail').length, warns = h.checks.filter(c => c.status === 'warn').length;
  if (fails) $('checksFold').open = true;
  put($('checksBadge'), fails ? pill('bad', `${fails} failed`) : warns ? pill('serious', plural(warns, 'warning')) : pill('good', 'All passed'));
  put($('checks'), h.checks.map(checkRow));
  put($('fixAll'), html`${fixAll(h)}${h.fix.includes('restart docker') && html`<small>Restarts Docker and the containers that run now.</small>`}`);
  put($('hardware'), [...h.hardware].sort((a, b) => b.here - a.here).map(r => html`<tr class="${r.here && 'here'}"><td>${short(r.name)}</td><td><code>${r.id}</code></td><td class="num">${(r.memory_mib / 1024).toFixed(0)} GiB</td></tr>`));
  const net = !/^(127\.|localhost|\[::1\])/.test(h.listen), p = port(h.listen);
  put($('accessBadge'), html`${pill('good', 'Token required')}${net && !h.tls && pill('serious', 'Not encrypted')}`);
  put($('access'), html`${command(`ssh -N -L ${p}:127.0.0.1:${p} ${target()}`)}${command(`Authorization: Bearer $(sudo cat ${h.state_dir}/ui/token)`)}
    ${net && !h.tls && html`<div class="note">The token crosses the network in the clear. Use --tls-cert and --tls-key, or the tunnel.</div>`}`);
  const kv = (k, v) => html`<div><dt>${k}</dt><dd>${v}</dd></div>`;
  put($('paths'), html`${kv('Registry', html`<code>${h.registry}</code>`)}${h.mirrors?.length > 0 && kv('Mirrors', h.mirrors.join(', '))}${h.cache && kv('Shared cache', html`<code>${h.cache}</code>`)}${kv('State', html`<code>${h.state_dir}</code>`)}${kv('Version', h.version)}<div><dt></dt><dd><button type="button" data-act="ping">Ping</button></dd></div>`);
}
function drawGPUs() {
  put($('gpus'), S.live.gpus.length ? S.live.gpus.map(g => html`<tr><td><span class="dot ${!g.busy && 'good'}" title="${g.busy ? 'busy' : 'free'}"></span></td><td>${g.index}</td><td>${short(g.name)}</td><td class="muted">${g.driver}${g.fabric && ', NVLink'}</td><td class="num">${gib(g.used_mib * 2 ** 20)} / ${gib(g.memory_mib * 2 ** 20)}</td><td class="num">${g.util}%</td></tr>`) : html`<tr><td>${S.live.gpu_error || 'No GPU on this host'}</td></tr>`);
  put($('hostRange'), rangeButtons(S.range, 'host-range'));
}
let hostCharts;
function drawHostCharts() {
  hostCharts ||= charts($('hostCharts'), [
    { title: 'Memory', unit: 'bytes', series: { used: 'used', free: 'free' }, stack: true, whole: true },
    { title: 'Load', unit: 'pct', series: { util: 'Load' }, full: 100 },
    { title: 'Power', unit: 'watts', series: { power: 'Power' }, wide: true },
  ]);
  hostCharts.draw(S.history.host);
}

// ── Polling ─────────────────────────────────────────────────────────────
let over = null, polling = null;
function poll() {
  polling ||= (async () => {
    try {
      S.live = await api('live');
      const ended = S.live.jobs.filter(j => j.state !== 'running').map(j => j.id).join();
      const changed = over !== null && ended !== over;
      over = ended;
      draw();
      if (changed) refresh(true);
    } catch (e) { if (!$('app').hidden) notice(e.message === 'Failed to fetch' ? 'The console does not answer. Instances go on without it; start warmctl ui again.' : e.message, true); }
    polling = null;
  })();
  return polling;
}
async function refresh(fresh) {
  const some = fresh ? '?fresh=1' : '';
  await Promise.all([
    api('host' + some).then(h => { S.host = h; draw(); }),
    api('storage').then(s => { S.storage = s; draw(); }),
    api('stars').then(({ stars: n }) => { $('stars').hidden = !n; $('stars').textContent = count(n); $('github').setAttribute('aria-label', `warmctl on GitHub${n ? ', ' + plural(n, 'star') : ''}`); }),
    api('catalog' + some).then(c => { S.catalog = c; draw(); }),
  ].map(p => p.catch(e => notice(e.message, true))));
}
function draw() {
  if (!S.live) return;
  if (S.host) {
    const fails = S.host.checks.some(c => c.status === 'fail');
    $('navHost').hidden = !fails; $('hostPill').hidden = false;
    put($('hostPill'), html`<span class="dot ${fails ? 'bad' : 'good'}"></span><code>${S.host.name}</code>`);
    $('tokenButton').textContent = S.host.hf_token ? 'HF token ✓' : 'HF token';
  }
  drawJobs();
  if (S.view === 'serve') drawServe();
  if (S.view === 'storage' || S.view === 'build') drawStorage();
  if (S.view === 'build') { drawFound(); if (S.model && !S.model.loading) buildNotes(); }
  if (S.view === 'host') { drawHost(); drawGPUs(); }
}
function route() {
  const to = location.hash.slice(1);
  if (to !== S.view) scrollTo(0, 0);
  S.view = ['serve', 'build', 'storage', 'host'].includes(to) ? to : 'serve';
  document.querySelectorAll('.view').forEach(v => { v.hidden = v.id !== 'view-' + S.view; });
  document.querySelectorAll('nav a').forEach(a => a.hash === '#' + S.view ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  if (S.view === 'build' && !S.searched) { search(); drawModel(); buildPreview(); }
  draw();
  if (S.live) readHistory().catch(() => {});
}

// ── Actions ─────────────────────────────────────────────────────────────
const press = (id, to) => $(id).querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', b.dataset.to === to));
async function copy(text, button) {
  try { await navigator.clipboard.writeText(text); } catch {
    // Clipboard access needs HTTPS or localhost.
    const t = document.createElement('textarea');
    t.value = text; (button.closest('dialog') || document.body).append(t); t.select(); document.execCommand('copy'); t.remove();
  }
  const was = button.textContent;
  button.textContent = 'Copied'; setTimeout(() => { button.textContent = was; }, 1200);
}
function theme(to) {
  const light = to ? to === 'light' : matchMedia('(prefers-color-scheme: light)').matches;
  document.documentElement.dataset.theme = light ? 'light' : 'dark';
  press('theme', to);
}
const acts = {
  theme: d => { localStorage.theme = d.to; theme(d.to); },
  'notice-close': () => { $('notice').hidden = true; },
  'sheet-close': () => $('sheet').close(),
  'serve-sheet': d => serveSheet(d.source, d.license),
  'token-sheet': tokenSheet,
  serve: d => serve({ kind: 'up', source: d.source }),
  stop: d => confirmSheet(`Stop ${d.id}?`, 'Requests in flight finish first.', 'Stop', async () => { await api(`instances/${encodeURIComponent(d.id)}/stop`, {}); await poll(); }),
  cancel: async d => { await api(`jobs/${d.id}/cancel`, {}); await poll(); },
  dismiss: async d => { await api(`jobs/${d.id}/dismiss`, {}); await poll(); },
  'job-log': (d, b) => { const el = b.closest('.job'); el.wanted = !el.stream; if (!el.wanted) { el.close(); delete el.dataset.streaming; el.querySelector('.log').hidden = true; } draw(); },
  drawer: (d, b) => openDrawer(b.closest('.item'), d.tab),
  tab: (d, b) => { const el = b.closest('.item'); if (el.querySelector('.drawer').dataset.tab !== d.tab) openDrawer(el, d.tab); },
  'drawer-close': (d, b) => b.closest('.item').close(),
  range: (d, b) => { const el = b.closest('.item'); el.range = d.to; put(b.parentElement, rangeButtons(d.to, 'range')); drawMetrics(el, el.querySelector('[data-pane=metrics]')); },
  'host-range': d => { S.range = d.to; drawGPUs(); return readHistory(); },
  ask: (d, b) => ask(b.closest('.item')),
  author: d => { S.author = S.author === d.to ? '' : d.to; drawFound(); return search(); },
  'only-fits': () => { S.fits = !S.fits; localStorage.fits = S.fits ? 1 : ''; drawFound(); return search(); },
  'all-types': () => { S.all = !S.all; drawFound(); return search(); },
  more: moreFound,
  'copy-command': (d, b) => copy(d.command, b),
  'copy-near': (d, b) => copy(b.parentElement.querySelector('code, pre').textContent, b),
  source: d => setSource(d.to),
  inspect: d => inspect(d.source),
  'build-dir': d => buildDir(d.dir),
  filter: d => { S.filter = d.to; draw(); },
  ping: async () => { const p = await api('registry'); put($('ping'), p.error ? pill('bad', 'No answer', p.error) : pill('good', `HTTP ${p.status} in ${p.ms} ms`)); },
  gc: () => confirmSheet(`Clean ${gib(S.storage.garbage.bytes)}?`, 'Downloaded files that no snapshot uses.', 'Clean', () => run({ kind: 'gc' })),
  pull: d => run({ kind: 'pull', source: d.source }),
  verify: d => run({ kind: 'verify', source: d.source }).then(() => notice(`Verifying ${d.name}`)),
  push: d => copySheet(d.source, d.name, ['push']),
  mirror: d => copySheet(d.source, d.name, ['mirror']),
  compress: d => copySheet(d.source, d.name, ['compress']),
  snapshot: (d, b) => { const el = b.closest('.item'), open = el.querySelector('.drawer'); if (open) open.remove(); else { const n = document.createElement('div'); n.className = 'drawer'; el.append(n); draw(); } },
  manifest: async d => { const m = await api('manifest?dir=' + encodeURIComponent(d.source)); sheet(d.name, 'manifest.json', command(JSON.stringify(m, null, 2))); },
  'delete-snapshot': d => confirmSheet(`Delete ${d.name}?`, `${d.source}. This cannot be undone.`, 'Delete', async () => { await api('snapshots/delete', { dir: d.source }); await refresh(true); notice(`Deleted ${d.name}`); }),
  'delete-model': d => confirmSheet(`Delete ${d.name}?`, 'Snapshots built from it stay.', 'Delete', async () => { await api('models/delete', { dir: d.dir }); await refresh(true); notice(`Deleted ${d.name}`); }),
};
document.addEventListener('click', e => {
  const b = e.target.closest('[data-act]');
  if (!b) return;
  const act = acts[b.dataset.act];
  const result = attempt(async () => act(b.dataset, b));
  if (b.tagName === 'BUTTON' && ['serve', 'pull', 'verify', 'cancel', 'ping'].includes(b.dataset.act)) { b.disabled = true; result.finally(() => { b.disabled = false; }); }
});
document.addEventListener('submit', async e => {
  e.preventDefault();
  const f = e.target;
  if (f.id === 'searchForm') { clearTimeout(typing); search(); inspectTyped(); }
  if (f.id === 'dirForm') inspect(f.elements.dir.value.trim());
  if (f.id === 'buildForm') {
    $('buildButton').disabled = true;
    await attempt(async () => { const m = S.model, j = await claim(readBuild(), +f.elements.parallel.value || 1, m.repo.split('/').pop(), !m.local && gib(m.bytes)); if (j) { notice(`Building ${j.title}`); scrollTo({ top: 0, behavior: 'smooth' }); } });
    buildPreview();
  }
  if (f.classList.contains('token-form')) {
    const token = e.submitter?.name === 'clear' ? '' : f.elements.token.value;
    f.elements.token.value = '';
    await attempt(async () => { S.host.hf_token = (await api('hf/token', { token })).hf_token; draw(); if (S.model?.source) inspect(S.model.source); });
  }
  if (f.id === 'loginForm') login(f.elements.token.value);
});
$('buildForm').addEventListener('input', buildPreview);
$('snapSearch').addEventListener('input', draw);

// ── Start ───────────────────────────────────────────────────────────────
function showLogin(error) {
  $('app').hidden = true; $('login').hidden = false;
  $('loginError').hidden = !error; $('loginError').textContent = error || '';
}
async function login(token) {
  try { await api('login', { token: token.trim() }); } catch (e) { showLogin(e.message); return; }
  $('loginForm').reset();
  await start();
}
async function start() {
  const r = await fetch('api/live');
  if (r.status === 401) return showLogin();
  $('login').hidden = true; $('app').hidden = false;
  await poll();
  route();
  refresh();
}
setInterval(() => { if (!document.hidden && !$('app').hidden) poll(); }, 1500);
setInterval(() => { if (!document.hidden && !$('app').hidden) refresh(); }, 30000);
setInterval(() => { if (!document.hidden && !$('app').hidden) readHistory().catch(() => {}); }, 5000);
addEventListener('hashchange', route);
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => theme(localStorage.theme || ''));
theme(localStorage.theme || '');
setSource('hub');
{
  const token = /^#token=(\w+)$/.exec(location.hash);
  if (token) { history.replaceState(null, '', location.pathname); login(token[1]); } else start();
}
