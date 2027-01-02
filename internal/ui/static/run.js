'use strict';
// The page of one `warmctl up --web-ui`. That up streams its log and its
// state; when the engine serves, the page asks for the rest.

const S = { run: null, at: 0, log: [], read: [], view: 'chat', host: null, gpus: [], history: {}, talk: [], asking: null, bench: null, benches: [], load: { prompt: 1024, answer: 256 }, lost: false, fresh: false };
const views = ['chat', 'benchmark', 'metrics', 'host'];

// The API's GET; a POST here always streams (readEvents).
async function get(path) {
  const r = await fetch('api/' + path), out = await r.json();
  if (!r.ok) throw new Error(out.error);
  return out;
}

// ── The start ───────────────────────────────────────────────────────────
const stateOf = () => { const r = S.run; return !r ? 'start' : r.state === 'failed' ? 'failed' : r.state !== 'running' ? 'stopped' : r.serving ? 'ready' : 'start'; };
const model = () => S.run.snapshot?.model || S.run.command.split(' ')[2].split('/').pop();
const seconds = () => S.run.seconds + (stateOf() === 'start' ? (performance.now() - S.at) / 1000 : 0);
// The last stage begins when the engine serves and takes no time.
const steps = () => parts({ ...S.run, seconds: seconds() }).slice(0, -1);

function drawHead() {
  const now = stateOf(), name = model(), lost = S.lost && (now === 'ready' || now === 'start');
  const text = lost ? [`${name} does not answer`, 'bad'] : { start: [`Starting ${name}`, 'busy'], ready: [name, S.fresh && 'now'], failed: [`${name} did not start`, 'bad'], stopped: [`${name} stopped`, 'off'] }[now];
  const time = lost ? '' : now === 'start' ? seconds().toFixed(1) + ' s' : now === 'ready' ? `ready in ${span(S.run.seconds)}` : '';
  put($('head'), html`<h1 class="${text[1]}"><span>${text[0]} ${time && html`<span class="time">${time}</span>`}</span></h1><button type="button" class="cmd" data-act="copy" title="Copy">${S.run.command}</button>`);
  document.title = `${lost ? '!' : { start: Math.floor(seconds()) + ' s', ready: '✓', failed: '!', stopped: '■' }[now]} ${name}`;
  $('hostPill').hidden = false; $('hostName').textContent = S.run.host;
  $('hostDot').className = `dot ${lost || now === 'failed' ? 'bad' : now === 'ready' ? 'good' : 'none'}`;
}
function drawStart() {
  const now = stateOf();
  $('start').hidden = now === 'ready';
  if (now === 'ready') return;
  // The stages to come take their share of the bar: how long they take is
  // not known.
  const all = steps(), left = all.filter(p => p.s === null).length, rest = left ? seconds() * left / (all.length - left) : 0;
  const t = S.read.at(-1), first = S.read[0], reads = t?.text.startsWith('read '), speed = reads && t.done < t.total && t.at > first.at ? (t.done - first.done) / (t.at - first.at) * 1000 : 0;
  put($('startBody'), html`<div class="phases"><div class="phase-bar">${all.filter(p => p.s > 0).map(p => html`<i class="${p.on && 'on'}" style="flex-grow:${p.s.toFixed(2)}"></i>`)}<i class="rest" style="flex-grow:${rest.toFixed(2)}"></i></div>
      <ol>${all.map(p => html`<li class="${p.s === null ? 'wait' : p.on ? 'on' : ''}">${p.name}<b>${p.s !== null && span(p.s)}</b></li>`)}</ol></div>
    ${now === 'start' && t && html`<div class="read"><span>${t.text}${reads && S.run.snapshot?.share && ` from ${S.run.snapshot.share}`}</span><span>${speed > 0 && gib(speed) + '/s'}</span></div>`}
    ${S.run.error && html`<div class="job-error">${S.run.error}</div>`}${S.run.checks.filter(c => c.fix).map(c => command(c.fix))}`);
}
function drawLog() {
  for (const id of ['startLog', 'log']) {
    const el = $(id), low = el.scrollHeight - el.scrollTop - el.clientHeight < 30, text = S.log.join('\n');
    if (el.textContent !== text) { el.textContent = text; if (low) el.scrollTop = el.scrollHeight; }
  }
}
// again waits for the next up on this address. That has another token.
const again = () => setInterval(() => fetch('api/run').then(r => { if (r.ok || r.status === 401) location.reload(); }).catch(() => {}), 1000);
function follow() {
  const from = new EventSource('api/events');
  from.onopen = () => { S.log = []; S.lost = false; };
  from.onerror = () => { S.lost = true; if (from.readyState === EventSource.CLOSED) again(); if (S.run) drawHead(); else put($('head'), html`<h1 class="bad"><span>warmctl up does not answer</span></h1>`); };
  from.addEventListener('log', e => { S.log.push(...JSON.parse(e.data)); drawLog(); });
  const take = e => {
    const was = S.run && stateOf(), run = JSON.parse(e.data);
    if (S.run && S.run.id !== run.id) { location.reload(); return; } // another up on the same address
    S.run = run; S.at = performance.now();
    const t = run.task;
    if (t) {
      if (t.total !== S.read.at(-1)?.total) S.read = [];
      S.read = [...S.read, { ...t, at: S.at }].slice(-4);
    }
    if (stateOf() === was) { drawHead(); drawStart(); return; }
    S.fresh = was === 'start' && stateOf() === 'ready';
    route();
    if (stateOf() !== 'ready') return;
    readHistory();
    if (S.view === 'chat') $('ask').elements.q.focus({ preventScroll: true });
  };
  from.addEventListener('run', take);
  from.addEventListener('end', e => {
    take(e); from.close();
    again();
  });
}

// ── What the engine and the GPUs do ─────────────────────────────────────
async function readHistory() {
  if (stateOf() !== 'ready' || document.hidden) return;
  const [host, engine] = await Promise.all([get('history'), get('history/engine')]);
  S.history = { host, engine };
  drawTiles(); drawCharts();
}
function drawTiles() {
  // The other sections have the same in charts.
  $('tiles').hidden = stateOf() !== 'ready' || S.view !== 'chat';
  if ($('tiles').hidden) return;
  const host = S.history.host?.series || {}, speed = S.history.engine?.series.generated, used = latest(host.used), all = used + latest(host.free), load = latest(host.util);
  const tile = (name, value, of, line) => html`<div><span>${name}</span><strong>${value}${of && html`<small> ${of}</small>`}</strong>${line}</div>`;
  put($('tiles'), html`${tile('Tokens per second', count(latest(speed) || 0), '', spark(speed))}
    ${tile('GPU memory', used === null ? '–' : (used / 2 ** 30).toFixed(0), used !== null && `/ ${(all / 2 ** 30).toFixed(0)} GiB`, spark(host.used, all))}
    ${tile('GPU load', load === null ? '–' : units.pct(load), '', spark(host.util, 100))}
    ${tile('Started in', span(S.run.seconds), '', html`<div class="spark-bar">${phaseBar(S.run)}</div>`)}`);
}
const drawn = {};
function drawCharts() {
  const box = { metrics: ['engineCharts', engineCharts, S.history.engine], host: ['hostCharts', gpuCharts, S.history.host] }[S.view];
  if (!box || !box[2] || stateOf() !== 'ready') return;
  drawn[box[0]] ||= charts($(box[0]), box[1]);
  drawn[box[0]].draw(box[2]);
}
async function readHost() {
  if (stateOf() !== 'ready' || S.view !== 'host' || document.hidden) return;
  S.gpus = await get('gpus');
  drawHost();
}
function drawHost() {
  const now = stateOf(), list = now === 'ready' ? S.host?.checks || [] : S.run.checks, s = S.run.snapshot;
  const fails = list.filter(c => c.status === 'fail').length, warns = list.filter(c => c.status === 'warn').length;
  $('navHost').hidden = !fails;
  $('gpuPanel').hidden = now !== 'ready' || !S.gpus.length;
  put($('gpus'), S.gpus.map(g => html`<tr><td><span class="dot good"></span></td><td>${g.index}</td><td>${short(g.name)}</td><td class="muted">${g.driver}${g.fabric && ', NVLink'}</td><td class="num">${(g.used_mib / 1024).toFixed(0)} / ${gib(g.memory_mib * 2 ** 20)}</td><td class="num"><div class="load"><div class="meter"><i style="width:${g.util}%"></i></div>${g.util}%</div></td></tr>`));
  $('checksFold').hidden = !list.length;
  if (fails) $('checksFold').open = true;
  put($('checksBadge'), fails ? pill('bad', `${fails} failed`) : warns ? pill('serious', plural(warns, 'warning')) : pill('good', 'All passed'));
  put($('checks'), list.map(checkRow));
  $('snapFold').hidden = !s;
  if (!s) return;
  const kv = (k, v) => v && html`<div><dt>${k}</dt><dd>${v}</dd></div>`;
  put($('snapBadge'), html`<span class="muted">${gib(s.bytes)}</span>`);
  put($('snap'), html`${kv('Path', html`<code>${s.dir}</code>`)}${kv('Share', s.share)}${kv('Built for', `${s.gpus}× ${short(s.gpu)}${s.driver && ', driver ' + s.driver}`)}${kv('vLLM', s.vllm)}${kv('CUDA', s.cuda)}`);
}

// ── Chat ────────────────────────────────────────────────────────────────
async function ask(q) {
  const form = $('ask').elements, box = $('talk'), me = document.createElement('div'), it = document.createElement('div');
  me.className = 'me'; me.textContent = q; it.className = 'it';
  it.innerHTML = '<details class="thought" open hidden><summary>Thinking</summary><span></span></details><div class="text"></div><div class="speed"></div>';
  box.append(me, it);
  const thought = it.querySelector('details'), text = it.querySelector('.text'), down = () => { box.scrollTop = box.scrollHeight; };
  const fail = m => put(it.querySelector('.speed'), html`<span class="job-error">${m}</span>`);
  S.asking = new AbortController(); S.talk.push({ role: 'user', content: q });
  $('send').textContent = 'Stop'; $('send').classList.add('stop'); down();
  try {
    await readEvents('chat', { messages: S.talk, max_tokens: +form.max.value || 2048, temperature: +form.temp.value || 0 }, S.asking.signal, (event, v) => {
      if (event === 'thought') { thought.hidden = false; thought.lastChild.append(v); }
      if (event === 'text') { if (!text.firstChild) { thought.open = false; v = v.trimStart(); } if (v) text.append(v); }
      if (event === 'error') fail(v);
      if (event === 'done') put(it.querySelector('.speed'), html`<span><b>${v.ttft_ms.toFixed(0)} ms</b> first token</span>${v.tokens_per_second > 0 && html`<span><b>${v.tokens_per_second.toFixed(0)}</b> tok/s</span>`}<span>${plural(v.completion_tokens, 'token')}${v.finish === 'length' && ', cut'}</span>`);
      down();
    });
  } catch (e) { if (e.name !== 'AbortError') fail(e.message); }
  if (text.textContent) S.talk.push({ role: 'assistant', content: text.textContent }); else S.talk.pop();
  S.asking = null; $('send').textContent = 'Send'; $('send').classList.remove('stop');
}

// ── Benchmark ───────────────────────────────────────────────────────────
const users = [1, 4, 16, 64];
async function bench() {
  if (S.bench?.stop) { S.bench.stop.abort(); return; }
  const b = S.bench = { stop: new AbortController(), rows: [], load: { ...S.load }, at: new Date(), error: '' };
  drawBench();
  try {
    await readEvents('bench', b.load, b.stop.signal, (event, v) => {
      if (event === 'step') { b.rows = [...b.rows.filter(r => r.users !== v.users), v]; }
      if (event === 'error') b.error = v;
      if (event === 'end') S.benches.unshift(b);
      drawBench();
    });
  } catch (e) { if (e.name !== 'AbortError') b.error = e.message; }
  b.stop = null; b.rows = b.rows.filter(r => r.done);
  drawBench();
}
const kilo = n => n >= 1024 ? `${n / 1024}k` : String(n), whole = n => Math.round(n).toLocaleString('en');
function drawBench() {
  const b = S.bench, rows = b?.rows || [], done = rows.filter(r => r.done), most = Math.max(...rows.map(r => r.rate), 1) * 1.06;
  const choice = (name, key, list) => html`<label>${name}<span class="seg">${list.map(v => html`<button type="button" data-act="load" data-key="${key}" data-to="${v}" aria-pressed="${S.load[key] === v}" ${b?.stop ? new Raw('disabled') : ''}>${kilo(v)}</button>`)}</span></label>`;
  put($('benchOpts'), html`${choice('Prompt', 'prompt', [128, 1024, 8192])}${choice('Answer', 'answer', [128, 256, 1024])}`);
  $('run').textContent = b?.stop ? 'Stop' : 'Run'; $('run').classList.toggle('stop', !!b?.stop);
  const one = done.find(r => r.users === 1), peak = Math.max(...done.map(r => r.rate));
  const tile = (name, value, unit) => html`<div><span>${name}</span><strong>${value || '–'}${value && html`<small> ${unit}</small>`}</strong></div>`;
  put($('benchTop'), html`${tile('Peak', done.length > 0 && whole(peak), 'tok/s')}${tile('One user', one && one.each.toFixed(0), 'tok/s')}${tile('First token', one && (one.ttft_p50 * 1000).toFixed(0), 'ms')}${tile('Next token', one && (one.next_p50 * 1000).toFixed(1), 'ms')}`);
  $('benchError').hidden = !b?.error; $('benchError').textContent = b?.error || '';
  put($('benchRows'), users.map(u => {
    const r = rows.find(x => x.users === u), cell = f => html`<td class="num">${r?.done && f(r)}</td>`;
    return html`<tr class="${!r ? 'wait' : r.done ? '' : 'on'}"><td class="num">${u}</td><td><div class="measure"><div class="track">${r && html`<i style="width:${(100 * r.rate / most).toFixed(1)}%"></i>`}</div><b>${r && whole(r.rate)}</b></div></td>${cell(x => x.each.toFixed(0))}${cell(x => units.secs(x.ttft_p50))}${cell(x => units.secs(x.ttft_p95))}${cell(x => units.secs(x.next_p50))}</tr>`;
  }));
  $('navBench').hidden = !b?.stop; $('navBench').textContent = `${Math.max(rows.length, 1)}/${users.length}`;
  const older = S.benches.filter(x => x !== b);
  $('runsFold').hidden = !older.length;
  put($('runs'), older.map(x => html`<tr><td>${x.at.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}</td><td class="muted">${kilo(x.load.prompt)} in, ${kilo(x.load.answer)} out</td><td class="num">${whole(Math.max(...x.rows.map(r => r.rate)))} tok/s</td><td class="num">${units.secs(x.rows[0].ttft_p50)}</td></tr>`));
}

// ── Page ────────────────────────────────────────────────────────────────
function route() {
  if (!S.run) return;
  const to = location.hash.slice(1), ready = stateOf() === 'ready';
  S.view = views.includes(to) && (ready || to === 'host') ? to : 'chat';
  for (const v of views) $('view-' + v).hidden = v !== S.view || !ready && v !== 'host';
  document.querySelectorAll('nav a').forEach(a => {
    const v = a.hash.slice(1);
    a.toggleAttribute('aria-disabled', !ready && v !== 'host' && v !== 'chat');
    if (v === S.view) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  $('connect').disabled = !ready;
  drawHead(); drawStart(); drawLog(); drawTiles(); drawCharts(); drawBench(); drawHost();
  if (S.view === 'host') { readHost().catch(() => {}); if (ready) get('host').then(h => { S.host = h; drawHost(); }).catch(() => {}); }
}
function connect() {
  const at = new URL(S.run.serving), net = open(at.host), here = ['127.0.0.1', 'localhost'].includes(location.hostname) ? S.run.host : location.hostname;
  put($('sheetBody'), html`${!net && snippet('Tunnel', `ssh -N -L ${at.port}:127.0.0.1:${at.port} USER@${here}`)}${clients(`${at.protocol}//${net ? here : at.hostname}:${at.port}/v1`, model())}`);
  $('sheet').showModal();
}
const acts = {
  theme: d => { localStorage.theme = d.to; theme(d.to); }, connect, bench, close: () => $('sheet').close(),
  load: d => { S.load[d.key] = +d.to; S.bench = null; drawBench(); },
  copy: (d, b) => copy(S.run.command, b), 'copy-near': (d, b) => copy(b.parentElement.querySelector('code').textContent, b),
};
document.addEventListener('click', e => { const b = e.target.closest('[data-act]'); if (b) acts[b.dataset.act](b.dataset, b); });
$('ask').addEventListener('submit', e => {
  e.preventDefault();
  if (S.asking) { S.asking.abort(); return; }
  const q = e.target.elements.q, text = q.value.trim() || q.placeholder;
  q.value = ''; ask(text);
});
addEventListener('hashchange', route);
setInterval(() => { if (S.run && !S.lost && stateOf() === 'start') { drawHead(); drawStart(); } }, 100);
setInterval(() => { if (S.run) readHistory().catch(() => {}); }, 5000);
setInterval(() => { if (S.run) readHost().catch(() => {}); }, 2000);
$('loginForm').addEventListener('submit', e => { e.preventDefault(); login(e.target.elements.token.value); });
async function start() {
  const r = await fetch('api/run').catch(() => null);
  if (r?.status === 401) { showLogin(); $('loginForm').elements.token.focus(); return; }
  $('login').hidden = true; $('app').hidden = false;
  drawStars().catch(() => {});
  follow();
}
enter();
