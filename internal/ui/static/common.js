'use strict';
// What the console's page and the page of an up share.

const $ = id => document.getElementById(id);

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

// ── What both show ──────────────────────────────────────────────────────
const checkRow = c => html`<div class="checkrow"><span><i class="dot ${{ ok: 'good', warn: 'serious', fail: 'bad' }[c.status]}"></i>${c.name}</span><span>${c.detail}</span>${c.fix && command(c.fix)}</div>`;
const engineCharts = [
  { title: 'Tokens per second', unit: 'rate', series: { generated: 'out', prompt: 'in' } },
  { title: 'Requests', unit: 'count', series: { running: 'running', waiting: 'waiting' }, stack: true },
  { title: 'First token', unit: 'secs', series: { ttft_p50: 'p50', ttft_p95: 'p95' } },
  { title: 'Next token', unit: 'secs', series: { token_p50: 'p50', token_p95: 'p95' } },
  { title: 'KV cache', unit: 'pct', series: { kv: 'KV cache' }, full: 100 },
  { title: 'Whole request', unit: 'secs', series: { e2e_p50: 'p50', e2e_p95: 'p95' } },
];
const gpuCharts = [
  { title: 'Memory', unit: 'bytes', series: { used: 'used', free: 'free' }, stack: true, whole: true },
  { title: 'Load', unit: 'pct', series: { util: 'Load' }, full: 100 },
  { title: 'Power', unit: 'watts', series: { power: 'Power' }, wide: true },
];
const snippet = (title, text) => html`<div class="ctrl"><small>${title}</small>${command(text)}</div>`;
const clients = (base, model) => html`${snippet('Python', `from openai import OpenAI\n\nclient = OpenAI(base_url="${base}", api_key="none")\nstream = client.chat.completions.create(\n    model=${JSON.stringify(model)},\n    messages=[{"role": "user", "content": "Hello!"}],\n    stream=True,\n)\nfor chunk in stream:\n    if chunk.choices:\n        print(chunk.choices[0].delta.content or "", end="")`)}
    ${snippet('curl', `curl ${base}/chat/completions \\\n  -H 'Content-Type: application/json' \\\n  -d '${JSON.stringify({ model, messages: [{ role: 'user', content: 'Hello!' }] })}'`)}`;

// ── Server ──────────────────────────────────────────────────────────────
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
// drawStars fills the badge.
const drawStars = () => fetch('api/stars').then(r => r.json()).then(({ stars: n }) => { $('stars').hidden = !n; $('stars').textContent = count(n); $('github').setAttribute('aria-label', `warmctl on GitHub${n ? ', ' + plural(n, 'star') : ''}`); });

// ── Signing in ──────────────────────────────────────────────────────────
// Each page has its own start, which shows the sign-in when the server wants it.
function showLogin(error) {
  $('app').hidden = true; $('login').hidden = false;
  $('loginError').hidden = !error; $('loginError').textContent = error || '';
}
// login takes the token, or the whole address that has it.
async function login(text) {
  const body = JSON.stringify({ token: text.trim().replace(/^.*#token=/, '') });
  try {
    const r = await fetch('api/login', { method: 'POST', headers: { 'Content-Type': 'application/json', 'X-Warmctl': '1' }, body });
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).error || `HTTP ${r.status}`);
  } catch (e) { showLogin(e.message); return; }
  $('loginForm').reset();
  start();
}
// enter starts the page, with the token of its address if that has one.
function enter() {
  const token = /^#token=(\w+)$/.exec(location.hash);
  if (token) { history.replaceState(null, '', location.pathname); login(token[1]); } else start();
}

// ── Buttons ─────────────────────────────────────────────────────────────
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
matchMedia('(prefers-color-scheme: light)').addEventListener('change', () => theme(localStorage.theme || ''));
theme(localStorage.theme || '');
