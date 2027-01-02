'use strict';
// Charts are plain SVG. They draw what /api/…/history answers with: points of
// equal step, null where nothing was measured, which stays a gap.

const svg = (tag, attrs, text) => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  return e;
};
const units = {
  bytes: v => v ? gib(v).replace('.0 ', ' ') : '0', pct: v => `${+v.toFixed(v < 10 ? 1 : 0)}%`, secs: v => v < 1 ? `${+(v * 1000).toFixed(v < .01 ? 1 : 0)} ms` : `${+v.toFixed(2)} s`, watts: v => `${Math.round(v)} W`,
  rate: v => `${v < 10 ? +v.toFixed(1) : count(v)} tok/s`, count: v => `${+v.toFixed(1)}`,
};
const latest = list => (list || []).slice(-3).findLast(v => v !== null) ?? null;

// trim cuts the time before the first sample: a console that has just started
// would show an empty chart. At least two minutes stay.
function trim(h) {
  const n = h.t.length, first = Math.min(...Object.values(h.series).map(s => s.findIndex(v => v !== null)).filter(i => i >= 0), n);
  const from = Math.max(0, Math.min(first, n - Math.ceil(120 / h.step)));
  return { step: h.step, t: h.t.slice(from), series: Object.fromEntries(Object.entries(h.series).map(([k, s]) => [k, s.slice(from)])) };
}
// scale has round steps: 1, 2, 5 and tens, of powers of 1024 for bytes.
function scale(unit, top) {
  let base = 1;
  if (unit === 'bytes') while (top / base >= 1024) base *= 1024;
  const rough = top / base / 4, p = 10 ** Math.floor(Math.log10(rough));
  let step = base * p * [1, 2, 5, 10].find(m => m * p >= rough * .999);
  if (unit === 'count') step = Math.max(1, Math.round(step));
  const ticks = [0];
  while (ticks.at(-1) < top * .999) ticks.push(ticks.length * step);
  return ticks;
}

// charts makes a figure per spec in box and returns what draws a history:
// {title, unit, series: {name in the history: label}, stack, full (the scale's
// end), whole (the series add up to a size), empty}. They share a crosshair.
function charts(box, specs) {
  const cards = specs.map(spec => {
    const root = document.createElement('figure');
    root.className = 'chart' + (spec.whole ? ' whole' : '') + (spec.wide ? ' wide' : '');
    root.innerHTML = '<header><h4></h4><strong></strong><button type="button" class="plain">Table</button></header><ul class="legend"></ul><div class="plot"></div>';
    const card = { spec, root, value: root.querySelector('strong'), swap: root.querySelector('button'), legend: root.querySelector('ul'), plot: root.querySelector('.plot') };
    root.querySelector('h4').textContent = spec.title;
    card.swap.setAttribute('aria-label', `Table: ${spec.title}`);
    card.swap.addEventListener('click', () => { card.table = !card.table; card.swap.textContent = card.table ? 'Chart' : 'Table'; card.swap.classList.toggle('active', card.table); if (group.h) one(card); });
    box.append(root);
    return card;
  });
  const group = { h: null, hover: -1, draw(h) { group.h = trim(h); if (group.hover < 0) cards.forEach(one); }, close() { watch.disconnect(); leave(); } };
  let width = 0;
  const watch = new ResizeObserver(() => { if (group.h && box.clientWidth && box.clientWidth !== width) { width = box.clientWidth; cards.forEach(one); } });
  watch.observe(box);

  function one(card) {
    const { spec, plot } = card, h = group.h, names = Object.keys(spec.series);
    const any = names.some(n => h.series[n]?.some(v => v !== null));
    card.cross = null;
    card.swap.hidden = !any;
    const now = names.map(n => latest(h.series[n])), say = v => v === null ? '–' : units[spec.unit](v);
    card.value.textContent = any && names.length === 1 ? say(now[0]) : '';
    put(card.legend, any && names.length > 1 && names.map((n, i) => html`<li><span class="key k${i + 1} ${spec.stack && 'block'}"></span>${spec.series[n]}<b>${say(now[i])}</b></li>`));
    if (!any) { plot.textContent = ''; const p = document.createElement('p'); p.textContent = '–'; plot.append(p); return; }
    if (card.table) { table(card, names, say); return; }
    plot.replaceChildren(picture(card, names, `${spec.title}: ${names.map((n, i) => `${spec.series[n]} ${say(now[i])}`).join(', ')}`));
  }

  function table(card, names, say) {
    const h = group.h, rows = h.t.map((t, i) => [t, names.map(n => h.series[n]?.[i] ?? null)]).filter(r => r[1].some(v => v !== null)).reverse();
    card.plot.innerHTML = esc(html`<div class="scroll" tabindex="0" role="region" aria-label="${card.spec.title}"><table><thead><tr><th>Time</th>${names.map(n => html`<th class="num">${card.spec.series[n]}</th>`)}</tr></thead><tbody>${rows.map(([t, vs]) => html`<tr><td>${clock(t, h.step)}</td>${vs.map(v => html`<td class="num">${say(v)}</td>`)}</tr>`)}</tbody></table></div>`);
  }

  function picture(card, names, about) {
    const { spec, plot } = card, h = group.h, n = h.t.length, W = Math.max(240, plot.clientWidth), H = 172, T = 8, R = 10, B = 22;
    const values = names.map(k => h.series[k] || new Array(n).fill(null));
    const top = Math.max(0, ...h.t.map((_, i) => spec.stack ? values.reduce((a, s) => a + (s[i] || 0), 0) : Math.max(...values.map(s => s[i] || 0))));
    let ticks = spec.full ? [0, .25, .5, .75, 1].map(x => x * spec.full) : scale(spec.unit, top || 1);
    if (spec.whole) ticks = [...ticks.filter(k => k < top * .9), top];
    const max = ticks.at(-1), label = units[spec.unit], L = Math.max(44, 14 + 6.4 * Math.max(...ticks.map(k => label(k).length)));
    const from = h.t[0], to = h.t[n - 1] + h.step, x = t => L + (t - from) / (to - from) * (W - L - R), y = v => T + (max - v) / max * (H - T - B), mid = i => x(h.t[i] + h.step / 2), px = v => v.toFixed(1);
    const root = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', tabindex: 0, 'aria-label': about });
    for (const k of ticks) {
      root.append(svg('line', { x1: L, x2: W - R, y1: px(y(k)), y2: px(y(k)), class: k ? 'gridline' : 'axis' }), svg('text', { x: L - 8, y: px(y(k) + 4), 'text-anchor': 'end', class: 'tick' }, label(k)));
    }
    const every = [60, 180, 300, 600, 900, 1800, 3600, 7200].find(s => (to - from) / s <= Math.max(2, W / 90)) || 7200;
    for (let t = Math.ceil(from / every) * every; t < to; t += every) {
      if (x(t) > L + 14 && x(t) < W - R - 14) root.append(svg('text', { x: px(x(t)), y: H - 6, 'text-anchor': 'middle', class: 'tick' }, clock(t, 60)));
    }
    const layer = svg('g', { class: spec.stack ? 'stack' : '' }), floor = new Array(n).fill(0);
    values.forEach((s, j) => {
      let line = '', area = '';
      for (let i = 0; i < n; i++) {
        if (s[i] === null) continue;
        const start = i;
        while (i + 1 < n && s[i + 1] !== null) i++;
        const at = Array.from({ length: i - start + 1 }, (_, k) => start + k);
        const up = at.map(k => `${px(mid(k))} ${px(y(s[k] + floor[k]))}`).join('L');
        line += `M${up}${at.length === 1 ? 'h.1' : ''}`;
        if (spec.stack || values.length === 1) area += `M${up}L${at.reverse().map(k => `${px(mid(k))} ${px(y(floor[k]))}`).join('L')}Z`;
      }
      // The first series lies on top: a second one of zeros would cover it.
      layer.prepend(...[area && svg('path', { d: area, class: `ar k${j + 1}` }), svg('path', { d: line, class: `ln k${j + 1}` })].filter(Boolean));
      if (spec.stack) s.forEach((v, i) => { floor[i] += v || 0; });
    });
    const cross = svg('line', { y1: T, y2: H - B, x1: 0, x2: 0, visibility: 'hidden', class: 'cross' });
    root.append(layer, cross);
    card.cross = { node: cross, mid };
    const show = (i, cx, cy) => { group.hover = Math.max(0, Math.min(n - 1, i)); aim(); tip(card, names, cx, cy); };
    const point = e => { const r = root.getBoundingClientRect(); show(Math.floor(((e.clientX - r.left) * W / r.width - L) / (W - L - R) * n), e.clientX, e.clientY); };
    root.addEventListener('pointerdown', point);
    root.addEventListener('pointermove', point);
    for (const e of ['pointerleave', 'pointercancel', 'blur']) root.addEventListener(e, leave);
    root.addEventListener('keydown', e => {
      if (e.key === 'Escape') leave();
      if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
      e.preventDefault();
      const i = group.hover < 0 ? n - 1 : Math.max(0, Math.min(n - 1, group.hover + (e.key === 'ArrowLeft' ? -1 : 1))), r = root.getBoundingClientRect();
      show(i, r.left + mid(i) * r.width / W, r.top + 40);
    });
    return root;
  }
  function aim() {
    for (const { cross } of cards) {
      if (!cross) continue;
      cross.node.setAttribute('visibility', group.hover < 0 ? 'hidden' : 'visible');
      if (group.hover >= 0) for (const k of ['x1', 'x2']) cross.node.setAttribute(k, cross.mid(group.hover).toFixed(1));
    }
  }
  function leave() { group.hover = -1; aim(); $('tip').hidden = true; }
  function tip(card, names, cx, cy) {
    const h = group.h, i = group.hover, el = $('tip'), vs = names.map(n => h.series[n]?.[i] ?? null);
    put(el, html`<div>${clock(h.t[i], h.step)}</div>${vs.every(v => v === null) ? html`<div>No sample</div>` : names.map((n, j) => html`<div><span class="key k${j + 1} ${card.spec.stack && 'block'}"></span><span>${card.spec.series[n]}</span><b>${vs[j] === null ? '–' : units[card.spec.unit](vs[j])}</b></div>`)}`);
    el.classList.toggle('whole', !!card.spec.whole);
    el.hidden = false;
    const r = el.getBoundingClientRect();
    el.style.left = Math.max(4, cx + 16 + r.width > innerWidth ? cx - r.width - 16 : cx + 16) + 'px';
    el.style.top = Math.max(4, Math.min(innerHeight - r.height - 4, cy - r.height / 2)) + 'px';
  }
  return group;
}
const clock = (t, step) => new Date(t * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', ...(step < 60 && { second: '2-digit' }) });

// spark is a line without axes, for a tile.
function spark(list, full) {
  list = (list || []).slice(Math.max(0, (list || []).findIndex(v => v !== null))); // a young history starts at the left edge
  const seen = list.filter(v => v !== null), W = 240, H = 28;
  if (seen.length < 3) return '';
  const top = full || Math.max(...seen);
  let d = '', open = false;
  list.forEach((v, i) => {
    if (v === null) { open = false; return; }
    d += `${open ? 'L' : 'M'}${(i * W / (list.length - 1)).toFixed(1)} ${(H - 2 - (top ? v / top * (H - 4) : 0)).toFixed(1)}`;
    open = true;
  });
  return html`<div class="spark" aria-hidden="true"><svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><path class="ln" d="${d}"></path></svg></div>`;
}

// phases shows where the time of a job went; the longest stands out.
const parts = j => j.stages.map((name, i) => ({ name, on: i === j.stage && j.state === 'running' && !j.serving, s: i < j.begins.length ? (j.begins[i + 1] ?? j.seconds) - j.begins[i] : null }));
const longest = all => all.reduce((a, b) => (b.s || 0) > (a.s || 0) ? b : a, {});
function phaseBar(j) {
  const all = parts(j), most = longest(all);
  return html`<div class="phase-bar">${all.filter(p => p.s > 0).map(p => html`<i class="${p === most && 'top'} ${p.on && 'on'}" style="flex-grow:${p.s.toFixed(3)}" title="${p.name}: ${span(p.s)}"></i>`)}</div>`;
}
function phases(j) {
  const all = parts(j), most = longest(all);
  return html`<div class="phases">${phaseBar(j)}<ol>${all.map(p => html`<li class="${p.s === null ? 'wait' : p.on ? 'on' : ''} ${p === most && 'top'}">${p.name}<b>${p.s === null ? '' : p.s < .05 ? '0 s' : span(p.s)}</b></li>`)}</ol></div>`;
}
