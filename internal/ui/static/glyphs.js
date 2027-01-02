'use strict';
// A maker's picture on Hugging Face as a glyph of one color: what differs from
// its flat background, cut out and brought to one size. A photo or a gradient
// has no such shape, and a host without the internet no picture: the first
// letter of the name stays.
const logo = (() => {
  const sheet = new CSSStyleSheet(), seen = new Set(), side = 96;
  document.adoptedStyleSheets = [sheet];

  function shape(img) {
    const c = document.createElement('canvas'), g = c.getContext('2d', { willReadFrequently: true });
    c.width = c.height = side;
    g.drawImage(img, 0, 0, side, side);
    const px = g.getImageData(0, 0, side, side), d = px.data, n = side * side;
    const far = (i, b) => Math.hypot(d[i] - b[0], d[i + 1] - b[1], d[i + 2] - b[2], d[i + 3] - b[3]);
    // The background is the color that most of the rim has. The corners may be cut.
    const rim = [];
    for (let k = 12; k < side - 12; k++) for (const p of [k + 2 * side, k + (side - 3) * side, 2 + k * side, side - 3 + k * side]) rim.push(4 * p);
    let back, votes = 0;
    for (let k = 0; k < rim.length; k += 7) {
      const b = d.slice(rim[k], rim[k] + 4), v = rim.filter(i => far(i, b) < 28).length;
      if (v > votes) [back, votes] = [b, v];
    }
    if (votes < .8 * rim.length) return '';
    const away = new Float32Array(n);
    for (let p = 0; p < n; p++) {
      const x = p % side, y = p / side | 0, corner = Math.min(x, side - 1 - x) + Math.min(y, side - 1 - y) < 14;
      away[p] = corner || (d[4 * p + 3] < 40 && back[3] > 200) ? 0 : far(4 * p, back);
    }
    const top = Math.max(60, [...away].sort((a, b) => a - b)[Math.floor(.97 * n)]);
    let l = side, t = side, r = 0, b = 0, inked = 0, soft = 0;
    for (let p = 0; p < n; p++) {
      const a = Math.max(0, Math.min(1, (away[p] / top - .2) / .25)), x = p % side, y = p / side | 0;
      d[4 * p] = d[4 * p + 1] = d[4 * p + 2] = 0; d[4 * p + 3] = 255 * a;
      if (a > .5) { inked++; l = Math.min(l, x); r = Math.max(r, x); t = Math.min(t, y); b = Math.max(b, y); }
      if (a > .1 && a < .9) soft++;
    }
    if (inked < .03 * n || inked > .62 * n || soft > .8 * inked) return '';
    const w = r - l + 1, h = b - t + 1;
    if (Math.max(w / h, h / w) > 2.4) return ''; // a word, too small to read
    g.putImageData(px, 0, 0);
    const out = document.createElement('canvas'), k = side / Math.max(w, h);
    out.width = out.height = side;
    out.getContext('2d').drawImage(c, l, t, w, h, (side - w * k) / 2, (side - h * k) / 2, w * k, h * k);
    return out.toDataURL();
  }
  function load(org) {
    const img = new Image();
    img.onload = () => {
      const url = shape(img);
      if (!url) return;
      const at = `.logo[data-org="${CSS.escape(org)}"]`;
      sheet.insertRule(`${at} b { display: none; }`);
      sheet.insertRule(`${at}::before { content: ""; position: absolute; inset: 0; background: currentColor; -webkit-mask: url(${url}) center / contain no-repeat; mask: url(${url}) center / contain no-repeat; }`);
    };
    img.src = 'api/hf/avatar/' + encodeURIComponent(org);
  }
  return (org, name) => {
    if (org && !seen.has(org)) { seen.add(org); load(org); }
    return html`<span class="logo" data-org="${org}" aria-hidden="true"><b>${(org || name || '?')[0].toUpperCase()}</b></span>`;
  };
})();
