'use strict';
// The backdrop: the rings of the icon, grown over the page. They breathe out
// slowly and are never quite round.
{
  const canvas = document.getElementById('wave'), g = canvas.getContext('2d'), still = matchMedia('(prefers-reduced-motion: reduce)');
  const gap = 17, points = 90;
  let W, H, last = -1e3;
  const paint = ms => {
    const t = ms / 1000, light = document.documentElement.dataset.theme === 'light';
    g.clearRect(0, 0, W, H);
    const cx = W * (.8 + .02 * Math.sin(t * .05)), cy = H * (.3 + .03 * Math.cos(t * .06)), far = Math.hypot(Math.max(cx, W - cx), H);
    const lime = light ? '#b9dc10' : '#dcff4a', turn = t * .04, reach = Math.max(W, H) * .7;
    const ink = g.createLinearGradient(cx - Math.cos(turn) * reach, cy - Math.sin(turn) * reach, cx + Math.cos(turn) * reach, cy + Math.sin(turn) * reach);
    ink.addColorStop(0, lime); ink.addColorStop(.5, '#8f7dff'); ink.addColorStop(1, lime);
    g.strokeStyle = ink;
    g.lineWidth = 1.2;
    // A ring is born in the middle as the last one leaves the page.
    for (let i = t * .12 % 1; i * gap < far; i++) {
      const n = i - t * .12, size = i * gap, glow = .5 + .5 * Math.sin(n * .42);
      g.globalAlpha = (light ? .5 : .26) * (.25 + .75 * glow) * Math.min(1, i / 3) * (1 - .6 * size / far);
      g.beginPath();
      for (let p = 0; p < points; p++) {
        const a = p / points * 2 * Math.PI;
        const r = size * (1 + .07 * Math.sin(2 * a + t * .05 + size * .004) + .035 * Math.sin(3 * a - t * .04 + size * .007));
        g.lineTo(cx + r * Math.cos(a), cy + r * Math.sin(a));
      }
      g.closePath();
      g.stroke();
    }
  };
  const size = () => {
    const r = Math.min(devicePixelRatio || 1, 1.5);
    W = innerWidth; H = Math.min(innerHeight, 640);
    canvas.width = W * r; canvas.height = H * r;
    g.setTransform(r, 0, 0, r, 0, 0);
    paint(last > 0 ? last : 0);
  };
  const frame = ms => {
    if (!still.matches && ms - last > 30) { last = ms; paint(ms); }
    requestAnimationFrame(frame);
  };
  addEventListener('resize', size);
  size();
  requestAnimationFrame(frame);
}
