'use strict';
// The backdrop: a few soft lights that drift into each other very slowly.
{
  const canvas = document.getElementById('wave'), g = canvas.getContext('2d'), still = matchMedia('(prefers-reduced-motion: reduce)');
  const lime = '205,245,60', violet = '126,104,255';
  // Where a light rests, how wide it is, how strong, and its own pace.
  const lights = [[.06, .1, .42, lime, .8, .050], [.4, -.12, .46, violet, 1, .041], [.74, .16, .36, violet, .7, .057], [1, -.02, .44, lime, .75, .046]];
  let W, H, last = -1e3;
  const paint = ms => {
    const t = ms / 1000, light = document.documentElement.dataset.theme === 'light';
    g.clearRect(0, 0, W, H);
    const wide = Math.max(W, 700);
    lights.forEach(([x, y, size, color, power, pace], i) => {
      const a = t * pace * 2 + i * 1.9, r = wide * size * (1 + .12 * Math.sin(a * .8));
      const cx = W * (x + .1 * Math.sin(a)), cy = H * (y + .16 * Math.cos(a * .7));
      const ink = g.createRadialGradient(cx, cy, 0, cx, cy, r);
      // A bell curve: a straight fade would show its edge.
      for (let k = 0; k <= 8; k++) ink.addColorStop(k / 8, `rgba(${color},${((light ? .3 : .2) * power * Math.cos(k / 16 * Math.PI) ** 2 * (1 - k / 8)).toFixed(4)})`);
      g.fillStyle = ink;
      g.fillRect(0, 0, W, H);
    });
  };
  const size = () => {
    W = innerWidth; H = Math.min(innerHeight, 640);
    // Nothing in it is sharp, so half the pixels are enough.
    canvas.width = W / 2; canvas.height = H / 2;
    g.setTransform(.5, 0, 0, .5, 0, 0);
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
