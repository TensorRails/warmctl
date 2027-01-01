'use strict';
// The backdrop: a ribbon of strands that turns very slowly.
{
  const canvas = document.getElementById('wave'), g = canvas.getContext('2d'), still = matchMedia('(prefers-reduced-motion: reduce)');
  const strands = 54, points = 64;
  let W, H, last = -1e3;
  const paint = ms => {
    const t = ms / 1000, light = document.documentElement.dataset.theme === 'light';
    g.clearRect(0, 0, W, H);
    const ink = g.createLinearGradient(0, 0, W, 0), at = .5 + .22 * Math.sin(t * .07);
    ink.addColorStop(0, light ? '#cdf02e' : '#dcff4a');
    ink.addColorStop(at, '#8f7dff');
    ink.addColorStop(1, light ? '#cdf02e' : '#dcff4a');
    g.strokeStyle = ink;
    g.lineWidth = 1.2;
    for (let i = 0; i < strands; i++) {
      const k = i / (strands - 1) * 2 - 1;
      g.globalAlpha = (light ? .42 : .2) * (1 - .55 * k * k);
      g.beginPath();
      for (let p = 0; p < points; p++) {
        const x = p / (points - 1), twist = Math.cos(x * 4.4 + t * .09 + k * .25);
        g.lineTo(x * W, H * (.44 + .1 * Math.sin(x * 3.2 - t * .06) + .36 * k * twist));
      }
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
