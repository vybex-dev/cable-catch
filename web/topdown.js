const OUTWARD = [
  [1, 0],
  [-1, 0],
  [0, 1],
  [0, -1],
];

export function topdownPointerToDeck(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const span = 8.5;
  const k = Math.min(rect.width, rect.height) / (2 * span);
  const cx = (clientX - rect.left - rect.width / 2) / k;
  const cy = -(clientY - rect.top - rect.height / 2) / k;
  return {
    cx: Math.max(-8.5, Math.min(8.5, cx)),
    cy: Math.max(-8.5, Math.min(8.5, cy)),
  };
}

export function drawTopDown(canvas, envState, g, opts = {}) {
  if (!canvas || !envState || !g) return;
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(rect.width * dpr));
  const h = Math.max(1, Math.round(rect.height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }

  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const W = rect.width;
  const H = rect.height;
  ctx.clearRect(0, 0, W, H);

  const span = 8.5;
  const k = Math.min(W, H) / (2 * span);
  const P = (x, y) => [W / 2 + x * k, H / 2 - y * k];

  // Grid axes
  ctx.strokeStyle = "#223645";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, H / 2);
  ctx.lineTo(W, H / 2);
  ctx.moveTo(W / 2, 0);
  ctx.lineTo(W / 2, H);
  ctx.stroke();

  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = "#7f98a8";
  ctx.fillText("+x →", W - 34, H / 2 - 5);
  ctx.fillText("+y ↑", W / 2 + 6, 13);

  const view = opts.fairView && envState.sensed ? envState.sensed : envState;
  const [cx, cy, spans] = view.axisAtPlane;
  const [bx, by] = P(cx, cy);
  ctx.fillStyle = spans ? "rgba(217, 227, 234, 0.18)" : "rgba(217, 227, 234, 0.04)";
  ctx.strokeStyle = opts.fairView ? "#f5b942" : "#8ca5b5";
  ctx.lineWidth = 1.25;
  ctx.setLineDash(spans ? [] : [4, 4]);
  ctx.beginPath();
  ctx.arc(bx, by, g.radius * k, 0, Math.PI * 2);
  if (spans) ctx.fill();
  ctx.stroke();

  // Catch window outer guide ring (hook_tip_radius)
  ctx.strokeStyle = "rgba(76, 201, 240, 0.28)";
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.arc(bx, by, g.hook_tip_radius * k, 0, Math.PI * 2);
  ctx.stroke();
  ctx.setLineDash([]);

  // 4 cables and 4 hook tips
  for (let i = 0; i < 4; i++) {
    const [nx, ny] = OUTWARD[i];
    const d = envState.cables[i];
    const on = envState.engaged[i];

    ctx.strokeStyle = on ? "#4cd97b" : "#ff8a3d";
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(...P(nx * d - Math.abs(ny) * span, ny * d - Math.abs(nx) * span));
    ctx.lineTo(...P(nx * d + Math.abs(ny) * span, ny * d + Math.abs(nx) * span));
    ctx.stroke();

    const tip = view.hookTipsDeck[i];
    const [tx, ty] = P(tip[0], tip[1]);
    ctx.strokeStyle = on ? "#4cd97b" : "#4cc9f0";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(bx, by);
    ctx.lineTo(tx, ty);
    ctx.stroke();

    ctx.fillStyle = on ? "#4cd97b" : "#4cc9f0";
    ctx.beginPath();
    ctx.arc(tx, ty, 4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Human target reticle (Play mode)
  if (opts.humanTarget) {
    const [hx, hy] = P(opts.humanTarget.cx, opts.humanTarget.cy);
    ctx.strokeStyle = "rgba(76, 201, 240, 0.85)";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(
      hx - opts.humanTarget.gap * k,
      hy - opts.humanTarget.gap * k,
      opts.humanTarget.gap * 2 * k,
      opts.humanTarget.gap * 2 * k,
    );
    ctx.beginPath();
    ctx.arc(hx, hy, 4, 0, Math.PI * 2);
    ctx.stroke();
  }
}
