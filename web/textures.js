import * as THREE from "three";

export function makeBoosterTexture() {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 1024;
  const ctx = c.getContext("2d");

  // Off-white aerospace tankage base
  ctx.fillStyle = "#e7ecf0";
  ctx.fillRect(0, 0, 512, 1024);

  // Subtle vertical panel seams
  ctx.strokeStyle = "rgba(35, 50, 62, 0.14)";
  ctx.lineWidth = 1.5;
  for (let x = 0; x < 512; x += 64) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, 1024);
    ctx.stroke();
  }
  for (let y = 0; y < 1024; y += 96) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(512, y);
    ctx.stroke();
  }

  // Upper interstage / grid-fin collar band (charcoal)
  ctx.fillStyle = "#222c34";
  ctx.fillRect(0, 48, 512, 92);

  // Hook reinforcement band (dark slate + safety orange accent stripe)
  ctx.fillStyle = "#2b3742";
  ctx.fillRect(0, 148, 512, 34);
  ctx.fillStyle = "#e06d2b";
  ctx.fillRect(0, 182, 512, 12);

  // Mid-body telemetry/structural band
  ctx.fillStyle = "#31414e";
  ctx.fillRect(0, 480, 512, 24);

  // Reentry thermal soot gradient on lower 48% of hull
  const soot = ctx.createLinearGradient(0, 440, 0, 1024);
  soot.addColorStop(0.0, "rgba(25, 28, 32, 0.0)");
  soot.addColorStop(0.35, "rgba(28, 30, 34, 0.28)");
  soot.addColorStop(0.7, "rgba(22, 24, 27, 0.65)");
  soot.addColorStop(1.0, "rgba(15, 16, 18, 0.88)");
  ctx.fillStyle = soot;
  ctx.fillRect(0, 440, 512, 584);

  // Streaky vertical reentry soot marks
  for (let i = 0; i < 42; i++) {
    const sx = (i * 47) % 512;
    const len = 180 + ((i * 83) % 320);
    const sy = 1024 - len;
    const g = ctx.createLinearGradient(0, sy, 0, 1024);
    g.addColorStop(0, "rgba(18, 20, 22, 0)");
    g.addColorStop(1, "rgba(18, 20, 22, 0.35)");
    ctx.fillStyle = g;
    ctx.fillRect(sx, sy, 7 + (i % 5), len);
  }

  // Lower engine skirt collar
  ctx.fillStyle = "#171b20";
  ctx.fillRect(0, 960, 512, 64);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export function makeDeckTexture() {
  const c = document.createElement("canvas");
  c.width = 1024;
  c.height = 1024;
  const ctx = c.getContext("2d");

  // Non-skid dark steel deck
  ctx.fillStyle = "#263038";
  ctx.fillRect(0, 0, 1024, 1024);

  // Subtle welded deck plate grid
  ctx.strokeStyle = "rgba(12, 17, 22, 0.38)";
  ctx.lineWidth = 2;
  for (let i = 0; i <= 1024; i += 64) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, 1024);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(1024, i);
    ctx.stroke();
  }

  // Central scorch / exhaust weathering under catch zone
  const scorch = ctx.createRadialGradient(512, 512, 30, 512, 512, 320);
  scorch.addColorStop(0, "rgba(12, 14, 16, 0.65)");
  scorch.addColorStop(0.55, "rgba(18, 22, 26, 0.32)");
  scorch.addColorStop(1, "rgba(18, 22, 26, 0)");
  ctx.fillStyle = scorch;
  ctx.fillRect(180, 180, 664, 664);

  // Catch zone perimeter border (amber/yellow)
  ctx.strokeStyle = "#d99b26";
  ctx.lineWidth = 10;
  ctx.strokeRect(180, 180, 664, 664);

  // Inner target ring + crosshairs
  ctx.strokeStyle = "rgba(232, 238, 242, 0.65)";
  ctx.lineWidth = 6;
  ctx.beginPath();
  ctx.arc(512, 512, 155, 0, Math.PI * 2);
  ctx.stroke();

  ctx.setLineDash([22, 16]);
  ctx.strokeStyle = "rgba(217, 155, 38, 0.85)";
  ctx.lineWidth = 5;
  ctx.beginPath();
  ctx.moveTo(512, 195);
  ctx.lineTo(512, 829);
  ctx.moveTo(195, 512);
  ctx.lineTo(829, 512);
  ctx.stroke();
  ctx.setLineDash([]);

  // Corner hazard chevrons (purely geometric)
  ctx.fillStyle = "#d99b26";
  for (const [cx, cy] of [
    [195, 195],
    [829, 195],
    [195, 829],
    [829, 829],
  ]) {
    ctx.fillRect(cx - 18, cy - 18, 36, 36);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

export function makeCableTexture() {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 512;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#8a96a0";
  ctx.fillRect(0, 0, 128, 512);

  // Braided wire-rope diagonal strands
  ctx.strokeStyle = "rgba(30, 36, 42, 0.55)";
  ctx.lineWidth = 6;
  for (let y = -128; y < 640; y += 20) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(128, y + 64);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(235, 242, 248, 0.35)";
  ctx.lineWidth = 3;
  for (let y = -128; y < 640; y += 20) {
    ctx.beginPath();
    ctx.moveTo(0, y + 4);
    ctx.lineTo(128, y + 68);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(1, 10);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

export function makeSoftSpriteTexture() {
  const c = document.createElement("canvas");
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext("2d");
  const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 62);
  g.addColorStop(0.0, "rgba(255, 255, 255, 0.95)");
  g.addColorStop(0.4, "rgba(255, 255, 255, 0.45)");
  g.addColorStop(1.0, "rgba(255, 255, 255, 0.0)");
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}
