import * as THREE from "three";

// Convert a scalar height canvas into a tangent-space normal DataTexture.
function heightCanvasToNormalTex(srcCanvas, strength = 2.0, repeat = [1, 1]) {
  const w = srcCanvas.width;
  const h = srcCanvas.height;
  const ctx = srcCanvas.getContext("2d");
  const src = ctx.getImageData(0, 0, w, h).data;
  const out = new Uint8Array(w * h * 4);

  const sample = (x, y) => {
    const ix = ((x % w) + w) % w;
    const iy = ((y % h) + h) % h;
    return src[(iy * w + ix) * 4] / 255;
  };

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const dx = (sample(x + 1, y) - sample(x - 1, y)) * strength;
      const dy = (sample(x, y + 1) - sample(x, y - 1)) * strength;
      const nx = -dx;
      const ny = dy;
      const nz = 1.0;
      const invLen = 1.0 / Math.hypot(nx, ny, nz);
      const i = (y * w + x) * 4;
      out[i] = Math.round((nx * invLen * 0.5 + 0.5) * 255);
      out[i + 1] = Math.round((ny * invLen * 0.5 + 0.5) * 255);
      out[i + 2] = Math.round((nz * invLen * 0.5 + 0.5) * 255);
      out[i + 3] = 255;
    }
  }

  const tex = new THREE.DataTexture(out, w, h, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeat[0], repeat[1]);
  tex.needsUpdate = true;
  return tex;
}

export function makeBoosterMaps() {
  const W = 512;
  const H = 1024;

  // Color map
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#e7ecf0";
  ctx.fillRect(0, 0, W, H);

  ctx.strokeStyle = "rgba(35, 50, 62, 0.16)";
  ctx.lineWidth = 1.5;
  for (let x = 0; x < W; x += 64) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, H);
    ctx.stroke();
  }
  for (let y = 0; y < H; y += 96) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y);
    ctx.stroke();
  }

  ctx.fillStyle = "#222c34";
  ctx.fillRect(0, 48, W, 92);
  ctx.fillStyle = "#2b3742";
  ctx.fillRect(0, 148, W, 34);
  ctx.fillStyle = "#e06d2b";
  ctx.fillRect(0, 182, W, 12);
  ctx.fillStyle = "#31414e";
  ctx.fillRect(0, 480, W, 24);

  const soot = ctx.createLinearGradient(0, 440, 0, H);
  soot.addColorStop(0.0, "rgba(25, 28, 32, 0.0)");
  soot.addColorStop(0.35, "rgba(28, 30, 34, 0.28)");
  soot.addColorStop(0.7, "rgba(22, 24, 27, 0.65)");
  soot.addColorStop(1.0, "rgba(15, 16, 18, 0.88)");
  ctx.fillStyle = soot;
  ctx.fillRect(0, 440, W, 584);

  for (let i = 0; i < 42; i++) {
    const sx = (i * 47) % W;
    const len = 180 + ((i * 83) % 320);
    const sy = H - len;
    const g = ctx.createLinearGradient(0, sy, 0, H);
    g.addColorStop(0, "rgba(18, 20, 22, 0)");
    g.addColorStop(1, "rgba(18, 20, 22, 0.35)");
    ctx.fillStyle = g;
    ctx.fillRect(sx, sy, 7 + (i % 5), len);
  }

  ctx.fillStyle = "#171b20";
  ctx.fillRect(0, 960, W, 64);

  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;

  // Height canvas -> Normal map (panel grooves, rivets, thermal tiles)
  const hc = document.createElement("canvas");
  hc.width = W;
  hc.height = H;
  const hctx = hc.getContext("2d");
  hctx.fillStyle = "#909090";
  hctx.fillRect(0, 0, W, H);
  hctx.strokeStyle = "#484848";
  hctx.lineWidth = 3;
  for (let x = 0; x < W; x += 64) {
    hctx.beginPath();
    hctx.moveTo(x, 0);
    hctx.lineTo(x, H);
    hctx.stroke();
  }
  for (let y = 0; y < H; y += 96) {
    hctx.beginPath();
    hctx.moveTo(0, y);
    hctx.lineTo(W, y);
    hctx.stroke();
  }
  // Rivet dots near seams
  hctx.fillStyle = "#cccccc";
  for (let y = 8; y < H; y += 24) {
    for (let x = 6; x < W; x += 64) {
      hctx.fillRect(x, y, 2, 2);
      hctx.fillRect(x + 52, y, 2, 2);
    }
  }
  // Raised paint band edges
  hctx.fillStyle = "#b4b4b4";
  hctx.fillRect(0, 48, W, 92);
  hctx.fillRect(0, 480, W, 24);
  const normalMap = heightCanvasToNormalTex(hc, 2.2);

  // Roughness map (glossy painted upper skin ~0.30, matte soot bottom ~0.88)
  const rc = document.createElement("canvas");
  rc.width = W;
  rc.height = H;
  const rctx = rc.getContext("2d");
  rctx.fillStyle = "#4d4d4d"; // ~0.30 roughness
  rctx.fillRect(0, 0, W, H);
  rctx.fillStyle = "#8a8a8a"; // ~0.54 on dark bands
  rctx.fillRect(0, 48, W, 92);
  rctx.fillRect(0, 148, W, 34);
  rctx.fillRect(0, 480, W, 24);
  const rSoot = rctx.createLinearGradient(0, 430, 0, H);
  rSoot.addColorStop(0.0, "rgba(180, 180, 180, 0.0)");
  rSoot.addColorStop(0.5, "rgba(210, 210, 210, 0.65)");
  rSoot.addColorStop(1.0, "rgba(230, 230, 230, 0.95)");
  rctx.fillStyle = rSoot;
  rctx.fillRect(0, 430, W, 594);
  // Rough seams
  rctx.strokeStyle = "#b8b8b8";
  rctx.lineWidth = 2;
  for (let x = 0; x < W; x += 64) {
    rctx.beginPath();
    rctx.moveTo(x, 0);
    rctx.lineTo(x, H);
    rctx.stroke();
  }
  const roughnessMap = new THREE.CanvasTexture(rc);
  roughnessMap.anisotropy = 4;

  return { map, normalMap, roughnessMap };
}

export function makeDeckMaps() {
  const S = 1024;
  const c = document.createElement("canvas");
  c.width = S;
  c.height = S;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#263038";
  ctx.fillRect(0, 0, S, S);

  ctx.strokeStyle = "rgba(12, 17, 22, 0.42)";
  ctx.lineWidth = 2;
  for (let i = 0; i <= S; i += 64) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i, S);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i);
    ctx.lineTo(S, i);
    ctx.stroke();
  }

  const scorch = ctx.createRadialGradient(512, 512, 30, 512, 512, 320);
  scorch.addColorStop(0, "rgba(12, 14, 16, 0.72)");
  scorch.addColorStop(0.55, "rgba(18, 22, 26, 0.34)");
  scorch.addColorStop(1, "rgba(18, 22, 26, 0)");
  ctx.fillStyle = scorch;
  ctx.fillRect(180, 180, 664, 664);

  ctx.strokeStyle = "#d99b26";
  ctx.lineWidth = 10;
  ctx.strokeRect(180, 180, 664, 664);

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

  ctx.fillStyle = "#d99b26";
  for (const [cx, cy] of [[195, 195], [829, 195], [195, 829], [829, 829]]) {
    ctx.fillRect(cx - 18, cy - 18, 36, 36);
  }

  const map = new THREE.CanvasTexture(c);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 4;

  // Height map for non-skid diamond-plate & plate seams (512x512 for fast normal baking)
  const HS = 512;
  const hc = document.createElement("canvas");
  hc.width = HS;
  hc.height = HS;
  const hctx = hc.getContext("2d");
  hctx.fillStyle = "#808080";
  hctx.fillRect(0, 0, HS, HS);
  hctx.fillStyle = "#a6a6a6";
  for (let y = 2; y < HS; y += 8) {
    for (let x = (y % 16 === 2 ? 2 : 6); x < HS; x += 8) {
      hctx.fillRect(x, y, 3, 2);
    }
  }
  hctx.strokeStyle = "#3c3c3c";
  hctx.lineWidth = 2;
  for (let i = 0; i <= HS; i += 32) {
    hctx.beginPath();
    hctx.moveTo(i, 0);
    hctx.lineTo(i, HS);
    hctx.stroke();
    hctx.beginPath();
    hctx.moveTo(0, i);
    hctx.lineTo(HS, i);
    hctx.stroke();
  }
  const normalMap = heightCanvasToNormalTex(hc, 2.0);

  // Roughness map: worn damp center reflections vs matte non-skid outer deck
  const rc = document.createElement("canvas");
  rc.width = HS;
  rc.height = HS;
  const rctx = rc.getContext("2d");
  rctx.fillStyle = "#d8d8d8"; // ~0.85 matte deck
  rctx.fillRect(0, 0, HS, HS);
  const wet = rctx.createRadialGradient(256, 256, 20, 256, 256, 210);
  wet.addColorStop(0, "rgba(115, 115, 115, 0.9)"); // ~0.45 specular sheen near center
  wet.addColorStop(1, "rgba(216, 216, 216, 0.0)");
  rctx.fillStyle = wet;
  rctx.fillRect(0, 0, HS, HS);
  const roughnessMap = new THREE.CanvasTexture(rc);
  roughnessMap.anisotropy = 4;

  return { map, normalMap, roughnessMap };
}

export function makeCableMaps() {
  const W = 128;
  const H = 512;
  const c = document.createElement("canvas");
  c.width = W;
  c.height = H;
  const ctx = c.getContext("2d");

  ctx.fillStyle = "#8a96a0";
  ctx.fillRect(0, 0, W, H);
  ctx.strokeStyle = "rgba(30, 36, 42, 0.55)";
  ctx.lineWidth = 6;
  for (let y = -128; y < 640; y += 20) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(W, y + 64);
    ctx.stroke();
  }
  ctx.strokeStyle = "rgba(235, 242, 248, 0.35)";
  ctx.lineWidth = 3;
  for (let y = -128; y < 640; y += 20) {
    ctx.beginPath();
    ctx.moveTo(0, y + 4);
    ctx.lineTo(W, y + 68);
    ctx.stroke();
  }

  const map = new THREE.CanvasTexture(c);
  map.wrapS = THREE.RepeatWrapping;
  map.wrapT = THREE.RepeatWrapping;
  map.repeat.set(1, 10);
  map.colorSpace = THREE.SRGBColorSpace;

  const hc = document.createElement("canvas");
  hc.width = W;
  hc.height = H;
  const hctx = hc.getContext("2d");
  hctx.fillStyle = "#505050";
  hctx.fillRect(0, 0, W, H);
  hctx.strokeStyle = "#e8e8e8";
  hctx.lineWidth = 8;
  for (let y = -128; y < 640; y += 20) {
    hctx.beginPath();
    hctx.moveTo(0, y);
    hctx.lineTo(W, y + 64);
    hctx.stroke();
  }
  const normalMap = heightCanvasToNormalTex(hc, 2.8, [1, 10]);

  const rc = document.createElement("canvas");
  rc.width = W;
  rc.height = H;
  const rctx = rc.getContext("2d");
  rctx.fillStyle = "#a8a8a8"; // ~0.66 crevices
  rctx.fillRect(0, 0, W, H);
  rctx.strokeStyle = "#404040"; // ~0.25 polished strand crests
  rctx.lineWidth = 8;
  for (let y = -128; y < 640; y += 20) {
    rctx.beginPath();
    rctx.moveTo(0, y);
    rctx.lineTo(W, y + 64);
    rctx.stroke();
  }
  const roughnessMap = new THREE.CanvasTexture(rc);
  roughnessMap.wrapS = THREE.RepeatWrapping;
  roughnessMap.wrapT = THREE.RepeatWrapping;
  roughnessMap.repeat.set(1, 10);

  return { map, normalMap, roughnessMap };
}

export function makeWaterNormalMap() {
  const S = 256;
  const hc = document.createElement("canvas");
  hc.width = S;
  hc.height = S;
  const hctx = hc.getContext("2d");
  const img = hctx.createImageData(S, S);
  const d = img.data;
  const tau = Math.PI * 2;
  let seed = 7;
  const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const waves = Array.from({ length: 40 }, () => {
    const kx = Math.round(rnd() * 24 - 12);
    const ky = Math.round(rnd() * 24 - 12);
    return { kx, ky, p: rnd() * tau, a: 0.9 / (3 + Math.hypot(kx, ky)) };
  });
  for (let y = 0; y < S; y++) {
    for (let x = 0; x < S; x++) {
      const u = x / S;
      const v = y / S;
      let h = 0;
      for (const w of waves) h += w.a * Math.sin(tau * (w.kx * u + w.ky * v) + w.p);
      const val = Math.max(0, Math.min(255, Math.round((h * 0.5 + 0.5) * 255)));
      const i = (y * S + x) * 4;
      d[i] = val;
      d[i + 1] = val;
      d[i + 2] = val;
      d[i + 3] = 255;
    }
  }
  hctx.putImageData(img, 0, 0);
  const tex = heightCanvasToNormalTex(hc, 1.35, [18, 18]);
  tex.anisotropy = 8;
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
