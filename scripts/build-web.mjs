import fs from "node:fs";
import path from "node:path";

const root = path.resolve(path.dirname(new URL(import.meta.url).pathname), "..");
const webDir = path.join(root, "web");
const distDir = path.join(root, "dist");

const WEB_APP_FILES = [
  "index.html",
  "styles.css",
  "footer.css",
  "app.js",
  "scene.js",
  "textures.js",
  "topdown.js",
  "audio.js",
  "sim_worker.js",
];

function copyFile(src, dst) {
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  fs.copyFileSync(src, dst);
}

function readWorkerPyFiles() {
  const workerSrc = fs.readFileSync(path.join(webDir, "sim_worker.js"), "utf8");
  const match = workerSrc.match(/const PY_FILES = \[([\s\S]*?)\];/);
  if (!match) throw new Error("Could not find PY_FILES array in web/sim_worker.js");
  return [...match[1].matchAll(/"([^"]+)"/g)].map((m) => m[1]);
}

fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(distDir, { recursive: true });

let copiedCount = 0;

// 1. Copy browser UI & worker files
for (const rel of WEB_APP_FILES) {
  copyFile(path.join(webDir, rel), path.join(distDir, rel));
  copiedCount += 1;
}

// 2. Copy configs and Python modules loaded by sim_worker.js
for (const rel of readWorkerPyFiles()) {
  const src = path.join(root, rel);
  if (!fs.existsSync(src)) throw new Error(`Missing worker file: ${rel}`);
  copyFile(src, path.join(distDir, rel));
  copiedCount += 1;
}

// 3. Copy only the checkpoint files used by the demo and write clean dist/checkpoints/manifest.json
const manifest = JSON.parse(fs.readFileSync(path.join(webDir, "checkpoints/manifest.json"), "utf8"));
const distControllers = [];

for (const ctrl of manifest.controllers) {
  if (ctrl.type !== "npz") {
    distControllers.push(ctrl);
    continue;
  }
  const candidates = [ctrl.path, ctrl.fallbackPath].filter(Boolean).map((p) => path.resolve(webDir, p));
  const src = candidates.find((p) => fs.existsSync(p));
  if (!src) {
    if (ctrl.optional) continue;
    throw new Error(`Missing checkpoint for ${ctrl.id}`);
  }
  const relDist = path.posix.join("checkpoints", path.basename(src));
  copyFile(src, path.join(distDir, relDist));
  copiedCount += 1;
  const { fallbackPath, ...clean } = ctrl;
  distControllers.push({ ...clean, path: relDist });
}

// Include optional Phase 3 early/middle checkpoints if generated locally
const seenIds = new Set(distControllers.map((c) => c.id));
for (const opt of [
  { id: "ours_seed2_early", label: "Phase 3 Early AI (Seed 2)", file: "results/phase3/checkpoints/ours_seed2_early.npz" },
  { id: "ours_seed2_middle", label: "Phase 3 Middle AI (Seed 2)", file: "results/phase3/checkpoints/ours_seed2_middle.npz" },
]) {
  if (seenIds.has(opt.id)) continue;
  const src = path.join(root, opt.file);
  if (fs.existsSync(src)) {
    const relDist = path.posix.join("checkpoints", path.basename(src));
    copyFile(src, path.join(distDir, relDist));
    copiedCount += 1;
    distControllers.push({ id: opt.id, label: opt.label, type: "npz", path: relDist, historyLen: 1, optional: true });
  }
}

const outManifest = path.join(distDir, "checkpoints/manifest.json");
fs.mkdirSync(path.dirname(outManifest), { recursive: true });
fs.writeFileSync(outManifest, JSON.stringify({ controllers: distControllers }, null, 2) + "\n", "utf8");
copiedCount += 1;

console.log(`Built dist/ (${copiedCount} files, ${distControllers.length} controllers).`);
