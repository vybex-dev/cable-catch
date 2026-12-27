// Runs sim/ in Pyodide inside a Web Worker and reports speed and a trajectory.
const FILES = [
  "configs/physics.toml",
  "sim/__init__.py", "sim/config.py", "sim/quat.py", "sim/state.py", "sim/deck.py",
  "sim/booster.py", "sim/autopilot.py", "sim/cables.py", "sim/contact.py",
  "sim/scenarios.py", "sim/world.py",
  "eval/__init__.py", "eval/drivers.py", "eval/bench_core.py",
];

onmessage = async ({ data }) => {
  try {
    const say = (status) => postMessage({ status });
    say("Loading Pyodide");
    const { loadPyodide } = await import(data.base + "pyodide.mjs");
    const py = await loadPyodide({ indexURL: data.base });
    await py.loadPackage("numpy", { messageCallback: () => {} });

    say("Loading the simulator");
    for (const dir of ["/app", "/app/configs", "/app/sim", "/app/eval"]) py.FS.mkdirTree(dir);
    for (const file of FILES) {
      const response = await fetch(new URL("../" + file, self.location.href), { cache: "no-store" });
      if (!response.ok) throw new Error(`${file}: HTTP ${response.status}`);
      py.FS.writeFile("/app/" + file, await response.text());
    }
    py.runPython("import sys; sys.path.insert(0, '/app')");

    say("Measuring");
    const json = py.runPython(`
import json, numpy, sys
from eval import bench_core
json.dumps({
    "numpy": numpy.__version__,
    "python": sys.version.split()[0],
    "real_time_factor": bench_core.real_time_factor(),
    "trajectory": bench_core.trajectory(),
})`);
    postMessage({ result: JSON.parse(json) });
  } catch (error) {
    postMessage({ error: String(error && error.message ? error.message : error) });
  }
};
