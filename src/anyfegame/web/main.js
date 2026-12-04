// ANYfeGame browser client. World units are metres, z is up.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const STORE = "anyfegame.pieces.v1";

// ---------- state ----------
let pieces = { beams: [], supports: [], loads: [], gravity: true };
let nextId = 1;
let tool = "beam";
let level = 0;
let chainStart = null;      // THREE.Vector3 while a beam is being drawn
let result = null;          // last solver answer for the current pieces
let history = [];
let info = { fy: 355e6, sections: [] };

function snapshot() { history.push(JSON.stringify(pieces)); if (history.length > 200) history.shift(); }
function save() { localStorage.setItem(STORE, JSON.stringify(pieces)); }
function load() {
  try {
    const stored = JSON.parse(localStorage.getItem(STORE));
    if (stored && Array.isArray(stored.beams)) pieces = stored;
  } catch { /* start empty */ }
  const ids = [...pieces.beams, ...pieces.supports, ...pieces.loads].map((p) => p.id || 0);
  nextId = Math.max(0, ...ids) + 1;
}

// ---------- scene ----------
const canvas = $("view");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x10151c);
const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 500);
camera.up.set(0, 0, 1);
camera.position.set(9, -11, 8);
const controls = new OrbitControls(camera, canvas);
controls.target.set(2, 0, 1.5);
controls.mouseButtons = { LEFT: null, MIDDLE: THREE.MOUSE.PAN, RIGHT: THREE.MOUSE.ROTATE };
controls.update();

scene.add(new THREE.HemisphereLight(0xffffff, 0x334455, 1.6));
const sun = new THREE.DirectionalLight(0xffffff, 1.4);
sun.position.set(6, -8, 14);
scene.add(sun);

const ground = new THREE.GridHelper(60, 60, 0x3a4a5d, 0x1e2835);
ground.rotation.x = Math.PI / 2;
scene.add(ground);
const levelGrid = new THREE.GridHelper(60, 60, 0x2f6fd6, 0x2a4a7a);
levelGrid.rotation.x = Math.PI / 2;
levelGrid.material.transparent = true;
levelGrid.material.opacity = 0.35;
levelGrid.visible = false;
scene.add(levelGrid);
scene.add(new THREE.AxesHelper(1.5));

const structure = new THREE.Group();
scene.add(structure);
const cursorMesh = new THREE.Mesh(
  new THREE.SphereGeometry(0.12, 16, 12),
  new THREE.MeshBasicMaterial({ color: 0xffffff }));
scene.add(cursorMesh);
const dropLine = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x6ea3f5 }));
scene.add(dropLine);
const preview = new THREE.Line(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0xffffff }));
preview.visible = false;
scene.add(preview);

const unitCylinder = new THREE.CylinderGeometry(1, 1, 1, 10);
const Y = new THREE.Vector3(0, 1, 0);
const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const arr = (v) => [v.x, v.y, v.z];

function tube(a, b, radius, color) {
  const mesh = new THREE.Mesh(unitCylinder, new THREE.MeshStandardMaterial({ color, roughness: 0.6 }));
  const d = new THREE.Vector3().subVectors(b, a);
  const length = d.length();
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.scale.set(radius, length, radius);
  if (length > 0) mesh.quaternion.setFromUnitVectors(Y, d.divideScalar(length));
  return mesh;
}

function utilColor(u) {
  const c = new THREE.Color();
  const lo = new THREE.Color(0x35c46a), mid = new THREE.Color(0xf2d43c), hi = new THREE.Color(0xe5483b);
  if (u >= 1) return new THREE.Color(0xff2bd1);
  return u < 0.5 ? c.lerpColors(lo, mid, u / 0.5) : c.lerpColors(mid, hi, (u - 0.5) / 0.5);
}

function sectionWidth(name) {
  const s = info.sections.find((x) => x.name === name);
  return s ? s.width : 0.2;
}

// ---------- labels ----------
let labels = [];
function setLabels(items) {
  labels = items;
  const host = $("labels");
  host.replaceChildren(...items.map((item) => {
    const el = document.createElement("div");
    el.className = item.cls;
    el.textContent = item.text;
    item.el = el;
    return el;
  }));
}
function placeLabels() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  for (const item of labels) {
    const p = item.pos.clone().project(camera);
    const visible = p.z < 1 && p.z > -1;
    item.el.style.display = visible ? "" : "none";
    item.el.style.left = `${(p.x * 0.5 + 0.5) * w}px`;
    item.el.style.top = `${(-p.y * 0.5 + 0.5) * h}px`;
  }
}
const kN = (n) => `${(n / 1000).toFixed(Math.abs(n) < 9950 ? 1 : 0)} kN`;

// ---------- drawing ----------
function deformationScale() {
  const slider = Number($("scale").value);
  if (!result || result.status !== "ok") return 1;
  if (slider === 0) {
    const max = result.max_displacement;
    const auto = max > 0 ? Math.min(500, Math.max(1, 0.3 / max)) : 1;
    $("scaleValue").textContent = `auto x${auto.toFixed(auto < 10 ? 1 : 0)}`;
    return auto;
  }
  const manual = Math.round(Math.pow(10, slider / 25));   // 1 .. 10000
  $("scaleValue").textContent = `x${manual}`;
  return manual;
}

function redraw() {
  for (const child of [...structure.children]) {
    structure.remove(child);
    if (child.material) child.material.dispose();
  }
  const items = [];
  const ok = result && result.status === "ok";
  const scale = deformationScale();
  const moved = new Map();   // "x,y,z" -> displayed position, for supports and loads
  const key = (p) => p.map((c) => c.toFixed(4)).join(",");

  if (ok) {
    for (const beam of result.beams) {
      const radius = sectionWidth(beam.section) / 2;
      const pts = beam.points.map((p, i) => v3(p).addScaledVector(v3(beam.disp[i]), scale));
      beam.points.forEach((p, i) => moved.set(key(p), pts[i]));
      for (let i = 0; i < pts.length - 1; i++) {
        structure.add(tube(pts[i], pts[i + 1], radius, utilColor(beam.util[i])));
      }
      const ghost = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([v3(beam.points[0]), v3(beam.points.at(-1))]),
        new THREE.LineBasicMaterial({ color: 0x55667a }));
      structure.add(ghost);
    }
  } else {
    for (const beam of pieces.beams) {
      structure.add(tube(v3(beam.a), v3(beam.b), sectionWidth(beam.section) / 2, 0x7a8797));
    }
  }
  const shown = (p) => moved.get(key(p)) || v3(p);

  pieces.supports.forEach((support, index) => {
    const at = v3(support.p);
    let mesh;
    if (support.kind === "fixed") {
      mesh = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.5, 0.25),
        new THREE.MeshStandardMaterial({ color: 0x5b7fa6 }));
      mesh.position.copy(at).add(new THREE.Vector3(0, 0, -0.125));
    } else {
      mesh = new THREE.Mesh(new THREE.ConeGeometry(0.28, 0.4, 4),
        new THREE.MeshStandardMaterial({ color: 0x5b7fa6 }));
      mesh.rotation.x = Math.PI / 2;
      mesh.position.copy(at).add(new THREE.Vector3(0, 0, -0.2));
    }
    structure.add(mesh);
    if (ok && result.supports[index]) {
      const f = v3(result.supports[index].force);
      const size = f.length();
      if (size > 1) {
        const length = 0.6 + 0.9 * Math.min(1, size / 100e3);
        const tail = at.clone().addScaledVector(f.clone().normalize(), -length);
        structure.add(new THREE.ArrowHelper(f.clone().normalize(), tail, length, 0x8ecbff, 0.25, 0.14));
        items.push({ pos: tail, text: kN(size), cls: "reaction" });
      }
    }
  });

  for (const l of pieces.loads) {
    const f = v3(l.f);
    const size = f.length();
    const head = shown(l.p);
    const length = 0.6 + 0.9 * Math.min(1, size / 100e3);
    const tail = head.clone().addScaledVector(f.clone().normalize(), -length);
    structure.add(new THREE.ArrowHelper(f.clone().normalize(), tail, length, 0xff5a4f, 0.25, 0.14));
    items.push({ pos: tail, text: kN(size), cls: "load" });
  }
  setLabels(items);
}

function showStatus() {
  const el = $("status");
  const r = result;
  if (!r) { el.className = "status"; el.textContent = "Solving"; return; }
  if (r.status === "ok") {
    const over = r.max_utilisation >= 1;
    el.className = over ? "status over" : "status ok";
    el.textContent = over ? "Overstressed: steel yields" : "Stable";
    $("maxDisp").textContent = `${(r.max_displacement * 1000).toFixed(2)} mm`;
    $("maxUtil").textContent = `${(r.max_utilisation * 100).toFixed(1)} %`;
    $("size").textContent = `${pieces.beams.length} beams, ${r.dofs} DOF`;
  } else {
    el.className = `status ${r.status}`;
    el.textContent = r.message || r.status;
    $("maxDisp").textContent = "-";
    $("maxUtil").textContent = "-";
    $("size").textContent = `${pieces.beams.length} beams`;
  }
}

// ---------- solving ----------
let inFlight = false, dirty = false;
async function solve() {
  if (inFlight) { dirty = true; return; }
  inFlight = true;
  const sent = JSON.stringify(pieces);
  const start = performance.now();
  try {
    const response = await fetch("/api/solve", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: sent });
    if (!response.ok) throw new Error(`server answered ${response.status}`);
    const answer = await response.json();
    if (sent === JSON.stringify(pieces)) {
      result = answer;
      const trip = performance.now() - start;
      $("timing").textContent = answer.status === "ok"
        ? `${(answer.solve_seconds * 1000).toFixed(1)} / ${trip.toFixed(0)} ms` : `- / ${trip.toFixed(0)} ms`;
    }
  } catch (error) {
    result = { status: "error", message: `No answer from the solver: ${error.message}` };
  }
  inFlight = false;
  showStatus();
  redraw();
  if (dirty) { dirty = false; solve(); }
}

function changed() { save(); result = null; redraw(); solve(); }

// ---------- picking ----------
const raycaster = new THREE.Raycaster();
const mouse = { x: 0, y: 0, inside: false };
let cursor = new THREE.Vector3();

function screenOf(p) {
  const q = p.clone().project(camera);
  return { x: (q.x * 0.5 + 0.5) * canvas.clientWidth, y: (-q.y * 0.5 + 0.5) * canvas.clientHeight, z: q.z };
}
function endpoints() {
  const out = [];
  for (const b of pieces.beams) out.push(v3(b.a), v3(b.b));
  return out;
}
function updateCursor() {
  // Snap to a nearby beam end first, otherwise to the 1 m grid on the build level.
  let best = null, bestDistance = 14;
  for (const p of endpoints()) {
    const s = screenOf(p);
    const d = Math.hypot(s.x - mouse.x, s.y - mouse.y);
    if (s.z < 1 && d < bestDistance) { best = p; bestDistance = d; }
  }
  if (!best) {
    const ndc = new THREE.Vector2(mouse.x / canvas.clientWidth * 2 - 1, -mouse.y / canvas.clientHeight * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const hit = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 0, 1), -level), hit)) return;
    best = new THREE.Vector3(Math.round(hit.x), Math.round(hit.y), level);
  }
  cursor = best;
  cursorMesh.position.copy(cursor);
  dropLine.geometry.setFromPoints([cursor, new THREE.Vector3(cursor.x, cursor.y, 0)]);
  $("cursor").textContent = `${cursor.x}, ${cursor.y}, ${cursor.z}`;
  preview.visible = tool === "beam" && chainStart !== null;
  if (preview.visible) preview.geometry.setFromPoints([chainStart, cursor]);
}
function onBeam(p) {
  for (const b of pieces.beams) {
    const a = v3(b.a), d = v3(b.b).sub(a);
    const t = THREE.MathUtils.clamp(p.clone().sub(a).dot(d) / d.lengthSq(), 0, 1);
    if (a.addScaledVector(d, t).distanceTo(p) < 1e-6) return true;
  }
  return false;
}
function samePoint(a, p) { return v3(a).distanceTo(p) < 1e-6; }

function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove("show"), 1800);
}

function eraseAtMouse() {
  let best = null, bestDistance = 14;
  const consider = (list, index, d) => { if (d < bestDistance) { best = [list, index]; bestDistance = d; } };
  const point = (p) => { const s = screenOf(v3(p)); return Math.hypot(s.x - mouse.x, s.y - mouse.y) - 6; };
  pieces.supports.forEach((s, i) => consider("supports", i, point(s.p)));
  pieces.loads.forEach((l, i) => consider("loads", i, point(l.p)));
  pieces.beams.forEach((b, i) => {
    const a = screenOf(v3(b.a)), c = screenOf(v3(b.b));
    const dx = c.x - a.x, dy = c.y - a.y;
    const t = THREE.MathUtils.clamp(((mouse.x - a.x) * dx + (mouse.y - a.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
    consider("beams", i, Math.hypot(a.x + t * dx - mouse.x, a.y + t * dy - mouse.y));
  });
  if (!best) return;
  snapshot();
  pieces[best[0]].splice(best[1], 1);
  // Supports and loads that no longer sit on a beam go with it.
  pieces.supports = pieces.supports.filter((s) => onBeam(v3(s.p)));
  pieces.loads = pieces.loads.filter((l) => onBeam(v3(l.p)));
  changed();
}

function act() {
  const p = cursor.clone();
  if (tool === "beam") {
    if (!chainStart) { chainStart = p; return; }
    if (chainStart.distanceTo(p) < 1e-6) return;
    snapshot();
    pieces.beams.push({ id: nextId++, a: arr(chainStart), b: arr(p), section: $("section").value });
    chainStart = p;
    changed();
  } else if (tool === "fixed" || tool === "pinned") {
    if (!onBeam(p)) return toast("A support must sit on a beam.");
    snapshot();
    pieces.supports = pieces.supports.filter((s) => !samePoint(s.p, p));
    pieces.supports.push({ id: nextId++, p: arr(p), kind: tool });
    changed();
  } else if (tool === "load") {
    if (!onBeam(p)) return toast("A load must sit on a beam.");
    const dir = $("loadDir").value.split(",").map(Number);
    const size = Number($("load").value) * 1000;
    snapshot();
    pieces.loads.push({ id: nextId++, p: arr(p), f: dir.map((c) => c * size) });
    changed();
  } else if (tool === "erase") {
    eraseAtMouse();
  }
}

// ---------- input ----------
function setTool(name) {
  tool = name;
  chainStart = null;
  for (const b of document.querySelectorAll("#hotbar button")) b.classList.toggle("active", b.dataset.tool === name);
}
function setLevel(z) {
  level = Math.max(0, Math.min(40, z));
  levelGrid.position.z = level;
  levelGrid.visible = level > 0;
  $("level").textContent = `${level} m`;
  updateCursor();
}
function undo() {
  if (!history.length) return;
  pieces = JSON.parse(history.pop());
  chainStart = null;
  $("gravity").checked = pieces.gravity !== false;
  changed();
}
function example() {
  snapshot();
  let id = nextId;
  const s = $("section").value;
  pieces = {
    beams: [
      { id: id++, a: [0, 0, 0], b: [0, 0, 3], section: s },
      { id: id++, a: [0, 0, 3], b: [4, 0, 3], section: s },
      { id: id++, a: [4, 0, 3], b: [4, 0, 0], section: s },
    ],
    supports: [
      { id: id++, p: [0, 0, 0], kind: "fixed" },
      { id: id++, p: [4, 0, 0], kind: "fixed" },
    ],
    loads: [{ id: id++, p: [0, 0, 3], f: [20000, 0, 0] }],
    gravity: true,
  };
  nextId = id;
  $("gravity").checked = true;
  changed();
}

canvas.addEventListener("pointermove", (e) => { mouse.x = e.clientX; mouse.y = e.clientY; updateCursor(); });
canvas.addEventListener("pointerdown", (e) => {
  if (e.button !== 0) return;
  mouse.x = e.clientX; mouse.y = e.clientY;
  updateCursor();
  act();
  updateCursor();
});
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  const tools = { 1: "beam", 2: "fixed", 3: "pinned", 4: "load", 5: "erase" };
  if (tools[e.key]) setTool(tools[e.key]);
  else if (e.key === "q" || e.key === "Q") setLevel(level - 1);
  else if (e.key === "e" || e.key === "E") setLevel(level + 1);
  else if (e.key === "Escape") { chainStart = null; updateCursor(); }
  else if (e.key === "g" || e.key === "G") { $("gravity").checked = !$("gravity").checked; $("gravity").dispatchEvent(new Event("change")); }
  else if ((e.ctrlKey || e.metaKey) && e.key === "z") { e.preventDefault(); undo(); }
});
for (const b of document.querySelectorAll("#hotbar button")) b.addEventListener("click", () => setTool(b.dataset.tool));
$("undo").addEventListener("click", undo);
$("example").addEventListener("click", example);
$("clear").addEventListener("click", () => {
  snapshot();
  pieces = { beams: [], supports: [], loads: [], gravity: $("gravity").checked };
  chainStart = null;
  changed();
});
$("gravity").addEventListener("change", () => { snapshot(); pieces.gravity = $("gravity").checked; changed(); });
$("load").addEventListener("input", () => { $("loadValue").textContent = `${$("load").value} kN`; });
$("scale").addEventListener("input", () => { if (Number($("scale").value) === 0) $("scaleValue").textContent = "auto"; redraw(); });

function resize() {
  const w = window.innerWidth, h = window.innerHeight;
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
window.addEventListener("resize", resize);

function frame() {
  controls.update();
  renderer.render(scene, camera);
  placeLabels();
  requestAnimationFrame(frame);
}

// Test and debugging handle.
window.anyfegame = {
  get pieces() { return pieces; },
  get result() { return result; },
  screenOf: (p) => screenOf(v3(p)),
  setLevel, setTool,
};

async function start() {
  resize();
  load();
  try {
    info = await (await fetch("/api/info")).json();
    $("versions").textContent = `${info.version} · ANYfeSolver ${info.solver}`;
    $("section").replaceChildren(...info.sections.map((s) => new Option(s.label, s.name)));
    $("section").value = "medium";
  } catch { toast("Server not reachable."); }
  $("gravity").checked = pieces.gravity !== false;
  setTool("beam");
  setLevel(0);
  showStatus();
  redraw();
  solve();
  frame();
}
start();
