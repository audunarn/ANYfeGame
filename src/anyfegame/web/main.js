// ANYfeGame browser client. World units are metres, z is up.
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { loadBuild } from "./store.js";
import { readAnswer } from "./stream.js";

const $ = (id) => document.getElementById(id);
const STORE = "anyfegame.pieces.v2";
const PITCH = 0.5;          // plate grid pitch, same as the server
const EPS = 1e-6;

// ---------- challenges ----------
const CHALLENGES = {
  bridge: {
    title: "Bridge the gap",
    text: "Carry 100 kN at the middle of the 8 m gap. Supports may only stand on the two banks. The lightest bridge wins.",
    loads: [{ p: [4, 0, 0], f: [0, 0, -100e3] }],
    supportOk: (p) => p[2] === 0 && (p[0] <= 0 || p[0] >= 8),
    supportHint: "Supports must stand on a bank: ground level, x at most 0 or at least 8.",
    maxDeflection: 0.032,
    decor: [{ min: [-6, -4, -3], max: [0, 4, 0] }, { min: [8, -4, -3], max: [14, 4, 0] }],
  },
  mast: {
    title: "Mast",
    text: "Hold 20 kN sideways at 8 m height. Supports only on the ground. Sway at most 40 mm. The lightest mast wins.",
    loads: [{ p: [0, 0, 8], f: [20e3, 0, 0] }],
    supportOk: (p) => p[2] === 0,
    supportHint: "Supports must stand on the ground.",
    maxDeflection: 0.04,
    decor: [],
  },
  crane: {
    title: "Wall crane",
    text: "Hang 30 kN five metres out from the wall, 3 m up. Supports only on the wall (x = 0). The lightest crane wins.",
    loads: [{ p: [5, 0, 3], f: [0, 0, -30e3] }],
    supportOk: (p) => p[0] === 0,
    supportHint: "Supports must sit on the wall: x = 0.",
    maxDeflection: 0.025,
    decor: [{ min: [-0.6, -4, 0], max: [-0.1, 4, 8] }],
  },
};

// ---------- state ----------
let pieces = emptyPieces();
let mode = "sandbox";
let nextId = 1;
let tool = "beam";
let level = 0;
let chainStart = null;      // first point while a beam or plate is being drawn
let result = null;          // solver answer for the current pieces; "shape" until the final one
let history = [];
let info = { sections: [], materials: [] };
let drag = null;            // move tool state while the button is down

function emptyPieces() { return { beams: [], plates: [], supports: [], loads: [], gravity: true }; }
function snapshot() { history.push(JSON.stringify(pieces)); if (history.length > 200) history.shift(); }
function storeKey(m = mode) { return m === "sandbox" ? STORE : `${STORE}:${m}`; }
// Stores whose old content could not be kept elsewhere: they are never written over.
const protectedStores = new Set();
function save() {
  if (protectedStores.has(storeKey())) return;
  try { localStorage.setItem(storeKey(), JSON.stringify(pieces)); } catch { toast("Autosave failed: use Save file."); }
}

const isTriple = (v) => Array.isArray(v) && v.length === 3 && v.every((c) => typeof c === "number" && Number.isFinite(c));
// The grid rules of the server: points every 0.25 m, plate corners every 0.5 m.
const onGrid = (v, step) => Math.abs(v[0]) <= 100 && Math.abs(v[1]) <= 100 && Math.abs(v[2]) <= 100
  && v.every((c) => Number.isInteger(c / step));
function plateAllowed(corners) {
  if (!corners.every((c) => onGrid(c, PITCH))) return false;
  const lengths = [0, 1, 2, 3].map((k) => {
    const d = corners[(k + 1) % 4].map((c, i) => c - corners[k][i]);
    return d.filter((x) => x !== 0).length === 1 ? Math.abs(d[0] + d[1] + d[2]) : 0;
  });
  return lengths.every((x) => x >= 2 * PITCH) && new Set(corners.map(String)).size === 4;
}
function validPieces(p) {
  if (!p || typeof p !== "object") return false;
  if (p.plates === undefined) p.plates = [];
  for (const name of ["beams", "plates", "supports", "loads"]) {
    if (!Array.isArray(p[name]) || p[name].length > 2000 || !p[name].every((x) => x && typeof x === "object")) return false;
  }
  const point = (v) => isTriple(v) && onGrid(v, 0.25);
  if (!(p.beams.every((b) => point(b.a) && point(b.b))
    && p.plates.every((q) => Array.isArray(q.corners) && q.corners.length === 4
      && q.corners.every(isTriple) && plateAllowed(q.corners))
    && p.supports.every((s) => point(s.p))
    && p.loads.every((l) => point(l.p) && isTriple(l.f)))) return false;
  const elements = p.plates.reduce((sum, q) => sum + plateGrid(q.corners, true).count, 0);
  return elements <= 20000;
}
// Keep only the known fields, so nothing odd in a file is carried along.
function cleanPieces(p) {
  // Each field must have its expected type; anything else is left out.
  const types = {
    section: "string", material: "string", kind: "string",
    thickness: "number", q: "number", locked: "boolean",
  };
  const pick = (item, names) => Object.fromEntries(names
    .filter((n) => (n === "id" ? ["number", "string"].includes(typeof item[n]) : n in types ? typeof item[n] === types[n]
      : n === "corners" ? Array.isArray(item[n]) : isTriple(item[n])))
    .map((n) => [n, item[n]]));
  return {
    beams: p.beams.map((b) => pick(b, ["id", "a", "b", "section", "material"])),
    plates: p.plates.map((q) => pick(q, ["id", "corners", "thickness", "material", "q"])),
    supports: p.supports.map((s) => pick(s, ["id", "p", "kind"])),
    loads: p.loads.map((l) => pick(l, ["id", "p", "f", "locked"])),
    gravity: p.gravity !== false,
  };
}
function renumber() {
  const ids = [...pieces.beams, ...pieces.plates, ...pieces.supports, ...pieces.loads]
    .map((p) => (typeof p.id === "number" ? p.id : 0));
  nextId = Math.max(0, ...ids) + 1;
}
function challengeStart(id) {
  const fresh = emptyPieces();
  let n = 1;
  fresh.loads = CHALLENGES[id].loads.map((l) => ({ id: n++, p: [...l.p], f: [...l.f], locked: true }));
  return fresh;
}
function load() {
  pieces = mode === "sandbox" ? emptyPieces() : challengeStart(mode);
  let storage = null;
  try { storage = window.localStorage; } catch { /* storage is switched off */ }
  const stored = loadBuild(storage, storeKey(), mode === "sandbox", validPieces);
  if (stored.data) pieces = cleanPieces(stored.data);
  if (stored.protect) {
    protectedStores.add(storeKey());
    toast("A saved build cannot be shown. Autosave is off here so it is not lost.");
  } else if (stored.rejected) {
    toast("An older saved build does not fit the grid rules. It is kept, but not shown.");
  }
  if (mode !== "sandbox") pieces.gravity = true;
  renumber();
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

const decor = new THREE.Group();
scene.add(decor);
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
const preview = new THREE.LineLoop(
  new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0xffffff }));
preview.visible = false;
scene.add(preview);

const unitCylinder = new THREE.CylinderGeometry(1, 1, 1, 16);
const unitBox = new THREE.BoxGeometry(2, 1, 2);
const UP = new THREE.Vector3(0, 0, 1);
const Y = new THREE.Vector3(0, 1, 0);
const v3 = (a) => new THREE.Vector3(a[0], a[1], a[2]);
const arr = (v) => [v.x, v.y, v.z];

function tube(a, b, radius, color, shape) {
  const mesh = new THREE.Mesh(shape === "shs" ? unitBox : unitCylinder,
    new THREE.MeshStandardMaterial({ color, roughness: 0.6 }));
  const d = new THREE.Vector3().subVectors(b, a);
  const length = d.length();
  mesh.position.copy(a).addScaledVector(d, 0.5);
  mesh.scale.set(radius, length, radius);
  if (length > 0) {
    const ex = d.divideScalar(length);
    if (shape === "shs") {
      // Same section axes as the server: y horizontal, z towards up.
      const ey = new THREE.Vector3().crossVectors(UP, ex);
      if (ey.length() > 1e-6) ey.normalize(); else ey.set(1, 0, 0);
      const ez = new THREE.Vector3().crossVectors(ex, ey);
      mesh.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(ez, ex, ey));
    } else {
      mesh.quaternion.setFromUnitVectors(Y, ex);
    }
  }
  return mesh;
}

function utilColor(u) {
  const c = new THREE.Color();
  const lo = new THREE.Color(0x35c46a), mid = new THREE.Color(0xf2d43c), hi = new THREE.Color(0xe5483b);
  if (u >= 1) return new THREE.Color(0xff2bd1);
  return u < 0.5 ? c.lerpColors(lo, mid, u / 0.5) : c.lerpColors(mid, hi, (u - 0.5) / 0.5);
}
function sectionOf(name) {
  return info.sections.find((x) => x.name === name) || { width: 0.2, shape: "chs" };
}

// ---------- plates (geometry shared with the server rules) ----------
function plateGrid(corners, sizeOnly = false) {
  const c = corners.map(v3);
  const nx = Math.round(c[0].distanceTo(c[1]) / PITCH);
  const ny = Math.round(c[0].distanceTo(c[3]) / PITCH);
  if (sizeOnly) return { count: nx * ny };
  const points = [];
  for (let j = 0; j <= ny; j++) {
    for (let i = 0; i <= nx; i++) {
      const u = i / nx, v = j / ny;
      points.push(new THREE.Vector3()
        .addScaledVector(c[0], (1 - u) * (1 - v)).addScaledVector(c[1], u * (1 - v))
        .addScaledVector(c[2], u * v).addScaledVector(c[3], (1 - u) * v));
    }
  }
  return { nx, ny, points };
}
function plateMesh(points, nx, ny, colors, opacity) {
  const position = [], color = [];
  const row = nx + 1;
  for (let j = 0; j < ny; j++) {
    for (let i = 0; i < nx; i++) {
      const q = [j * row + i, j * row + i + 1, (j + 1) * row + i + 1, (j + 1) * row + i].map((k) => points[k]);
      const c = colors[j * nx + i];
      for (const k of [0, 1, 2, 0, 2, 3]) { position.push(q[k].x, q[k].y, q[k].z); color.push(c.r, c.g, c.b); }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  geometry.setAttribute("color", new THREE.Float32BufferAttribute(color, 3));
  geometry.computeVertexNormals();
  return new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({
    vertexColors: true, side: THREE.DoubleSide, roughness: 0.7, transparent: opacity < 1, opacity }));
}
function plateOutline(points, nx, ny, color) {
  const row = nx + 1, loop = [];
  for (let i = 0; i <= nx; i++) loop.push(points[i]);
  for (let j = 1; j <= ny; j++) loop.push(points[j * row + nx]);
  for (let i = nx - 1; i >= 0; i--) loop.push(points[ny * row + i]);
  for (let j = ny - 1; j >= 1; j--) loop.push(points[j * row]);
  return new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(loop), new THREE.LineBasicMaterial({ color }));
}
function rectangle(a, b) {
  // Opposite corners -> four corners of a floor (same level) or a wall (above one grid line).
  const dx = Math.abs(a.x - b.x) > EPS, dy = Math.abs(a.y - b.y) > EPS, dz = Math.abs(a.z - b.z) > EPS;
  if (!dz && dx && dy) return [a, new THREE.Vector3(b.x, a.y, a.z), b, new THREE.Vector3(a.x, b.y, a.z)];
  if (dz && dx && !dy) return [a, new THREE.Vector3(b.x, a.y, a.z), b, new THREE.Vector3(a.x, a.y, b.z)];
  if (dz && dy && !dx) return [a, new THREE.Vector3(a.x, b.y, a.z), b, new THREE.Vector3(a.x, a.y, b.z)];
  return null;
}

// ---------- labels ----------
let labels = [];
function setLabels(items) {
  labels = items;
  $("labels").replaceChildren(...items.map((item) => {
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
const kg = (m) => (m >= 10000 ? `${(m / 1000).toFixed(1)} t` : `${m.toFixed(m < 100 ? 1 : 0)} kg`);

// ---------- drawing ----------
// A "shape" message has displacements but no utilisation or reactions yet.
const hasShape = (r) => !!r && (r.status === "ok" || r.status === "shape");

function deformationScale() {
  const slider = Number($("scale").value);
  if (!hasShape(result)) return 1;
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
function clearGroup(group) {
  for (const child of [...group.children]) {
    group.remove(child);
    if (child.material) child.material.dispose();
    if (child.geometry && child.geometry !== unitBox && child.geometry !== unitCylinder) child.geometry.dispose();
  }
}

function redraw() {
  clearGroup(structure);
  const items = [];
  const ok = result && result.status === "ok";
  const scale = deformationScale();
  const moved = new Map();   // "x,y,z" -> displayed position, for supports and loads
  const key = (p) => p.map((c) => c.toFixed(4)).join(",");
  const grey = new THREE.Color(0x7a8797);
  const unchecked = new THREE.Color(0xb8c4d6);   // deformed, stresses not yet known

  if (hasShape(result)) {
    for (const beam of result.beams) {
      const section = sectionOf(beam.section);
      const pts = beam.points.map((p, i) => v3(p).addScaledVector(v3(beam.disp[i]), scale));
      beam.points.forEach((p, i) => moved.set(key(p), pts[i]));
      for (let i = 0; i < pts.length - 1; i++) {
        structure.add(tube(pts[i], pts[i + 1], section.width / 2, ok ? utilColor(beam.util[i]) : unchecked, section.shape));
      }
      structure.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([v3(beam.points[0]), v3(beam.points.at(-1))]),
        new THREE.LineBasicMaterial({ color: 0x55667a })));
    }
    for (const plate of result.plates) {
      const pts = plate.points.map((p, i) => v3(p).addScaledVector(v3(plate.disp[i]), scale));
      plate.points.forEach((p, i) => moved.set(key(p), pts[i]));
      structure.add(plateMesh(pts, plate.nx, plate.ny, ok ? plate.util.map(utilColor) : new Array(plate.nx * plate.ny).fill(unchecked), 1));
      structure.add(plateOutline(pts, plate.nx, plate.ny, 0x10151c));
    }
  } else {
    for (const beam of pieces.beams) {
      const section = sectionOf(beam.section);
      structure.add(tube(v3(beam.a), v3(beam.b), section.width / 2, grey, section.shape));
    }
    for (const plate of pieces.plates) {
      const grid = plateGrid(plate.corners);
      structure.add(plateMesh(grid.points, grid.nx, grid.ny, new Array(grid.nx * grid.ny).fill(grey), 0.8));
      structure.add(plateOutline(grid.points, grid.nx, grid.ny, 0x10151c));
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
    if (size === 0) continue;
    const head = shown(l.p);
    const length = 0.6 + 0.9 * Math.min(1, size / 100e3);
    const tail = head.clone().addScaledVector(f.clone().normalize(), -length);
    structure.add(new THREE.ArrowHelper(f.clone().normalize(), tail, length, l.locked ? 0xffc04a : 0xff5a4f, 0.25, 0.14));
    items.push({ pos: tail, text: kN(size), cls: "load" });
  }
  setLabels(items);
}

function drawDecor() {
  clearGroup(decor);
  const challenge = CHALLENGES[mode];
  for (const box of (challenge && challenge.decor) || []) {
    const size = box.max.map((c, i) => c - box.min[i]);
    const mesh = new THREE.Mesh(new THREE.BoxGeometry(...size),
      new THREE.MeshStandardMaterial({ color: 0x3b4a3f, roughness: 1, transparent: true, opacity: 0.85 }));
    mesh.position.set(...box.min.map((c, i) => c + size[i] / 2));
    decor.add(mesh);
  }
}

// ---------- HUD ----------
function showStatus() {
  const el = $("status");
  const r = result;
  const parts = `${pieces.beams.length} beams, ${pieces.plates.length} plates`;
  if (r && r.status === "ok") {
    const over = r.max_utilisation >= 1;
    el.className = over ? "status over" : "status ok";
    el.textContent = over ? "Overstressed: the material yields" : "Stable";
    $("maxDisp").textContent = `${(r.max_displacement * 1000).toFixed(2)} mm`;
    $("maxUtil").textContent = `${(r.max_utilisation * 100).toFixed(1)} %`;
    $("mass").textContent = kg(r.mass);
    $("size").textContent = `${parts}, ${r.dofs} DOF`;
  } else if (r && r.status === "shape") {
    el.className = "status";
    el.textContent = "Checking stresses";
    $("maxDisp").textContent = `${(r.max_displacement * 1000).toFixed(2)} mm`;
    $("maxUtil").textContent = "-";
    $("mass").textContent = kg(r.mass);
    $("size").textContent = parts;
    $("timing").textContent = "-";
  } else {
    el.className = r ? `status ${r.status}` : "status";
    el.textContent = r ? (r.message || r.status) : "Solving";
    $("maxDisp").textContent = "-";
    $("maxUtil").textContent = "-";
    $("mass").textContent = "-";
    $("size").textContent = parts;
    if (!r) $("timing").textContent = "-";
  }
  showChallenge();
}

function showChallenge() {
  const challenge = CHALLENGES[mode];
  $("challenge").hidden = !challenge;
  if (!challenge) return;
  const r = result;
  const ok = !!r && r.status === "ok";
  // With status ok every locked load is on the structure: the server refuses otherwise.
  const checks = [
    [ok, "The load is carried"],
    [ok && r.max_utilisation < 1, "Nothing yields (below 100 %)"],
    [ok && r.max_displacement <= challenge.maxDeflection,
      `Deflection at most ${(challenge.maxDeflection * 1000).toFixed(0)} mm`],
    [!drag && pieces.supports.every((s) => challenge.supportOk(s.p)), "Supports stand where allowed"],
  ];
  $("challengeTitle").textContent = challenge.title;
  $("challengeText").textContent = challenge.text;
  $("checks").replaceChildren(...checks.map(([pass, text]) => {
    const el = document.createElement("div");
    el.className = pass ? "pass" : "";
    el.textContent = `${pass ? "✓" : "✗"} ${text}`;
    return el;
  }));
  const bestKey = `anyfegame.best.${mode}`;
  let best = Number(localStorage.getItem(bestKey)) || null;
  if (ok && checks.every(([pass]) => pass)) {   // never scored from a shape
    if (!best || r.mass < best) { best = r.mass; localStorage.setItem(bestKey, String(best)); }
    $("status").textContent = `Solved with ${kg(r.mass)}`;
  } else if (r && r.status === "invalid" && /load: not on/.test(r.message || "")) {
    $("status").textContent = "The load is not carried yet.";
  }
  $("best").textContent = best ? kg(best) : "-";
}

// ---------- solving ----------
let inFlight = false, dirty = false;
async function solve() {
  if (inFlight) { dirty = true; return; }
  inFlight = true;
  const sent = JSON.stringify(pieces);
  const start = performance.now();
  // Only an answer for the pieces as they are now is shown.
  const current = () => sent === JSON.stringify(pieces);
  const show = (message) => { result = message; showStatus(); redraw(); };
  let answer;
  try {
    const response = await fetch("/api/solve_stream", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: sent });
    if (!response.ok) throw new Error(`server answered ${response.status}`);
    answer = await readAnswer(response.body, (shape) => {
      // A shape never takes the place of a final answer for the same pieces.
      if (current() && (!result || result.status === "shape")) show(shape);
    });
  } catch (error) {
    answer = { status: "error", message: `No answer from the solver: ${error.message}` };
  }
  inFlight = false;
  if (current()) {
    const trip = performance.now() - start;
    show(answer);   // a refusal removes the deformed shape
    $("timing").textContent = answer.status === "ok"
      ? `${(answer.solve_seconds * 1000).toFixed(1)} / ${trip.toFixed(0)} ms` : `- / ${trip.toFixed(0)} ms`;
  }
  if (dirty) { dirty = false; solve(); }
}
function changed() { save(); result = null; showStatus(); redraw(); solve(); }

// ---------- picking ----------
const raycaster = new THREE.Raycaster();
const mouse = { x: 0, y: 0 };
let cursor = new THREE.Vector3();

function screenOf(p) {
  const q = p.clone().project(camera);
  return { x: (q.x * 0.5 + 0.5) * canvas.clientWidth, y: (-q.y * 0.5 + 0.5) * canvas.clientHeight, z: q.z };
}
function snapPoints() {
  const out = [];
  for (const b of pieces.beams) out.push(v3(b.a), v3(b.b));
  for (const q of pieces.plates) out.push(...q.corners.map(v3));
  return out;
}
function updateCursor() {
  if (drag && !drag.active) {
    if (Math.hypot(mouse.x - drag.down.x, mouse.y - drag.down.y) < 5) return;
    drag.active = true;
  }
  // Snap to a nearby beam end or plate corner first, otherwise to the 1 m grid on the build level.
  let best = null, bestDistance = 14;
  for (const p of snapPoints()) {
    if (drag && p.distanceTo(drag.at) < EPS) continue;
    const s = screenOf(p);
    const d = Math.hypot(s.x - mouse.x, s.y - mouse.y);
    if (s.z < 1 && d < bestDistance) { best = p; bestDistance = d; }
  }
  if (!best) {
    const ndc = new THREE.Vector2(mouse.x / canvas.clientWidth * 2 - 1, -mouse.y / canvas.clientHeight * 2 + 1);
    raycaster.setFromCamera(ndc, camera);
    const hit = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(new THREE.Plane(UP, -level), hit)) return;
    best = new THREE.Vector3(Math.round(hit.x), Math.round(hit.y), level);
  }
  cursor = best;
  cursorMesh.position.copy(cursor);
  dropLine.geometry.setFromPoints([cursor, new THREE.Vector3(cursor.x, cursor.y, 0)]);
  $("cursor").textContent = `${cursor.x}, ${cursor.y}, ${cursor.z}`;
  if (drag) dragTo(cursor);
  preview.visible = false;
  if (chainStart && tool === "beam") {
    preview.geometry.setFromPoints([chainStart, cursor]);
    preview.visible = true;
  } else if (chainStart && tool === "plate") {
    const corners = rectangle(chainStart, cursor);
    preview.geometry.setFromPoints(corners || [chainStart, cursor]);
    preview.visible = true;
  }
}
function onBeam(p) {
  for (const b of pieces.beams) {
    const a = v3(b.a), d = v3(b.b).sub(a);
    const t = THREE.MathUtils.clamp(p.clone().sub(a).dot(d) / d.lengthSq(), 0, 1);
    if (a.addScaledVector(d, t).distanceTo(p) < EPS) return true;
  }
  return false;
}
function onPlateNode(p) {
  return pieces.plates.some((q) => plateGrid(q.corners).points.some((n) => n.distanceTo(p) < EPS));
}
const onStructure = (p) => onBeam(p) || onPlateNode(p);
function samePoint(a, p) { return v3(a).distanceTo(p) < EPS; }

function toast(text) {
  const el = $("toast");
  el.textContent = text;
  el.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove("show"), 2200);
}

function eraseAtMouse() {
  let best = null, bestDistance = 14;
  const consider = (list, index, d) => { if (d < bestDistance) { best = [list, index]; bestDistance = d; } };
  const point = (p) => { const s = screenOf(v3(p)); return Math.hypot(s.x - mouse.x, s.y - mouse.y) - 6; };
  pieces.supports.forEach((s, i) => consider("supports", i, point(s.p)));
  pieces.loads.forEach((l, i) => { if (!l.locked) consider("loads", i, point(l.p)); });
  pieces.beams.forEach((b, i) => {
    const a = screenOf(v3(b.a)), c = screenOf(v3(b.b));
    const dx = c.x - a.x, dy = c.y - a.y;
    const t = THREE.MathUtils.clamp(((mouse.x - a.x) * dx + (mouse.y - a.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
    consider("beams", i, Math.hypot(a.x + t * dx - mouse.x, a.y + t * dy - mouse.y));
  });
  pieces.plates.forEach((q, i) => {
    // Inside the plate's outline on screen; anything nearer the pointer wins.
    const s = q.corners.map((c) => screenOf(v3(c)));
    const sides = s.map((a, k) => {
      const b = s[(k + 1) % 4];
      return (b.x - a.x) * (mouse.y - a.y) - (b.y - a.y) * (mouse.x - a.x);
    });
    if (sides.every((x) => x >= 0) || sides.every((x) => x <= 0)) {
      // Of the plates under the pointer, the one nearest the camera.
      const centre = q.corners.map(v3).reduce((a, c) => a.add(c), new THREE.Vector3()).multiplyScalar(0.25);
      const depth = camera.position.distanceTo(centre);
      if (bestDistance > 13 || (best && best[0] === "plates" && depth < best[2])) {
        best = ["plates", i, depth];
        bestDistance = 13;
      }
    }
  });
  if (!best) return;
  snapshot();
  // Supports and loads that sat on the erased piece go with it; others are left alone.
  const held = (x) => x.locked || !onStructure(v3(x.p));
  const keepSupports = pieces.supports.map(held), keepLoads = pieces.loads.map(held);
  if (best[0] === "supports") keepSupports.splice(best[1], 1);
  if (best[0] === "loads") keepLoads.splice(best[1], 1);
  pieces[best[0]].splice(best[1], 1);
  pieces.supports = pieces.supports.filter((s, i) => keepSupports[i] || onStructure(v3(s.p)));
  pieces.loads = pieces.loads.filter((l, i) => keepLoads[i] || onStructure(v3(l.p)));
  changed();
}

// ---------- move tool ----------
function hasDuplicateOrEmptyBeam(beams) {
  const seen = new Set();
  for (const b of beams) {
    if (samePoint(b.a, v3(b.b))) return true;
    const k = [b.a.join(","), b.b.join(",")].sort().join("|");
    if (seen.has(k)) return true;
    seen.add(k);
  }
  return false;
}
function startDrag() {
  let grab = null, bestDistance = 14;
  const points = [
    ...pieces.beams.flatMap((b) => [v3(b.a), v3(b.b)]),
    ...pieces.supports.map((s) => v3(s.p)),
    ...pieces.loads.filter((l) => !l.locked).map((l) => v3(l.p)),
  ];
  for (const p of points) {
    const s = screenOf(p);
    const d = Math.hypot(s.x - mouse.x, s.y - mouse.y);
    if (s.z < 1 && d < bestDistance) { grab = p; bestDistance = d; }
  }
  if (!grab) return toast("Grab a beam end, a support or a load.");
  // Supports and loads either sit on the grabbed point, or ride along the beam they are on.
  const attach = (piece) => {
    const q = v3(piece.p);
    if (piece.locked) return { kind: "free" };
    if (q.distanceTo(grab) < EPS) return { kind: "grabbed" };
    for (let i = 0; i < pieces.beams.length; i++) {
      const a = v3(pieces.beams[i].a), d = v3(pieces.beams[i].b).sub(a);
      const t = THREE.MathUtils.clamp(q.clone().sub(a).dot(d) / d.lengthSq(), 0, 1);
      if (a.clone().addScaledVector(d, t).distanceTo(q) < EPS) {
        if (t < 1e-9) return { kind: "end", beam: i, end: "a" };
        if (t > 1 - 1e-9) return { kind: "end", beam: i, end: "b" };
        return { kind: "span", beam: i, t };
      }
    }
    return { kind: "free" };
  };
  drag = {
    from: grab.clone(), at: grab.clone(), before: JSON.stringify(pieces), moved: false, active: false,
    down: { x: mouse.x, y: mouse.y },
    supports: pieces.supports.map(attach),
    loads: pieces.loads.map(attach),
  };
}
function dragTo(target) {
  if (target.distanceTo(drag.at) < EPS) return;
  const next = JSON.parse(drag.before);
  const to = arr(target);
  for (const b of next.beams) {
    if (samePoint(b.a, drag.from)) b.a = to;
    if (samePoint(b.b, drag.from)) b.b = to;
  }
  if (hasDuplicateOrEmptyBeam(next.beams)) return;
  const place = (piece, how) => {
    if (how.kind === "grabbed") piece.p = to;
    else if (how.kind === "end") piece.p = [...next.beams[how.beam][how.end]];
    else if (how.kind === "span") {
      const a = v3(next.beams[how.beam].a), b = v3(next.beams[how.beam].b);
      // Remove rounding noise: a point that is on the grid must be exactly on it.
      piece.p = arr(a.lerp(b, how.t)).map((c) =>
        (Math.abs(c * 4 - Math.round(c * 4)) < 1e-6 ? Math.round(c * 4) / 4 : c));
    }
  };
  next.supports.forEach((s, i) => place(s, drag.supports[i]));
  next.loads.forEach((l, i) => place(l, drag.loads[i]));
  pieces = next;
  drag.at = target.clone();
  drag.moved = true;
  changed();
}
function endDrag() {
  if (!drag) return;
  const finished = drag;
  drag = null;
  if (!finished.moved) return;
  const challenge = CHALLENGES[mode];
  if (!validPieces(JSON.parse(JSON.stringify(pieces)))) {
    pieces = JSON.parse(finished.before);
    toast("Everything must stay on the grid; plates must stay rectangles of at least 1 m.");
    changed();
    return;
  }
  const loose = [...pieces.supports, ...pieces.loads].some((x) => !x.locked && !onStructure(v3(x.p)));
  const stacked = pieces.supports.some((s, i) => pieces.supports.some((o, j) => j < i && samePoint(o.p, v3(s.p))));
  const banned = challenge && pieces.supports.some((s) => !challenge.supportOk(s.p));
  if (loose || stacked || banned) {
    pieces = JSON.parse(finished.before);
    toast(loose ? "Supports and loads must sit on the structure."
      : stacked ? "Two supports cannot share a point." : challenge.supportHint);
    changed();
    return;
  }
  history.push(finished.before);
  showStatus();   // the challenge checks wait for the drag to end
}

// ---------- files ----------
function exportText() {
  return JSON.stringify({ format: "anyfegame", version: 1, pieces }, null, 1);
}
function importText(text) {
  let doc;
  try { doc = JSON.parse(text); } catch { return toast("Not a readable file."); }
  if (!doc || doc.format !== "anyfegame" || doc.version !== 1 || !validPieces(doc.pieces)) {
    return toast("Not an ANYfeGame file.");
  }
  if (mode !== "sandbox") setMode("sandbox");
  snapshot();
  pieces = cleanPieces(doc.pieces);
  for (const l of pieces.loads) delete l.locked;
  renumber();
  chainStart = null;
  $("gravity").checked = pieces.gravity !== false;
  changed();
}
function saveFile() {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([exportText()], { type: "application/json" }));
  link.download = "structure.anyfegame.json";
  link.click();
  URL.revokeObjectURL(link.href);
}

// ---------- building ----------
function act() {
  const p = cursor.clone();
  const challenge = CHALLENGES[mode];
  if (tool !== "move" && tool !== "erase" && !onGrid(arr(p), 0.25)) {
    return toast("Outside the building area (100 m) or off the grid.");
  }
  if (tool === "move") {
    startDrag();
  } else if (tool === "beam") {
    if (!chainStart) { chainStart = p; return; }
    if (chainStart.distanceTo(p) < EPS) return;
    const beam = { id: nextId, a: arr(chainStart), b: arr(p), section: $("section").value, material: $("material").value };
    if (hasDuplicateOrEmptyBeam([...pieces.beams, beam])) return toast("There is already a beam there.");
    snapshot();
    nextId++;
    pieces.beams.push(beam);
    chainStart = p;
    changed();
  } else if (tool === "plate") {
    if (!chainStart) { chainStart = p; return; }
    const corners = rectangle(chainStart, p);
    if (!corners) return toast("Pick the opposite corner: on the same level for a floor, or straight above a grid line for a wall.");
    if (!plateAllowed(corners.map(arr))) return toast("A plate needs corners on the 0.5 m grid and sides of at least 1 m.");
    const same = (q) => q.corners.every((c) => corners.some((k) => samePoint(c, k)));
    if (pieces.plates.some(same)) return toast("There is already a plate there.");
    snapshot();
    pieces.plates.push({
      id: nextId++, corners: corners.map(arr), thickness: Number($("thickness").value),
      material: $("material").value, q: Number($("q").value) * 1000,
    });
    chainStart = null;
    changed();
  } else if (tool === "fixed" || tool === "pinned") {
    if (!onStructure(p)) return toast("A support must sit on a beam or on a plate grid point.");
    if (challenge && !challenge.supportOk(arr(p))) return toast(challenge.supportHint);
    snapshot();
    pieces.supports = pieces.supports.filter((s) => !samePoint(s.p, p));
    pieces.supports.push({ id: nextId++, p: arr(p), kind: tool });
    changed();
  } else if (tool === "load") {
    if (challenge) return toast("The load is fixed in a challenge.");
    if (!onStructure(p)) return toast("A load must sit on a beam or on a plate grid point.");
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
  endDrag();
  tool = name;
  chainStart = null;
  for (const b of document.querySelectorAll("#hotbar button")) b.classList.toggle("active", b.dataset.tool === name);
  updateCursor();
}
function setLevel(z) {
  level = Math.max(0, Math.min(40, z));
  levelGrid.position.z = level;
  levelGrid.visible = level > 0;
  $("level").textContent = `${level} m`;
  updateCursor();
}
function setMode(next) {
  endDrag();
  mode = next;
  $("mode").value = next;
  history = [];
  chainStart = null;
  load();
  $("gravity").checked = pieces.gravity !== false;
  $("gravity").disabled = mode !== "sandbox";
  $("example").disabled = mode !== "sandbox";
  drawDecor();
  changed();
}
function undo() {
  if (!history.length) return;
  endDrag();
  pieces = JSON.parse(history.pop());
  chainStart = null;
  $("gravity").checked = pieces.gravity !== false;
  changed();
}
function example() {
  endDrag();
  chainStart = null;
  snapshot();
  let id = nextId;
  const s = $("section").value, m = $("material").value;
  pieces = {
    beams: [
      { id: id++, a: [0, 0, 0], b: [0, 0, 3], section: s, material: m },
      { id: id++, a: [0, 0, 3], b: [4, 0, 3], section: s, material: m },
      { id: id++, a: [4, 0, 3], b: [4, 0, 0], section: s, material: m },
    ],
    plates: [],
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
window.addEventListener("pointerup", (e) => { if (e.button === 0) endDrag(); });
canvas.addEventListener("contextmenu", (e) => e.preventDefault());
window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  const tools = { 1: "beam", 2: "fixed", 3: "pinned", 4: "load", 5: "erase", 6: "move", 7: "plate" };
  if (tools[e.key]) setTool(tools[e.key]);
  else if (e.key === "q" || e.key === "Q") setLevel(level - 1);
  else if (e.key === "e" || e.key === "E") setLevel(level + 1);
  else if (e.key === "Escape") { chainStart = null; updateCursor(); }
  else if ((e.key === "g" || e.key === "G") && mode === "sandbox") {
    $("gravity").checked = !$("gravity").checked;
    $("gravity").dispatchEvent(new Event("change"));
  } else if ((e.ctrlKey || e.metaKey) && e.key === "z") { e.preventDefault(); undo(); }
});
for (const b of document.querySelectorAll("#hotbar button")) b.addEventListener("click", () => setTool(b.dataset.tool));
$("undo").addEventListener("click", undo);
$("example").addEventListener("click", example);
$("clear").addEventListener("click", () => {
  endDrag();
  snapshot();
  pieces = mode === "sandbox" ? { ...emptyPieces(), gravity: $("gravity").checked } : challengeStart(mode);
  renumber();
  chainStart = null;
  changed();
});
$("save").addEventListener("click", saveFile);
$("open").addEventListener("click", () => $("file").click());
let fileRequest = 0;
$("file").addEventListener("change", async () => {
  const file = $("file").files[0];
  const mine = ++fileRequest;
  $("file").value = "";
  if (!file) return;
  const text = await file.text();
  if (mine === fileRequest) importText(text);   // the latest choice wins
});
$("mode").addEventListener("change", () => { const next = $("mode").value; $("mode").value = mode; save(); setMode(next); $("mode").blur(); });
$("gravity").addEventListener("change", () => {
  endDrag();
  snapshot();
  pieces.gravity = $("gravity").checked;
  changed();
});
$("load").addEventListener("input", () => { $("loadValue").textContent = `${$("load").value} kN`; });
$("q").addEventListener("input", () => { $("qValue").textContent = `${$("q").value} kN/m2`; });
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
  get mode() { return mode; },
  screenOf: (p) => screenOf(v3(p)),
  setLevel, setTool, setMode, exportText, importText,
};

async function start() {
  resize();
  $("mode").replaceChildren(new Option("Sandbox", "sandbox"),
    ...Object.entries(CHALLENGES).map(([id, c]) => new Option(`Challenge: ${c.title}`, id)));
  try {
    info = await (await fetch("/api/info")).json();
    $("versions").textContent = `${info.version} · ANYfeSolver ${info.solver}`;
    $("section").replaceChildren(...info.sections.map((s) => new Option(s.label, s.name)));
    $("section").value = info.default_section;
    $("material").replaceChildren(...info.materials.map((m) => new Option(m.label, m.name)));
    $("material").value = info.default_material;
  } catch { toast("Server not reachable."); }
  setTool("beam");
  setLevel(0);
  setMode("sandbox");
  frame();
}
start();
