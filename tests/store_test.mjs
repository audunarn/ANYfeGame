import assert from "node:assert/strict";
import test from "node:test";
import { loadBuild } from "../src/anyfegame/web/store.js";

const KEY = "anyfegame.pieces.v2";
const valid = (p) => Array.isArray(p.beams) && p.beams.every((b) => b.ok !== false);
function storage(values = {}, fail = {}) {
  const map = new Map(Object.entries(values));
  return {
    map,
    getItem(k) { if (fail.get && k.includes(fail.get)) throw new Error("get"); return map.has(k) ? map.get(k) : null; },
    setItem(k, v) { if (fail.set && k.includes(fail.set)) throw new Error("set"); map.set(k, v); },
  };
}
const build = (extra) => JSON.stringify({ beams: [{ ...extra }] });

test("a valid build is loaded", () => {
  const out = loadBuild(storage({ [KEY]: build({ id: 1 }) }), KEY, true, valid);
  assert.equal(out.data.beams[0].id, 1);
  assert.equal(out.protect, false);
});

test("a rejected build is backed up, and a second one does not replace it", () => {
  const s = storage({ [KEY]: build({ ok: false, n: 1 }) });
  assert.equal(loadBuild(s, KEY, true, valid).rejected, true);
  s.map.set(KEY, build({ ok: false, n: 2 }));
  loadBuild(s, KEY, true, valid);
  assert.equal(s.map.get(`${KEY}.rejected`), build({ ok: false, n: 1 }));
  assert.equal(s.map.get(`${KEY}.rejected.2`), build({ ok: false, n: 2 }));
});

test("unreadable text is kept", () => {
  const s = storage({ [KEY]: "{oops" });
  assert.equal(loadBuild(s, KEY, true, valid).rejected, true);
  assert.equal(s.map.get(`${KEY}.rejected`), "{oops");
});

for (const fail of [{ set: "rejected" }, { get: "rejected" }, { get: KEY }]) {
  test(`the store is protected when storage fails: ${JSON.stringify(fail)}`, () => {
    const out = loadBuild(storage({ [KEY]: build({ ok: false }) }, fail), KEY, true, valid);
    assert.equal(out.protect, true);
    assert.equal(out.data, null);
  });
}

test("a stored null does not hide the old save", () => {
  const s = storage({ [KEY]: "null", "anyfegame.pieces.v1": build({ section: "light" }) });
  assert.equal(loadBuild(s, KEY, true, valid).data.beams[0].section, "shs100x5");
});

test("only the old store has its section names changed", () => {
  for (const section of ["light", "constructor"]) {
    assert.equal(loadBuild(storage({ [KEY]: build({ section }) }), KEY, true, valid).data.beams[0].section, section);
  }
  const old = storage({ "anyfegame.pieces.v1": build({ section: "constructor" }) });
  assert.equal(loadBuild(old, KEY, true, valid).data.beams[0].section, "constructor");
});

test("challenge stores ignore the old sandbox save", () => {
  const out = loadBuild(storage({ "anyfegame.pieces.v1": build({}) }), `${KEY}:mast`, false, valid);
  assert.deepEqual(out, { data: null, rejected: false, protect: false });
});
