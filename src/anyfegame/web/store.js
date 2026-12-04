// Browser autosave: reading a stored build without ever destroying one.

const OLD_STORE = "anyfegame.pieces.v1";
const OLD_SECTIONS = { light: "shs100x5", medium: "shs200x8", heavy: "shs300x12" };

// Keep a build that cannot be shown under a free key. Returns false if that was not possible.
function keepRejected(storage, key, text) {
  try {
    const base = `${key}.rejected`;
    let target = base;
    for (let n = 2; storage.getItem(target) !== null && storage.getItem(target) !== text; n++) {
      target = `${base}.${n}`;
    }
    storage.setItem(target, text);
    return true;
  } catch {
    return false;
  }
}

function parse(text) {
  try { return JSON.parse(text); } catch { return undefined; }
}

// Returns { data, rejected, protect }:
//   data      the stored build if it fits the rules, else null
//   rejected  a stored build exists but cannot be shown
//   protect   it could not be backed up either: the store must not be written
export function loadBuild(storage, key, sandbox, valid) {
  let text, data;
  try {
    text = storage.getItem(key);
    data = text === null ? null : parse(text);
    if (data === null && sandbox) {
      const old = storage.getItem(OLD_STORE);
      if (old !== null) {
        text = old;
        data = parse(old);
        for (const beam of (data && Array.isArray(data.beams) && data.beams) || []) {
          if (beam && Object.hasOwn(OLD_SECTIONS, beam.section)) beam.section = OLD_SECTIONS[beam.section];
        }
      }
    }
  } catch {
    return { data: null, rejected: true, protect: true };
  }
  if (data === null) return { data: null, rejected: false, protect: false };
  let fits = false;
  try { fits = data !== undefined && valid(data); } catch { fits = false; }
  if (fits) return { data, rejected: false, protect: false };
  return { data: null, rejected: true, protect: !keepRejected(storage, key, text) };
}
