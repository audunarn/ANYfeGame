import assert from "node:assert/strict";
import test from "node:test";
import { lineSplitter, readAnswer } from "../src/anyfegame/web/stream.js";

const bytes = (text) => new TextEncoder().encode(text);
function body(chunks, error) {
  return new ReadableStream({
    pull(controller) {
      if (chunks.length) controller.enqueue(chunks.shift());
      else if (error) controller.error(new Error(error));
      else controller.close();
    },
  });
}
async function read(chunks, error) {
  const shapes = [];
  const answer = await readAnswer(body(chunks, error), (s) => shapes.push(s));
  return { shapes, answer };
}
const SHAPE = '{"status":"shape","n":1,"id":"æø"}';   // two-byte characters
const OK = '{"status":"ok","n":2}';

test("lines are put together from any pieces", () => {
  const out = [];
  const push = lineSplitter((l) => out.push(l));
  for (const piece of ["ab", "c\nd", "", "e\n\n", "f"]) push(piece);
  assert.deepEqual(out, ["abc", "de"]);
});

test("a stream split anywhere gives the same messages", async () => {
  const all = bytes(`${SHAPE}\n${OK}\n`);
  for (let cut = 0; cut <= all.length; cut++) {
    const { shapes, answer } = await read([all.slice(0, cut), all.slice(cut)]);
    assert.deepEqual(shapes, [JSON.parse(SHAPE)]);
    assert.deepEqual(answer, JSON.parse(OK));
  }
  const { shapes, answer } = await read([...all].map((b) => Uint8Array.of(b)));
  assert.equal(shapes[0].id, "æø");
  assert.equal(answer.n, 2);
});

test("a second shape is passed on, and the final line needs no newline", async () => {
  const { shapes, answer } = await read([bytes(`${SHAPE}\n${SHAPE}\n${OK}`)]);
  assert.equal(shapes.length, 2);
  assert.equal(answer.status, "ok");
});

test("a refusal alone, or after a shape, is the answer", async () => {
  const refusal = '{"status":"unstable","message":"no"}\n';
  assert.equal((await read([bytes(refusal)])).answer.status, "unstable");
  assert.equal((await read([bytes(`${SHAPE}\n${refusal}`)])).answer.status, "unstable");
});

for (const [name, text, error] of [
  ["ends after a shape", `${SHAPE}\n`],
  ["is empty", ""],
  ["is cut inside the final line", `${SHAPE}\n{"status":"o`],
  ["holds rubbish", `${SHAPE}\n<html>\n`],
  ["holds a message without status", "null\n"],
  ["fails", `${SHAPE}\n`, "gone"],
]) {
  test(`an error answer when the stream ${name}`, async () => {
    const { answer } = await read([bytes(text)], error);
    assert.equal(answer.status, "error");
    assert.deepEqual(Object.keys(answer), ["status", "message"]);
  });
}

test("the final line ends the reading even if the stream stays open", async () => {
  let cancelled = false;
  const open = new ReadableStream({
    start(c) { c.enqueue(bytes(`${OK}\n`)); },
    cancel() { cancelled = true; },
  });
  let timer;
  const late = new Promise((resolve) => { timer = setTimeout(() => resolve("hung"), 1000); });
  const answer = await Promise.race([readAnswer(open, () => {}), late]);
  clearTimeout(timer);
  assert.deepEqual(answer, JSON.parse(OK));
  assert.equal(cancelled, true);
});
