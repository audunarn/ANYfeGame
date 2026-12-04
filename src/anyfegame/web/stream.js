// The answer to one solve: lines of JSON, "shape" messages first, then the final one.

const failed = (why) => ({ status: "error", message: `No answer from the solver: ${why}` });

// Takes text in any pieces and calls onLine once for every complete, non-empty line.
export function lineSplitter(onLine) {
  let rest = "";
  return (text) => {
    const parts = (rest + text).split("\n");
    rest = parts.pop();
    for (const part of parts) if (part.trim()) onLine(part);
  };
}

// Reads the stream up to the final message and returns the final answer. onShape is called for
// each shape message that comes before it. A stream that breaks off, or holds a
// line that cannot be read, gives an error answer: a shape alone is never final.
export async function readAnswer(body, onShape) {
  let final = null;
  const push = lineSplitter((line) => {
    if (final) return;
    const message = JSON.parse(line);
    if (!message || typeof message.status !== "string") throw new Error("unreadable message");
    if (message.status === "shape") onShape(message);
    else final = message;
  });
  try {
    const reader = body.getReader();
    const decoder = new TextDecoder();
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      push(decoder.decode(value, { stream: true }));
      if (final) {
        reader.cancel().catch(() => {});   // nothing after the final answer is wanted
        return final;
      }
    }
    push(`${decoder.decode()}\n`);
  } catch (error) {
    return final || failed(error.message);
  }
  return final || failed("the answer broke off");
}
