// Web worker: photo in, attention score (1-100) out. Runs on the visitor's device; the photo is never uploaded.
import * as ort from "./ort/ort.wasm.min.mjs";
ort.env.wasm.wasmPaths = new URL("./ort/", import.meta.url).href;
ort.env.wasm.numThreads = 1; // more threads need special server headers that free static hosts do not send

const SIZE = 224;
let session;
const load = () => session ??= start().catch(e => { session = null; throw e; }); // a failed download can be tried again

async function start() {
  const r = await fetch(new URL("./model/attention_int8.onnx.gz", import.meta.url));
  if (!r.ok) throw new Error(`model download failed: ${r.status}`);
  const total = Number(r.headers.get("content-length")); let got = 0, shown = -1;
  const count = new TransformStream({ transform(part, out) {
    got += part.length; out.enqueue(part);
    const percent = Math.min(100, Math.floor(100 * got / total));
    if (total && percent > shown) postMessage({ progress: shown = percent });
  } });
  const model = await new Response(r.body.pipeThrough(count).pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  return ort.InferenceSession.create(new Uint8Array(model), { executionProviders: ["wasm"] });
}

async function pixels(blob) {
  const full = await createImageBitmap(blob);
  const k = SIZE / Math.min(full.width, full.height);
  const w = Math.max(SIZE, Math.floor(full.width * k)), h = Math.max(SIZE, Math.floor(full.height * k));
  const small = await createImageBitmap(full, { resizeWidth: w, resizeHeight: h, resizeQuality: "high" });
  full.close();
  const ctx = new OffscreenCanvas(SIZE, SIZE).getContext("2d", { willReadFrequently: true });
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, SIZE, SIZE);
  ctx.drawImage(small, -Math.round((w - SIZE) / 2), -Math.round((h - SIZE) / 2));
  small.close();
  const rgba = ctx.getImageData(0, 0, SIZE, SIZE).data, rgb = new Float32Array(SIZE * SIZE * 3);
  for (let i = 0, j = 0; i < rgba.length; i += 4) { rgb[j++] = rgba[i]; rgb[j++] = rgba[i + 1]; rgb[j++] = rgba[i + 2]; }
  return rgb;
}

self.onmessage = async ({ data: { id, blob } }) => {
  try {
    const s = await load();
    if (!blob) return postMessage({ id, ready: true });
    const t = performance.now();
    const rgb = new ort.Tensor("float32", await pixels(blob), [1, SIZE, SIZE, 3]);
    const { score } = await s.run({ rgb });
    postMessage({ id, score: score.data[0], ms: performance.now() - t });
  } catch (e) {
    postMessage({ id, error: String(e?.message ?? e) });
  }
};
