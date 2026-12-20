/**
 * On-device person detector Web Worker (YOLOv8n, FP16 weights with FP32 I/O wrapper, WebGPU -> WASM fallback).
 *
 * Replaces the hand-rolled colour-blob player finder with a real neural person detector,
 * the same role YOLOv8 plays in abdullahtarek/tennis_analysis, but running 100% on the phone/laptop GPU.
 *
 * Input : 640x640 letterboxed RGB (16:9 frame drawn into 640x360 band, 140px gray padding top & bottom)
 * Output: persons as normalized 0..1000 boxes in ORIGINAL frame coordinates.
 */

import * as ort from 'onnxruntime-web/webgpu';

const S = 640;
const PAD_Y = (S - 360) / 2; // 140
const MODEL_URL = '/models/yolov8n_person.onnx';
const NUM_ANCHORS = 8400;
const CONF_THRESH = 0.22;
const IOU_THRESH = 0.5;

let session: ort.InferenceSession | null = null;
let backend: 'webgpu' | 'wasm' = 'wasm';
let initPromise: Promise<void> | null = null;
const input32 = new Float32Array(3 * S * S);
const PAD_VAL = 114 / 255;

async function ensureModel(): Promise<void> {
  if (session) return;
  if (initPromise) return initPromise;
  initPromise = (async () => {
    const t0 = performance.now();
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    const resp = await fetch(MODEL_URL, { cache: 'force-cache' });
    if (!resp.ok) throw new Error(`Failed to fetch person model (${resp.status})`);
    const bytes = new Uint8Array(await resp.arrayBuffer());
    const hasGpu = typeof (self.navigator as Navigator & { gpu?: unknown })?.gpu !== 'undefined';
    if (hasGpu) {
      try {
        session = await ort.InferenceSession.create(bytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        backend = 'webgpu';
      } catch (e) {
        console.warn('[Person] WebGPU init failed, falling back to WASM:', e);
      }
    }
    if (!session) {
      session = await ort.InferenceSession.create(bytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      backend = 'wasm';
    }
    input32.fill(PAD_VAL);
    const warm = await session.run({ images: new ort.Tensor('float32', input32, [1, 3, S, S]) });
    warm.output0?.dispose?.();
    self.postMessage({ type: 'ready', backend, loadMs: Math.round(performance.now() - t0) });
  })();
  return initPromise;
}

interface Det {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  conf: number;
}

function nms(dets: Det[]): Det[] {
  dets.sort((a, b) => b.conf - a.conf);
  const kept: Det[] = [];
  for (const d of dets) {
    let ok = true;
    for (const k of kept) {
      const ix = Math.max(0, Math.min(d.x2, k.x2) - Math.max(d.x1, k.x1));
      const iy = Math.max(0, Math.min(d.y2, k.y2) - Math.max(d.y1, k.y1));
      const inter = ix * iy;
      const uni = (d.x2 - d.x1) * (d.y2 - d.y1) + (k.x2 - k.x1) * (k.y2 - k.y1) - inter;
      if (uni > 0 && inter / uni > IOU_THRESH) {
        ok = false;
        break;
      }
    }
    if (ok) kept.push(d);
    if (kept.length >= 12) break;
  }
  return kept;
}

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  if (!msg || typeof msg !== 'object') return;
  if (msg.type === 'init') {
    try {
      await ensureModel();
    } catch (err) {
      self.postMessage({ type: 'error', message: err instanceof Error ? err.message : String(err) });
    }
    return;
  }
  if (msg.type !== 'frame') return;

  const seq: number = msg.seq;
  const rgba = new Uint8ClampedArray(msg.rgbaBuffer as ArrayBuffer); // S x S RGBA letterboxed by client
  try {
    if (!session) await ensureModel();
    if (!session) {
      self.postMessage({ type: 'result', seq, persons: [], inferMs: 0, backend });
      return;
    }
    const t0 = performance.now();
    const plane = S * S;
    const inv = 1 / 255;
    for (let i = 0; i < plane; i += 1) {
      const p = i * 4;
      input32[i] = rgba[p] * inv;
      input32[plane + i] = rgba[p + 1] * inv;
      input32[2 * plane + i] = rgba[p + 2] * inv;
    }
    const out = await session.run({ images: new ort.Tensor('float32', input32, [1, 3, S, S]) });
    const t = out.output0;
    const raw = (await t.getData()) as Float32Array;
    const get = (i: number) => raw[i];

    const dets: Det[] = [];
    // layout [1, 84, 8400]: row r, anchor a -> r * 8400 + a. row 4 = person class score
    for (let a = 0; a < NUM_ANCHORS; a += 1) {
      const conf = get(4 * NUM_ANCHORS + a);
      if (!(conf >= CONF_THRESH)) continue;
      const cx = get(a);
      const cy = get(NUM_ANCHORS + a);
      const w = get(2 * NUM_ANCHORS + a);
      const h = get(3 * NUM_ANCHORS + a);
      dets.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, conf });
    }
    t.dispose?.();
    const kept = nms(dets);
    const persons = kept
      .map((d) => ({
        x1: Math.round(Math.max(0, Math.min(1000, (d.x1 / S) * 1000))),
        y1: Math.round(Math.max(0, Math.min(1000, ((d.y1 - PAD_Y) / 360) * 1000))),
        x2: Math.round(Math.max(0, Math.min(1000, (d.x2 / S) * 1000))),
        y2: Math.round(Math.max(0, Math.min(1000, ((d.y2 - PAD_Y) / 360) * 1000))),
        conf: Number(d.conf.toFixed(2)),
      }))
      .filter((p) => p.x2 - p.x1 > 6 && p.y2 - p.y1 > 14);
    self.postMessage({
      type: 'result',
      seq,
      persons,
      inferMs: Number((performance.now() - t0).toFixed(1)),
      backend,
    });
  } catch (err) {
    self.postMessage({ type: 'error', seq, message: err instanceof Error ? err.message : String(err) });
  }
};
