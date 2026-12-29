#!/usr/bin/env node
/**
 * Extracts aligned YOLOv8n-pose (5 fps, 640x640 letterboxed) detections for:
 *   1. All 56 verified rallies in `eval/annotations.json` (matching keys in `wasb_eval_56_cache.json`)
 *   2. 15 dead-ball / walking / pre-serve gap clips (12s each, >=3.5s outside all GT rallies),
 *      with BOTH WASB (10 fps) and YOLOv8n-pose (5 fps).
 *
 * Uses Headless Chrome <video> + HTTP Range decoding directly (zero ffmpeg dependency)
 * and runs YOLOv8n-pose & WASB on Metal WebGPU.
 */
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const CHROME_PATH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const VIDEO_PATH = '/Users/vijay.parthasarathy/Downloads/tennis_1798131074116.mp4';
const ANNOTATIONS_PATH = path.join(REPO_ROOT, 'eval', 'annotations.json');
const WASB_CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/wasb/wasb_eval_56_cache.json';
const OUT_CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/pose_and_dead_cache.json';

const ORT_DIR = path.join(REPO_ROOT, 'web', 'public', 'ort');
const ORT_BUNDLE_PATH = path.join(REPO_ROOT, 'web', 'node_modules', 'onnxruntime-web', 'dist', 'ort.webgpu.mjs');
const POSE_MODEL_PATH = path.join(REPO_ROOT, 'web', 'public', 'models', 'yolov8n_person.onnx');
const WASB_MODEL_PATH = path.join(REPO_ROOT, 'web', 'public', 'models', 'wasb_tennis.onnx');

const EXTRACT_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8" /><title>Pose + WASB WebGPU Extractor</title></head>
<body>
<video id="vid" src="/video.mp4" muted playsinline preload="auto" style="width:640px;height:360px"></video>
<script type="module">
import * as ort from '/ort.mjs';
const PS = 640;
const PAD_Y = 140;
const NUM_ANCHORS = 8400;
const CONF_THRESH = 0.22;
const KP_CONF_THRESH = 0.25;
const IOU_THRESH = 0.5;

const WW = 512;
const WH = 288;
const WPLANE = WW * WH;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const vid = document.getElementById('vid');
const pCanvas = document.createElement('canvas');
pCanvas.width = PS; pCanvas.height = PS;
const pCtx = pCanvas.getContext('2d', { willReadFrequently: true });
const wCanvas = document.createElement('canvas');
wCanvas.width = WW; wCanvas.height = WH;
const wCtx = wCanvas.getContext('2d', { willReadFrequently: true });

let poseSess = null;
let wasbSess = null;
let poseBackend = 'wasm';
let wasbBackend = 'wasm';

function nms(dets) {
  dets.sort((a, b) => b.conf - a.conf);
  const kept = [];
  for (const d of dets) {
    let ok = true;
    for (const k of kept) {
      const ix = Math.max(0, Math.min(d.x2, k.x2) - Math.max(d.x1, k.x1));
      const iy = Math.max(0, Math.min(d.y2, k.y2) - Math.max(d.y1, k.y1));
      const inter = ix * iy;
      const uni = (d.x2 - d.x1) * (d.y2 - d.y1) + (k.x2 - k.x1) * (k.y2 - k.y1) - inter;
      if (uni > 0 && inter / uni > IOU_THRESH) { ok = false; break; }
    }
    if (ok) kept.push(d);
    if (kept.length >= 12) break;
  }
  return kept;
}

async function seekTo(sec) {
  const target = Math.max(0, Math.min((vid.duration || 9999) - 0.05, sec));
  if (Math.abs(vid.currentTime - target) < 0.008 && vid.readyState >= 2) return;
  await new Promise((resolve, reject) => {
    const timer = setTimeout(() => { cleanup(); resolve(); }, 4000);
    const onSeeked = () => { cleanup(); resolve(); };
    const onErr = (e) => { cleanup(); reject(e); };
    const cleanup = () => {
      clearTimeout(timer);
      vid.removeEventListener('seeked', onSeeked);
      vid.removeEventListener('error', onErr);
    };
    vid.addEventListener('seeked', onSeeked, { once: true });
    vid.addEventListener('error', onErr, { once: true });
    vid.currentTime = target;
  });
}

window.__initModels = async () => {
  if (vid.readyState < 1) {
    await new Promise((resolve, reject) => {
      vid.addEventListener('loadedmetadata', resolve, { once: true });
      vid.addEventListener('error', reject, { once: true });
    });
  }
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;

  const pBytes = new Uint8Array(await (await fetch('/models/yolov8n_person.onnx')).arrayBuffer());
  const wBytes = new Uint8Array(await (await fetch('/models/wasb_tennis.onnx')).arrayBuffer());

  if (typeof navigator.gpu !== 'undefined') {
    try {
      poseSess = await ort.InferenceSession.create(pBytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
      poseBackend = 'webgpu';
    } catch (e) { console.warn('pose webgpu fail', e); }
    try {
      wasbSess = await ort.InferenceSession.create(wBytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
      wasbBackend = 'webgpu';
    } catch (e) { console.warn('wasb webgpu fail', e); }
  }
  if (!poseSess) poseSess = await ort.InferenceSession.create(pBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
  if (!wasbSess) wasbSess = await ort.InferenceSession.create(wBytes, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });

  const pw = new ort.Tensor('float32', new Float32Array(3 * PS * PS), [1, 3, PS, PS]);
  const po = await poseSess.run({ images: pw });
  po.output0?.dispose?.(); pw.dispose?.();

  const ww = new ort.Tensor('float32', new Float32Array(9 * WPLANE), [1, 9, WH, WW]);
  const wo = await wasbSess.run({ input: ww });
  wo.heatmaps?.dispose?.(); ww.dispose?.();

  return { poseBackend, wasbBackend, duration: vid.duration, width: vid.videoWidth, height: vid.videoHeight };
};

const pInput32 = new Float32Array(3 * PS * PS);
const pPlane = PS * PS;
const inv255 = 1 / 255;

async function runPoseOnCurrentFrame() {
  pCtx.fillStyle = 'rgb(114,114,114)';
  pCtx.fillRect(0, 0, PS, PS);
  pCtx.drawImage(vid, 0, PAD_Y, PS, 360);
  const rgba = pCtx.getImageData(0, 0, PS, PS).data;
  for (let i = 0; i < pPlane; i += 1) {
    const p = i * 4;
    pInput32[i] = rgba[p] * inv255;
    pInput32[pPlane + i] = rgba[p + 1] * inv255;
    pInput32[2 * pPlane + i] = rgba[p + 2] * inv255;
  }
  const t0 = performance.now();
  const tensor = new ort.Tensor('float32', pInput32, [1, 3, PS, PS]);
  const out = await poseSess.run({ images: tensor });
  const raw = await (out.output0.getData ? out.output0.getData() : out.output0.data);
  const isFiniteVal = Number.isFinite(raw[0]);

  const dets = [];
  // layout [1, 84, 8400]: row 4 = person class score
  for (let a = 0; a < NUM_ANCHORS; a += 1) {
    const conf = raw[4 * NUM_ANCHORS + a];
    if (!(conf >= CONF_THRESH)) continue;
    const cx = raw[a];
    const cy = raw[NUM_ANCHORS + a];
    const w = raw[2 * NUM_ANCHORS + a];
    const h = raw[3 * NUM_ANCHORS + a];
    dets.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, conf });
  }
  const kept = nms(dets);
  const persons = kept
    .map((d) => ({
      x1: Math.round(Math.max(0, Math.min(1000, (d.x1 / PS) * 1000))),
      y1: Math.round(Math.max(0, Math.min(1000, ((d.y1 - PAD_Y) / 360) * 1000))),
      x2: Math.round(Math.max(0, Math.min(1000, (d.x2 / PS) * 1000))),
      y2: Math.round(Math.max(0, Math.min(1000, ((d.y2 - PAD_Y) / 360) * 1000))),
      conf: Number(d.conf.toFixed(2)),
    }))
    .filter((p) => p.x2 - p.x1 > 6 && p.y2 - p.y1 > 14);
  out.output0?.dispose?.();
  tensor.dispose?.();
  return { persons, inferMs: performance.now() - t0, isFiniteVal };
}

window.__extractPoseWindow = async (winStart, winDur) => {
  const nFrames = Math.max(1, Math.floor(winDur * 5));
  const frames = [];
  let inferMsTotal = 0;
  let nanCount = 0;
  for (let fi = 0; fi < nFrames; fi += 1) {
    await seekTo(winStart + fi * 0.2);
    const r = await runPoseOnCurrentFrame();
    inferMsTotal += r.inferMs;
    if (!r.isFiniteVal) nanCount += 1;
    frames.push({ fi, persons: r.persons });
  }
  return { inferMsTotal: Math.round(inferMsTotal), nanCount, frames };
};

window.__extractGapWindow = async (winStart, winDur) => {
  const nFrames = Math.max(3, Math.floor(winDur * 10));
  const framePlanes = [new Float32Array(3 * WPLANE), new Float32Array(3 * WPLANE), new Float32Array(3 * WPLANE)];
  const stacked = new Float32Array(9 * WPLANE);
  const visited = new Uint8Array(WPLANE);
  const bfsQ = new Int32Array(WPLANE);
  let head = 0;

  const poseFrames = [];
  const wasbFrames = [];
  let poseMs = 0;
  let wasbMs = 0;
  let nanCount = 0;

  for (let fi = 0; fi < nFrames; fi += 1) {
    await seekTo(winStart + fi * 0.1);
    if (fi % 2 === 0) {
      const pr = await runPoseOnCurrentFrame();
      poseMs += pr.inferMs;
      if (!pr.isFiniteVal) nanCount += 1;
      poseFrames.push({ fi: fi >> 1, persons: pr.persons });
    }
    wCtx.drawImage(vid, 0, 0, WW, WH);
    const rgba = wCtx.getImageData(0, 0, WW, WH).data;
    const dst = framePlanes[head];
    for (let i = 0; i < WPLANE; i += 1) {
      const p = i * 4;
      dst[i] = (rgba[p] * inv255 - MEAN[0]) / STD[0];
      dst[WPLANE + i] = (rgba[p + 1] * inv255 - MEAN[1]) / STD[1];
      dst[2 * WPLANE + i] = (rgba[p + 2] * inv255 - MEAN[2]) / STD[2];
    }
    const curIdx = head;
    const prevIdx = (head + 2) % 3;
    const prev2Idx = (head + 1) % 3;
    head = (head + 1) % 3;
    if (fi < 2) { wasbFrames.push({ fi, blobs: [] }); continue; }

    const t0 = performance.now();
    stacked.set(framePlanes[prev2Idx], 0);
    stacked.set(framePlanes[prevIdx], 3 * WPLANE);
    stacked.set(framePlanes[curIdx], 6 * WPLANE);
    const inputTensor = new ort.Tensor('float32', stacked, [1, 9, WH, WW]);
    const out = await wasbSess.run({ input: inputTensor });
    const rawData = await (out.heatmaps.getData ? out.heatmaps.getData() : out.heatmaps.data);
    wasbMs += performance.now() - t0;

    const chOff = 2 * WPLANE;
    visited.fill(0);
    const blobs = [];
    for (let i = 0; i < WPLANE; i += 1) {
      if (rawData[chOff + i] < 0.45 || visited[i]) continue;
      let qh = 0, qt = 0;
      bfsQ[qt++] = i; visited[i] = 1;
      let sw = 0, sx = 0, sy = 0, pk = 0, area = 0;
      while (qh < qt) {
        const idx = bfsQ[qh++];
        const val = rawData[chOff + idx];
        const y = (idx / WW) | 0;
        const x = idx - y * WW;
        const w = Math.max(0.1, val);
        sw += w; sx += x * w; sy += y * w;
        if (val > pk) pk = val;
        area += 1;
        if (x > 0 && !visited[idx - 1] && rawData[chOff + idx - 1] >= 0.45) { visited[idx - 1] = 1; bfsQ[qt++] = idx - 1; }
        if (x < WW - 1 && !visited[idx + 1] && rawData[chOff + idx + 1] >= 0.45) { visited[idx + 1] = 1; bfsQ[qt++] = idx + 1; }
        if (y > 0 && !visited[idx - WW] && rawData[chOff + idx - WW] >= 0.45) { visited[idx - WW] = 1; bfsQ[qt++] = idx - WW; }
        if (y < WH - 1 && !visited[idx + WW] && rawData[chOff + idx + WW] >= 0.45) { visited[idx + WW] = 1; bfsQ[qt++] = idx + WW; }
      }
      if (area >= 1 && area <= 260 && pk >= 0.50) {
        blobs.push({ cx: Number((sx / sw / WW).toFixed(5)), cy: Number((sy / sw / WH).toFixed(5)), pk: Number(pk.toFixed(3)), area });
      }
    }
    out.heatmaps?.dispose?.();
    inputTensor.dispose?.();
    blobs.sort((a, b) => b.pk - a.pk);
    wasbFrames.push({ fi, blobs: blobs.slice(0, 4) });
  }
  return { poseMs: Math.round(poseMs), wasbMs: Math.round(wasbMs), nanCount, poseFrames, wasbFrames };
};
</script>
</body>
</html>`;

function pickDeadGaps(rallies, totalDur, count = 15, gapDur = 12.0) {
  const sorted = [...rallies].sort((a, b) => a.start_sec - b.start_sec);
  const free = [];
  let cursor = 4.0;
  for (const r of sorted) {
    const safeEnd = r.start_sec - 3.5;
    if (safeEnd - cursor >= gapDur) free.push([cursor, safeEnd]);
    cursor = Math.max(cursor, r.end_sec + 3.5);
  }
  if (totalDur - 4.0 - cursor >= gapDur) free.push([cursor, totalDur - 4.0]);

  const candidates = [];
  for (const [fs0, fe0] of free) {
    let t = fs0;
    while (t + gapDur <= fe0) {
      candidates.push([Number(t.toFixed(1)), Number((t + gapDur).toFixed(1))]);
      t += gapDur + 2.0;
    }
  }
  if (candidates.length <= count) return candidates;
  const picked = [];
  for (let i = 0; i < count; i += 1) {
    const idx = Math.floor((i * (candidates.length - 1)) / Math.max(1, count - 1));
    picked.push(candidates[idx]);
  }
  return picked;
}

function serveRangeFile(req, res, filePath, contentType) {
  const stat = fs.statSync(filePath);
  const range = req.headers.range;
  if (!range) {
    res.writeHead(200, { 'Content-Type': contentType, 'Content-Length': stat.size, 'Accept-Ranges': 'bytes' });
    fs.createReadStream(filePath).pipe(res);
    return;
  }
  const m = /bytes=(\d*)-(\d*)/.exec(range);
  const start = m && m[1] ? parseInt(m[1], 10) : 0;
  const end = m && m[2] ? Math.min(stat.size - 1, parseInt(m[2], 10)) : stat.size - 1;
  res.writeHead(206, {
    'Content-Range': `bytes ${start}-${end}/${stat.size}`,
    'Accept-Ranges': 'bytes',
    'Content-Length': end - start + 1,
    'Content-Type': contentType,
  });
  fs.createReadStream(filePath, { start, end }).pipe(res);
}

async function main() {
  const ann = JSON.parse(fs.readFileSync(ANNOTATIONS_PATH, 'utf8'));
  const wasbCache = JSON.parse(fs.readFileSync(WASB_CACHE_PATH, 'utf8'));
  const rallies = ann.rallies || [];
  const videoBase = path.basename(VIDEO_PATH);
  const sampleCalib = Object.values(wasbCache).find((e) => e && e.calib && e.calib.quad)?.calib;

  let outCache = { rallies: {}, deadGaps: [] };
  if (fs.existsSync(OUT_CACHE_PATH)) {
    try { outCache = JSON.parse(fs.readFileSync(OUT_CACHE_PATH, 'utf8')); } catch {}
    if (!outCache.rallies) outCache.rallies = {};
    if (!Array.isArray(outCache.deadGaps)) outCache.deadGaps = [];
  }

  const server = http.createServer((req, res) => {
    const p = new URL(req.url || '/', 'http://127.0.0.1').pathname;
    if (p === '/') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(EXTRACT_HTML); return; }
    if (p === '/video.mp4') { serveRangeFile(req, res, VIDEO_PATH, 'video/mp4'); return; }
    if (p === '/ort.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' }); fs.createReadStream(ORT_BUNDLE_PATH).pipe(res); return; }
    if (p.startsWith('/ort/')) {
      const fp = path.join(ORT_DIR, path.basename(p));
      if (!fs.existsSync(fp)) { res.writeHead(404); res.end(); return; }
      res.writeHead(200, { 'Content-Type': fp.endsWith('.wasm') ? 'application/wasm' : 'application/javascript; charset=utf-8' });
      fs.createReadStream(fp).pipe(res); return;
    }
    if (p === '/models/yolov8n_person.onnx') { res.writeHead(200, { 'Content-Type': 'application/octet-stream' }); fs.createReadStream(POSE_MODEL_PATH).pipe(res); return; }
    if (p === '/models/wasb_tennis.onnx') { res.writeHead(200, { 'Content-Type': 'application/octet-stream' }); fs.createReadStream(WASB_MODEL_PATH).pipe(res); return; }
    res.writeHead(404); res.end();
  });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const { port } = server.address();

  const { chromium } = require(path.join(REPO_ROOT, 'web', 'node_modules', 'playwright-core'));
  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: true,
    args: ['--autoplay-policy=no-user-gesture-required', '--enable-unsafe-webgpu', '--use-gl=angle', '--use-angle=metal', '--ignore-gpu-blocklist'],
  });

  try {
    const page = await (await browser.newContext({ viewport: { width: 640, height: 480 } })).newPage();
    await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
    const initInfo = await page.evaluate(() => window.__initModels());
    console.log(`[Init] pose=${initInfo.poseBackend} wasb=${initInfo.wasbBackend} video=${initInfo.width}x${initInfo.height} dur=${initInfo.duration.toFixed(1)}s`);

    let totalPoseFrames = 0;
    let totalPoseMs = 0;
    let totalNans = 0;
    let framesGe2 = 0;
    let overheadNearStart = 0;

    for (let i = 0; i < rallies.length; i += 1) {
      const r = rallies[i];
      const key = `${videoBase}|${r.id}|${r.start_sec}|${r.end_sec}`;
      const wEntry = wasbCache[key];
      const winStart = wEntry ? wEntry.winStart : Number(Math.max(0, r.start_sec - 2.0).toFixed(1));
      const winDur = wEntry ? Number((wEntry.frames.length * 0.1).toFixed(1)) : Number((r.end_sec + 2.5 - winStart).toFixed(1));

      if (!outCache.rallies[key]) {
        const res = await page.evaluate(({ s, d }) => window.__extractPoseWindow(s, d), { s: winStart, d: winDur });
        outCache.rallies[key] = { key, winStart, winDur, fps: 5, frames: res.frames };
        totalPoseFrames += res.frames.length;
        totalPoseMs += res.inferMsTotal;
        totalNans += res.nanCount;
        if ((i + 1) % 8 === 0 || i === rallies.length - 1) {
          fs.writeFileSync(OUT_CACHE_PATH, JSON.stringify(outCache), 'utf8');
          console.log(`  [Rally ${i + 1}/${rallies.length}] nf=${res.frames.length} avgPose=${(res.inferMsTotal / Math.max(1, res.frames.length)).toFixed(1)}ms/f nans=${res.nanCount}`);
        }
      }
      const pEntry = outCache.rallies[key];
      for (const fr of pEntry.frames) {
        if (fr.persons.length >= 2) framesGe2 += 1;
        const t = pEntry.winStart + fr.fi * 0.2;
        if (t >= r.start_sec - 1.5 && t <= r.start_sec + 1.0 && fr.persons.some((p) => p.overhead)) {
          overheadNearStart += 1;
        }
      }
    }

    const totalRallyFrames = Object.values(outCache.rallies).reduce((s, e) => s + e.frames.length, 0);
    console.log(
      `[Rallies done] frames=${totalRallyFrames} >=2persons=${((framesGe2 / Math.max(1, totalRallyFrames)) * 100).toFixed(1)}% overheadNearStartFrames=${overheadNearStart} nans=${totalNans}`
    );

    if (outCache.deadGaps.length < 15) {
      const maxAnnotatedSec = Math.max(...rallies.map((r) => r.end_sec));
      const gaps = pickDeadGaps(rallies, maxAnnotatedSec, 15, 10.0);
      console.log(`[Dead gaps] Extracting ${gaps.length} x 10s clips (strictly inside 0..${maxAnnotatedSec}s annotated range, >=3.5s outside GT rallies)...`);
      outCache.deadGaps = [];
      for (let gi = 0; gi < gaps.length; gi += 1) {
        const [gs, ge] = gaps[gi];
        const gDur = Number((ge - gs).toFixed(1));
        const res = await page.evaluate(({ s, d }) => window.__extractGapWindow(s, d), { s: gs, d: gDur });
        outCache.deadGaps.push({
          id: `dead_${gi + 1}`,
          winStart: gs, winEnd: ge, winDur: gDur, calib: sampleCalib,
          poseFrames: res.poseFrames, wasbFrames: res.wasbFrames,
        });
        totalPoseFrames += res.poseFrames.length;
        totalPoseMs += res.poseMs;
        totalNans += res.nanCount;
        console.log(
          `  [Gap ${gi + 1}/${gaps.length} ${gs}–${ge}s] pose=${(res.poseMs / Math.max(1, res.poseFrames.length)).toFixed(1)}ms/f wasb=${(res.wasbMs / Math.max(1, res.wasbFrames.length)).toFixed(1)}ms/f nans=${res.nanCount}`
        );
      }
      fs.writeFileSync(OUT_CACHE_PATH, JSON.stringify(outCache), 'utf8');
    }

    console.log(
      `SAVED ${OUT_CACHE_PATH} | avgPose=${(totalPoseMs / Math.max(1, totalPoseFrames)).toFixed(1)}ms/f totalNans=${totalNans} rallies=${Object.keys(outCache.rallies).length} deadGaps=${outCache.deadGaps.length}`
    );
  } finally {
    await browser.close();
    await new Promise((r) => server.close(r));
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
