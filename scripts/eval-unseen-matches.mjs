#!/usr/bin/env node
/**
 * Cross-match unseen generalization benchmark on:
 *   1. `tennis_1798131074116.mp4` (unseen 2nd half: 1440s..2820s, 6 x 20s clips)
 *   2. `tennis_1798141149062_full.mp4` (unseen evening match: 80s..980s, 6 x 20s clips)
 *
 * Decodes directly via Headless Chrome <video> + HTTP Range (zero ffmpeg dependency),
 * runs auto-calibration (`detectCourtQuadFromRgba`) + WASB (10fps) + YOLOv8n-person (5fps)
 * on Metal WebGPU, caches detections to scratch JSON, and compares NO-WM vs WITH-WM.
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
const ORT_DIR = path.join(REPO_ROOT, 'web', 'public', 'ort');
const ORT_BUNDLE_PATH = path.join(REPO_ROOT, 'web', 'node_modules', 'onnxruntime-web', 'dist', 'ort.webgpu.mjs');
const PERSON_MODEL_PATH = path.join(REPO_ROOT, 'web', 'public', 'models', 'yolov8n_person.onnx');
const WASB_MODEL_PATH = path.join(REPO_ROOT, 'web', 'public', 'models', 'wasb_tennis.onnx');

const CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/unseen_matches_cache.json';

const VIDEOS = [
  {
    id: '1798131074116_half2',
    label: 'tennis_1798131074116 (unseen 2nd half)',
    path: '/Users/vijay.parthasarathy/Downloads/tennis_1798131074116.mp4',
    starts: [1440, 1720, 2000, 2280, 2560, 2820],
    dur: 20,
  },
  {
    id: '1798141149062_evening',
    label: 'tennis_1798141149062 (unseen evening match)',
    path: '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/tennis_1798141149062_full.mp4',
    starts: [80, 260, 440, 620, 800, 980],
    dur: 20,
  },
];

const HTML = `<!doctype html>
<html>
<head><meta charset="utf-8" /></head>
<body>
<video id="vid" muted playsinline preload="auto" style="width:640px;height:360px"></video>
<script type="module">
import * as ort from '/ort.mjs';
const PS = 640, PAD_Y = 140, NUM_ANCHORS = 8400, CONF_THRESH = 0.22, IOU_THRESH = 0.5;
const WW = 512, WH = 288, WPLANE = WW * WH;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];
const vid = document.getElementById('vid');
const pC = document.createElement('canvas'); pC.width = PS; pC.height = PS;
const pCtx = pC.getContext('2d', { willReadFrequently: true });
const wC = document.createElement('canvas'); wC.width = WW; wC.height = WH;
const wCtx = wC.getContext('2d', { willReadFrequently: true });
const cC = document.createElement('canvas'); cC.width = 480; cC.height = 270;
const cCtx = cC.getContext('2d', { willReadFrequently: true });
let personSess = null, wasbSess = null;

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
  await new Promise((resolve) => {
    const t = setTimeout(resolve, 4000);
    vid.addEventListener('seeked', () => { clearTimeout(t); resolve(); }, { once: true });
    vid.currentTime = target;
  });
}

window.__initModels = async () => {
  ort.env.wasm.wasmPaths = '/ort/';
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  const pBytes = new Uint8Array(await (await fetch('/models/yolov8n_person.onnx')).arrayBuffer());
  const wBytes = new Uint8Array(await (await fetch('/models/wasb_tennis.onnx')).arrayBuffer());
  personSess = await ort.InferenceSession.create(pBytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
  wasbSess = await ort.InferenceSession.create(wBytes, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' });
  const pw = new ort.Tensor('float32', new Float32Array(3 * PS * PS), [1, 3, PS, PS]);
  (await personSess.run({ images: pw })).output0?.dispose?.(); pw.dispose?.();
  const ww = new ort.Tensor('float32', new Float32Array(9 * WPLANE), [1, 9, WH, WW]);
  (await wasbSess.run({ input: ww })).heatmaps?.dispose?.(); ww.dispose?.();
  return true;
};

window.__loadVideo = async (url) => {
  vid.src = url;
  await new Promise((resolve, reject) => {
    vid.addEventListener('loadedmetadata', resolve, { once: true });
    vid.addEventListener('error', reject, { once: true });
  });
  return { duration: vid.duration, width: vid.videoWidth, height: vid.videoHeight };
};

window.__grabCalibFrame = async (sec) => {
  await seekTo(sec);
  cCtx.drawImage(vid, 0, 0, 480, 270);
  const b = new Uint8Array(cCtx.getImageData(0, 0, 480, 270).data.buffer);
  let bin = '';
  for (let i = 0; i < b.length; i += 8192) bin += String.fromCharCode(...b.subarray(i, i + 8192));
  return btoa(bin);
};

const pInp = new Float32Array(3 * PS * PS);
const pPlane = PS * PS;
const inv = 1 / 255;

window.__extractClip = async (winStart, winDur) => {
  const nFrames = Math.floor(winDur * 10);
  const fPlanes = [new Float32Array(3 * WPLANE), new Float32Array(3 * WPLANE), new Float32Array(3 * WPLANE)];
  const stacked = new Float32Array(9 * WPLANE);
  const visited = new Uint8Array(WPLANE);
  const bfsQ = new Int32Array(WPLANE);
  let head = 0;
  const poseFrames = [];
  const wasbFrames = [];

  for (let fi = 0; fi < nFrames; fi += 1) {
    await seekTo(winStart + fi * 0.1);
    if (fi % 2 === 0) {
      pCtx.fillStyle = 'rgb(114,114,114)';
      pCtx.fillRect(0, 0, PS, PS);
      pCtx.drawImage(vid, 0, PAD_Y, PS, 360);
      const rgba = pCtx.getImageData(0, 0, PS, PS).data;
      for (let i = 0; i < pPlane; i += 1) {
        const p = i * 4;
        pInp[i] = rgba[p] * inv;
        pInp[pPlane + i] = rgba[p + 1] * inv;
        pInp[2 * pPlane + i] = rgba[p + 2] * inv;
      }
      const ten = new ort.Tensor('float32', pInp, [1, 3, PS, PS]);
      const out = await personSess.run({ images: ten });
      const raw = await out.output0.getData();
      const dets = [];
      for (let a = 0; a < NUM_ANCHORS; a += 1) {
        const conf = raw[4 * NUM_ANCHORS + a];
        if (!(conf >= CONF_THRESH)) continue;
        const cx = raw[a], cy = raw[NUM_ANCHORS + a], w = raw[2 * NUM_ANCHORS + a], h = raw[3 * NUM_ANCHORS + a];
        dets.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2, conf });
      }
      const persons = nms(dets).map((d) => ({
        x1: Math.round(Math.max(0, Math.min(1000, (d.x1 / PS) * 1000))),
        y1: Math.round(Math.max(0, Math.min(1000, ((d.y1 - PAD_Y) / 360) * 1000))),
        x2: Math.round(Math.max(0, Math.min(1000, (d.x2 / PS) * 1000))),
        y2: Math.round(Math.max(0, Math.min(1000, ((d.y2 - PAD_Y) / 360) * 1000))),
        conf: Number(d.conf.toFixed(2)),
      })).filter((p) => p.x2 - p.x1 > 6 && p.y2 - p.y1 > 14);
      out.output0?.dispose?.(); ten.dispose?.();
      poseFrames.push({ fi: fi >> 1, persons });
    }
    wCtx.drawImage(vid, 0, 0, WW, WH);
    const wr = wCtx.getImageData(0, 0, WW, WH).data;
    const dst = fPlanes[head];
    for (let i = 0; i < WPLANE; i += 1) {
      const p = i * 4;
      dst[i] = (wr[p] * inv - MEAN[0]) / STD[0];
      dst[WPLANE + i] = (wr[p + 1] * inv - MEAN[1]) / STD[1];
      dst[2 * WPLANE + i] = (wr[p + 2] * inv - MEAN[2]) / STD[2];
    }
    const ci = head, pi = (head + 2) % 3, p2i = (head + 1) % 3;
    head = (head + 1) % 3;
    if (fi < 2) { wasbFrames.push({ fi, blobs: [] }); continue; }
    stacked.set(fPlanes[p2i], 0);
    stacked.set(fPlanes[pi], 3 * WPLANE);
    stacked.set(fPlanes[ci], 6 * WPLANE);
    const wTen = new ort.Tensor('float32', stacked, [1, 9, WH, WW]);
    const wOut = await wasbSess.run({ input: wTen });
    const rawData = await wOut.heatmaps.getData();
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
        const y = (idx / WW) | 0, x = idx - y * WW, w = Math.max(0.1, val);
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
    wOut.heatmaps?.dispose?.(); wTen.dispose?.();
    blobs.sort((a, b) => b.pk - a.pk);
    wasbFrames.push({ fi, blobs: blobs.slice(0, 4) });
  }
  return { poseFrames, wasbFrames };
};
</script>
</body>
</html>`;

function serveRangeFile(req, res, filePath) {
  const stat = fs.statSync(filePath);
  const range = req.headers.range;
  if (!range) {
    res.writeHead(200, { 'Content-Type': 'video/mp4', 'Content-Length': stat.size, 'Accept-Ranges': 'bytes' });
    fs.createReadStream(filePath).pipe(res); return;
  }
  const m = /bytes=(\d*)-(\d*)/.exec(range);
  const start = m && m[1] ? parseInt(m[1], 10) : 0;
  const end = m && m[2] ? Math.min(stat.size - 1, parseInt(m[2], 10)) : stat.size - 1;
  res.writeHead(206, {
    'Content-Range': `bytes ${start}-${end}/${stat.size}`,
    'Accept-Ranges': 'bytes',
    'Content-Length': end - start + 1,
    'Content-Type': 'video/mp4',
  });
  fs.createReadStream(filePath, { start, end }).pipe(res);
}

function buildBundle() {
  const esbuild = require(path.join(REPO_ROOT, 'web', 'node_modules', 'esbuild'));
  const bundlePath = path.join('/tmp', `lj_unseen_${process.pid}.mjs`);
  esbuild.buildSync({
    stdin: {
      contents: `export * from './onDeviceJudge.ts'; export * from './matchTurnTracker.ts';`,
      resolveDir: path.join(REPO_ROOT, 'web', 'src'),
    },
    bundle: true, format: 'esm', platform: 'node', outfile: bundlePath, logLevel: 'silent',
  });
  return bundlePath;
}

async function main() {
  const bundlePath = buildBundle();
  let browser = null;
  let server = null;
  try {
    const {
      OnDeviceLineJudge,
      detectCourtQuadFromRgba,
      isPointInActiveCourtVolume,
      MatchTurnTracker,
      DEFAULT_CONFIRM_DELAY_MS,
    } = await import(`file://${bundlePath}`);

    let cache = {};
    if (fs.existsSync(CACHE_PATH)) {
      try { cache = JSON.parse(fs.readFileSync(CACHE_PATH, 'utf8')); } catch {}
    }

    const needExtract = VIDEOS.some((v) => !cache[v.id] || cache[v.id].clips.length < v.starts.length);
    if (needExtract) {
      server = http.createServer((req, res) => {
        const p = new URL(req.url || '/', 'http://127.0.0.1').pathname;
        if (p === '/') { res.writeHead(200, { 'Content-Type': 'text/html' }); res.end(HTML); return; }
        if (p === '/ort.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript' }); fs.createReadStream(ORT_BUNDLE_PATH).pipe(res); return; }
        if (p.startsWith('/ort/')) {
          const fp = path.join(ORT_DIR, path.basename(p));
          res.writeHead(200, { 'Content-Type': fp.endsWith('.wasm') ? 'application/wasm' : 'application/javascript' });
          fs.createReadStream(fp).pipe(res); return;
        }
        if (p === '/models/yolov8n_person.onnx') { res.writeHead(200); fs.createReadStream(PERSON_MODEL_PATH).pipe(res); return; }
        if (p === '/models/wasb_tennis.onnx') { res.writeHead(200); fs.createReadStream(WASB_MODEL_PATH).pipe(res); return; }
        for (const v of VIDEOS) {
          if (p === `/video/${v.id}.mp4`) { serveRangeFile(req, res, v.path); return; }
        }
        res.writeHead(404); res.end();
      });
      await new Promise((r) => server.listen(0, '127.0.0.1', r));
      const { port } = server.address();
      const { chromium } = require(path.join(REPO_ROOT, 'web', 'node_modules', 'playwright-core'));
      browser = await chromium.launch({
        executablePath: CHROME_PATH, headless: true,
        args: ['--autoplay-policy=no-user-gesture-required', '--enable-unsafe-webgpu', '--use-gl=angle', '--use-angle=metal', '--ignore-gpu-blocklist'],
      });
      const page = await (await browser.newContext({ viewport: { width: 640, height: 480 } })).newPage();
      await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
      await page.evaluate(() => window.__initModels());

      for (const v of VIDEOS) {
        if (cache[v.id] && cache[v.id].clips.length >= v.starts.length) continue;
        console.log(`\n[Extract] ${v.label}`);
        const meta = await page.evaluate((u) => window.__loadVideo(u), `/video/${v.id}.mp4`);
        console.log(`  video=${meta.width}x${meta.height} dur=${meta.duration.toFixed(1)}s`);
        // Auto-calibrate on best of 3 sample frames
        let bestCalib = null;
        for (const cs of [v.starts[0], v.starts[2], v.starts[4]]) {
          const b64 = await page.evaluate((s) => window.__grabCalibFrame(s), cs + 2);
          const buf = Buffer.from(b64, 'base64');
          const det = detectCourtQuadFromRgba(new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.byteLength), 480, 270);
          if (det && (!bestCalib || det.score > bestCalib.score)) bestCalib = det;
        }
        console.log(`  calib score=${bestCalib ? bestCalib.score.toFixed(4) : 'NONE'} excludeBoxes=${bestCalib?.excludeBoxes?.length ?? 0}`);
        const clips = [];
        for (const s of v.starts) {
          if (s + v.dur > meta.duration - 2) continue;
          const t0 = Date.now();
          const ex = await page.evaluate(({ s0, d0 }) => window.__extractClip(s0, d0), { s0: s, d0: v.dur });
          console.log(`  clip ${s}–${s + v.dur}s done in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
          clips.push({ start: s, dur: v.dur, poseFrames: ex.poseFrames, wasbFrames: ex.wasbFrames });
        }
        cache[v.id] = { id: v.id, label: v.label, meta, calib: bestCalib, clips };
        fs.writeFileSync(CACHE_PATH, JSON.stringify(cache), 'utf8');
      }
      await browser.close(); browser = null;
      await new Promise((r) => server.close(r)); server = null;
    } else {
      console.log(`Loaded cached unseen detections from ${CACHE_PATH}`);
    }

    // Replay BOTH without & with CourtWorldModel
    for (const v of VIDEOS) {
      const entry = cache[v.id];
      console.log(`\n============================================================`);
      console.log(`UNSEEN BENCHMARK: ${entry.label}`);
      console.log(`  video=${entry.meta.width}x${entry.meta.height} dur=${entry.meta.duration.toFixed(1)}s | calib=${entry.calib ? entry.calib.score.toFixed(4) : 'FAIL'} excludeBoxes=${entry.calib?.excludeBoxes?.length ?? 0}`);
      if (!entry.calib) { console.log('  SKIP: calibration failed'); continue; }

      let pFrames = 0, pGe2 = 0, wFrames = 0, wHits = 0;
      for (const c of entry.clips) {
        for (const pf of c.poseFrames) { pFrames += 1; if (pf.persons.length >= 2) pGe2 += 1; }
        for (const wf of c.wasbFrames) {
          wFrames += 1;
          if (wf.blobs.some((b) => b.pk >= (b.cy < 0.65 ? 0.56 : 0.62))) wHits += 1;
        }
      }
      console.log(`  >=2 players: ${((pGe2 / Math.max(1, pFrames)) * 100).toFixed(1)}% (${pGe2}/${pFrames}) | WASB hit rate: ${((wHits / Math.max(1, wFrames)) * 100).toFixed(1)}% (${wHits}/${wFrames})`);

      for (const useWm of [false, true]) {
        let starts = 0, serveStarts = 0, rallyRec = 0, bounces = 0, farB = 0, nearB = 0, nets = 0, outs = 0, faults = 0;
        const mlDist = {};
        const timelines = [];

        for (const c of entry.clips) {
          const j = new OnDeviceLineJudge();
          const cal = j.setManualQuad(entry.calib.quad);
          cal.excludeBoxes = entry.calib.excludeBoxes || [];
          const tr = new MatchTurnTracker('near', 'doubles', { confirmDelayMs: DEFAULT_CONFIRM_DELAY_MS });
          const pMap = new Map();
          if (useWm) for (const pf of c.poseFrames) pMap.set(pf.fi * 2, pf.persons);
          let lx = -1, ly = -1, lt = -1;
          const evsShort = [];

          const note = (evs, vSec) => {
            for (const e of evs || []) {
              if (e.type === 'serve_started') { starts += 1; serveStarts += 1; evsShort.push(`${vSec}s:SRV`); }
              else if (e.type === 'rally_confirmed' && e.detail.includes('Rally')) { starts += 1; rallyRec += 1; evsShort.push(`${vSec}s:RLY`); }
              else if (e.type === 'fault' || e.type === 'double_fault') { faults += 1; evsShort.push(`${vSec}s:FLT`); }
              else if (e.type === 'point_end') {
                if (e.reason === 'out') { outs += 1; evsShort.push(`${vSec}s:OUT`); }
                else if (e.mlOutcome) { mlDist[e.mlOutcome] = (mlDist[e.mlOutcome] || 0) + 1; evsShort.push(`${vSec}s:ML_${e.mlOutcome}`); }
                else evsShort.push(`${vSec}s:END_${e.reason}`);
              }
            }
          };

          for (const wf of c.wasbFrames) {
            const wallNow = 10000 + wf.fi * 100;
            const vSec = Number((c.start + wf.fi * 0.1).toFixed(1));
            if (useWm && pMap.has(wf.fi)) {
              j.ingestPersons(pMap.get(wf.fi), 'doubles', wallNow, 16 / 9);
              tr.onCourtAwareness(j.getCourtAwarenessSnapshot(wallNow), wallNow);
            }
            const hasAct = lx >= 0 && wallNow - lt < 500;
            let best = null;
            for (const b of wf.blobs || []) {
              if (b.pk < (b.cy < 0.65 ? 0.56 : 0.62)) continue;
              if (isPointInActiveCourtVolume(b.cx, b.cy, cal, hasAct ? { hasActiveTrack: true, prevNormX: lx, prevNormY: ly } : undefined)) {
                if (!best || b.pk > best.pk) best = { x: Math.round(b.cx * 1000), y: Math.round(b.cy * 1000), peak: Math.min(255, Math.round(160 + b.pk * 22)), area: b.area };
              }
            }
            if (best) { lx = best.x; ly = best.y; lt = wallNow; }
            const st = tr.getState();
            const res = j.ingestNeuralDetection(best, 10, null, {
              courtMode: 'doubles', startedAtMs: 10000 - Math.round(c.start * 1000), nowMs: wallNow, videoSec: vSec,
              turnPhase: st.phase, serverSide: st.serverSide, serveBox: st.serveBox,
            });
            if (res.serveLaunch) { tr.onServeLaunch(res.serveLaunch.side, res.serveLaunch.u, res.serveLaunch.ts); note(tr.lastEvents, vSec); }
            if (res.racketHit) { tr.onRacketHit(res.racketHit.u, res.racketHit.v, res.racketHit.ts); note(tr.lastEvents, vSec); }
            if (res.ball) { tr.onBallSample(res.ball.u, res.ball.v, wallNow, { zM: res.ball.heightM, calibrationLocked: true }); note(tr.lastEvents, vSec); }
            if (res.bounceEvent) {
              const ev = res.bounceEvent;
              if (ev.is_net || ev.court_side === 'net') { nets += 1; tr.onNetContact(ev.verdict === 'LET', wallNow); note(tr.lastEvents, vSec); }
              else {
                bounces += 1;
                if (ev.court_xy[1] < 50) farB += 1; else nearB += 1;
                const { events } = tr.onClassifiedBounce(ev.court_xy[0], ev.court_xy[1], wallNow);
                note(events, vSec);
              }
            }
            tr.onTick(wallNow); note(tr.lastEvents, vSec);
          }
          const lastW = 10000 + c.wasbFrames.length * 100;
          for (let tAdd = 200; tAdd <= DEFAULT_CONFIRM_DELAY_MS + 400; tAdd += 200) {
            const vS = Number((c.start + c.wasbFrames.length * 0.1 + tAdd / 1000).toFixed(1));
            tr.onTick(lastW + tAdd); note(tr.lastEvents, vS);
          }
          timelines.push(`    [${c.start}–${c.start + c.dur}s] ${evsShort.join(' -> ') || '(quiet)'}`);
        }
        console.log(`  [useWM=${String(useWm).padEnd(5)}] starts=${starts} (srv=${serveStarts}, rly=${rallyRec}) | bounces=${bounces} (far=${farB}, near=${nearB}) | nets=${nets} outs=${outs} faults=${faults} | ML=${JSON.stringify(mlDist)}`);
        if (useWm) for (const line of timelines) console.log(line);
      }
    }
  } finally {
    if (browser) await browser.close();
    if (server) await new Promise((r) => server.close(r));
    try { fs.unlinkSync(bundlePath); } catch {}
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
