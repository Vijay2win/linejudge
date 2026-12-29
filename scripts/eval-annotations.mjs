#!/usr/bin/env node
/**
 * Automated cached evaluation harness against human-annotated rallies in eval/annotations.json.
 *
 * Stage 1 (cached, Headless Chrome + Metal WebGPU):
 *   Runs ffmpeg (10fps, 512x288) + real WASB HRNet ONNX model on WebGPU inside headless Chrome
 *   + 480x270 court quad calibration on each rally window [start_sec - 2.0, end_sec + 2.5].
 *   Saves raw per-frame blobs incrementally to cache so future re-runs after tracker/physics
 *   changes complete in < 1 second.
 *
 * Stage 2 (deterministic replay):
 *   Replays the exact production TypeScript pipeline:
 *     isPointInActiveCourtVolume (<500ms window)
 *       -> OnDeviceLineJudge.ingestNeuralDetection
 *       -> MatchTurnTracker (onRacketHit, onBallSample, onNetContact, onClassifiedBounce, onTick)
 *   and prints a per-rally table, event timeline, and aggregate error-mode scorecard.
 *
 * Usage:
 *   node scripts/eval-annotations.mjs [--annotations eval/annotations.json] [--video /path/to.mp4]
 *                                     [--no-cache] [--cache /path/to/cache.json]
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const DEFAULT_ANNOTATIONS = path.join(REPO_ROOT, 'eval', 'annotations.json');
const DEFAULT_VIDEO = '/Users/vijay.parthasarathy/Downloads/tennis_1798131074116.mp4';
const DEFAULT_CACHE =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/wasb/wasb_eval_56_cache.json';
const MODEL_PATH = path.join(REPO_ROOT, 'web', 'public', 'models', 'wasb_tennis.onnx');
const ORT_BUNDLE_PATH = path.join(
  REPO_ROOT,
  'web',
  'node_modules',
  'onnxruntime-web',
  'dist',
  'ort.all.bundle.min.mjs'
);
const ORT_DIR = path.join(REPO_ROOT, 'web', 'public', 'ort');
const CHROME_PATH = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const FFMPEG = '/usr/local/bin/ffmpeg';

function parseArgs(argv) {
  const opts = {
    annotationsPath: DEFAULT_ANNOTATIONS,
    videoPath: DEFAULT_VIDEO,
    cachePath: DEFAULT_CACHE,
    poseCachePath: null,
    confirmDelayMs: null,
    noCache: false,
  };
  for (let i = 2; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--annotations' && argv[i + 1]) opts.annotationsPath = path.resolve(argv[++i]);
    else if (a === '--video' && argv[i + 1]) opts.videoPath = path.resolve(argv[++i]);
    else if (a === '--cache' && argv[i + 1]) opts.cachePath = path.resolve(argv[++i]);
    else if (a === '--pose-cache' && argv[i + 1]) opts.poseCachePath = path.resolve(argv[++i]);
    else if (a === '--confirm-delay' && argv[i + 1]) opts.confirmDelayMs = Math.max(0, Number(argv[++i]) || 0);
    else if (a === '--no-cache') opts.noCache = true;
    else if (a === '--workers' && argv[i + 1]) i += 1; // accepted for backwards compat
  }
  return opts;
}

function buildEngineBundle() {
  const esbuild = require(path.join(REPO_ROOT, 'web', 'node_modules', 'esbuild'));
  const bundlePath = path.join('/tmp', `linejudge_eval_bundle_${process.pid}.mjs`);
  esbuild.buildSync({
    stdin: {
      contents: `
        export * from './onDeviceJudge.ts';
        export * from './matchTurnTracker.ts';
      `,
      resolveDir: path.join(REPO_ROOT, 'web', 'src'),
    },
    bundle: true,
    format: 'esm',
    platform: 'node',
    outfile: bundlePath,
    logLevel: 'silent',
  });
  return bundlePath;
}

const EXTRACT_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8" /><title>TrackNet WebGPU Eval</title></head>
<body>
<script type="module">
import * as ort from '/ort.mjs';
if (typeof ort.InferenceSession !== 'function') {
  throw new Error('ort.InferenceSession missing from /ort.mjs');
}
const W = 512;
const H = 288;
const PLANE = W * H;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

let session = null;
let backend = 'wasm';
let initPromise = null;

async function ensureSession() {
  if (session) return session;
  if (initPromise) return initPromise;
  initPromise = (async () => {
    ort.env.wasm.wasmPaths = '/ort/';
    ort.env.wasm.numThreads = 1;
    ort.env.wasm.proxy = false;
    const resp = await fetch('/models/wasb_tennis.onnx');
    if (!resp.ok) throw new Error('Model fetch failed: ' + resp.status);
    const modelBytes = new Uint8Array(await resp.arrayBuffer());
    const hasGpu = typeof navigator.gpu !== 'undefined';
    if (hasGpu) {
      try {
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        backend = 'webgpu';
      } catch (e) {
        console.warn('[eval] WebGPU init failed, falling back to wasm:', e);
      }
    }
    if (!session) {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      backend = 'wasm';
    }
    // Warmup pass for shader compilation
    const warm = new ort.Tensor('float32', new Float32Array(9 * PLANE), [1, 9, H, W]);
    const wout = await session.run({ input: warm });
    wout.heatmaps?.dispose?.();
    warm.dispose?.();
    return session;
  })();
  return initPromise;
}

window.__initTrackNet = async () => {
  await ensureSession();
  return { backend };
};

window.__runRally = async (rawUrl, nFrames) => {
  const sess = await ensureSession();
  const resp = await fetch(rawUrl, { cache: 'no-store' });
  if (!resp.ok) throw new Error('Raw frames fetch failed: ' + resp.status);
  const rgba = new Uint8Array(await resp.arrayBuffer());
  const framePlanes = [
    new Float32Array(3 * PLANE),
    new Float32Array(3 * PLANE),
    new Float32Array(3 * PLANE),
  ];
  const stacked = new Float32Array(9 * PLANE);
  const visited = new Uint8Array(PLANE);
  const bfsQ = new Int32Array(PLANE);
  let head = 0;

  const frames = [];
  const t0 = performance.now();
  for (let fi = 0; fi < nFrames; fi += 1) {
    const off = fi * PLANE * 4;
    const dst = framePlanes[head];
    for (let i = 0; i < PLANE; i += 1) {
      const p = off + i * 4;
      dst[i] = (rgba[p] / 255 - MEAN[0]) / STD[0];
      dst[PLANE + i] = (rgba[p + 1] / 255 - MEAN[1]) / STD[1];
      dst[2 * PLANE + i] = (rgba[p + 2] / 255 - MEAN[2]) / STD[2];
    }
    const curIdx = head;
    const prevIdx = (head + 2) % 3;
    const prev2Idx = (head + 1) % 3;
    head = (head + 1) % 3;
    if (fi < 2) {
      frames.push({ fi, blobs: [] });
      continue;
    }

    stacked.set(framePlanes[prev2Idx], 0);
    stacked.set(framePlanes[prevIdx], 3 * PLANE);
    stacked.set(framePlanes[curIdx], 6 * PLANE);
    const inputTensor = new ort.Tensor('float32', stacked, [1, 9, H, W]);
    const out = await sess.run({ input: inputTensor });
    const rawData = await (out.heatmaps.getData ? out.heatmaps.getData() : out.heatmaps.data);
    const chOff = 2 * PLANE;
    visited.fill(0);
    const blobs = [];
    for (let i = 0; i < PLANE; i += 1) {
      if (rawData[chOff + i] < 0.45 || visited[i]) continue;
      let qh = 0;
      let qt = 0;
      bfsQ[qt++] = i;
      visited[i] = 1;
      let sw = 0;
      let sx = 0;
      let sy = 0;
      let pk = 0;
      let area = 0;
      while (qh < qt) {
        const idx = bfsQ[qh++];
        const val = rawData[chOff + idx];
        const y = (idx / W) | 0;
        const x = idx - y * W;
        const w = Math.max(0.1, val);
        sw += w;
        sx += x * w;
        sy += y * w;
        if (val > pk) pk = val;
        area += 1;
        if (x > 0 && !visited[idx - 1] && rawData[chOff + idx - 1] >= 0.45) {
          visited[idx - 1] = 1;
          bfsQ[qt++] = idx - 1;
        }
        if (x < W - 1 && !visited[idx + 1] && rawData[chOff + idx + 1] >= 0.45) {
          visited[idx + 1] = 1;
          bfsQ[qt++] = idx + 1;
        }
        if (y > 0 && !visited[idx - W] && rawData[chOff + idx - W] >= 0.45) {
          visited[idx - W] = 1;
          bfsQ[qt++] = idx - W;
        }
        if (y < H - 1 && !visited[idx + W] && rawData[chOff + idx + W] >= 0.45) {
          visited[idx + W] = 1;
          bfsQ[qt++] = idx + W;
        }
      }
      if (area >= 1 && area <= 260 && pk >= 0.50) {
        blobs.push({
          cx: Number((sx / sw / W).toFixed(5)),
          cy: Number((sy / sw / H).toFixed(5)),
          pk: Number(pk.toFixed(3)),
          area,
        });
      }
    }
    out.heatmaps?.dispose?.();
    inputTensor.dispose?.();
    blobs.sort((a, b) => b.pk - a.pk);
    frames.push({ fi, blobs: blobs.slice(0, 4) });
  }
  return { backend, inferMsTotal: Math.round(performance.now() - t0), frames };
};
</script>
</body>
</html>`;

async function extractWithChromeWebGPU(missingTasks, videoPath, detectCourtQuadFromRgba, onRallyDone) {
  const { chromium } = require(path.join(REPO_ROOT, 'web', 'node_modules', 'playwright-core'));
  let currentRawBuf = Buffer.alloc(0);

  const server = http.createServer((req, res) => {
    const reqUrl = new URL(req.url || '/', 'http://127.0.0.1');
    const p = reqUrl.pathname;
    if (p === '/') {
      res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8', 'Cache-Control': 'no-store' });
      res.end(EXTRACT_HTML);
      return;
    }
    if (p === '/ort.mjs') {
      res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' });
      fs.createReadStream(ORT_BUNDLE_PATH).pipe(res);
      return;
    }
    if (p.startsWith('/ort/')) {
      const fname = path.basename(p);
      const fp = path.join(ORT_DIR, fname);
      if (!fs.existsSync(fp)) {
        res.writeHead(404);
        res.end('not found');
        return;
      }
      const ct = fname.endsWith('.wasm')
        ? 'application/wasm'
        : fname.endsWith('.mjs') || fname.endsWith('.js')
          ? 'application/javascript; charset=utf-8'
          : 'application/octet-stream';
      res.writeHead(200, { 'Content-Type': ct });
      fs.createReadStream(fp).pipe(res);
      return;
    }
    if (p === '/models/wasb_tennis.onnx') {
      res.writeHead(200, { 'Content-Type': 'application/octet-stream' });
      fs.createReadStream(MODEL_PATH).pipe(res);
      return;
    }
    if (p === '/raw') {
      res.writeHead(200, {
        'Content-Type': 'application/octet-stream',
        'Content-Length': currentRawBuf.length,
        'Cache-Control': 'no-store',
      });
      res.end(currentRawBuf);
      return;
    }
    res.writeHead(404);
    res.end('not found');
  });

  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}/`;

  let browser = null;
  try {
    browser = await chromium.launch({
      executablePath: CHROME_PATH,
      headless: true,
      args: [
        '--autoplay-policy=no-user-gesture-required',
        '--enable-unsafe-webgpu',
        '--use-gl=angle',
        '--use-angle=metal',
        '--ignore-gpu-blocklist',
      ],
    });
    const context = await browser.newContext({ viewport: { width: 640, height: 480 } });
    const page = await context.newPage();
    page.on('console', (msg) => {
      if (msg.type() === 'error' || msg.type() === 'warning') {
        console.log(`  [chrome:${msg.type()}] ${msg.text()}`);
      }
    });
    await page.goto(baseUrl, { waitUntil: 'load' });
    const { backend } = await page.evaluate(() => window.__initTrackNet());
    console.log(`TrackNet initialized in headless Chrome (backend=${backend})`);

    const W = 512;
    const H = 288;
    const PLANE = W * H;

    for (let i = 0; i < missingTasks.length; i += 1) {
      const task = missingTasks[i];
      const t0 = Date.now();
      const calRaw = execFileSync(
        FFMPEG,
        [
          '-hide_banner',
          '-loglevel',
          'error',
          '-ss',
          String(task.winStart),
          '-i',
          videoPath,
          '-frames:v',
          '1',
          '-vf',
          'scale=480:270',
          '-f',
          'rawvideo',
          '-pix_fmt',
          'rgba',
          '-',
        ],
        { maxBuffer: 10 * 1024 * 1024 }
      );
      const detCal = detectCourtQuadFromRgba(
        new Uint8ClampedArray(calRaw.buffer, calRaw.byteOffset, calRaw.byteLength),
        480,
        270
      );

      currentRawBuf = execFileSync(
        FFMPEG,
        [
          '-hide_banner',
          '-loglevel',
          'error',
          '-ss',
          String(task.winStart),
          '-t',
          String(task.winDur),
          '-i',
          videoPath,
          '-vf',
          `fps=10,scale=${W}:${H}`,
          '-f',
          'rawvideo',
          '-pix_fmt',
          'rgba',
          '-',
        ],
        { maxBuffer: 512 * 1024 * 1024 }
      );
      const nFrames = Math.floor(currentRawBuf.length / (PLANE * 4));
      const res = await page.evaluate(
        ({ nf }) => window.__runRally(`/raw?t=${Date.now()}`, nf),
        { nf: nFrames }
      );
      currentRawBuf = Buffer.alloc(0);

      const entry = {
        key: task.key,
        winStart: task.winStart,
        winDur: task.winDur,
        nFrames,
        calib: detCal
          ? {
              score: Number(detCal.score.toFixed(4)),
              quad: detCal.quad,
              excludeBoxes: detCal.excludeBoxes || [],
            }
          : null,
        frames: res.frames,
      };
      onRallyDone(entry);
      console.log(
        `  ✓ [${i + 1}/${missingTasks.length}] ${task.label}: ${nFrames} frames via ${res.backend} in ${((Date.now() - t0) / 1000).toFixed(1)}s (${(res.inferMsTotal / Math.max(1, nFrames)).toFixed(0)} ms/f)`
      );
    }
  } finally {
    if (browser) await browser.close();
    await new Promise((resolve) => server.close(resolve));
  }
}

function mapOutcomeCategory(outcome) {
  if (outcome === 'rally_out_long' || outcome === 'rally_out_wide') return 'out';
  if (outcome === 'rally_net') return 'net';
  if (outcome && outcome.startsWith('serve_fault_')) return 'fault';
  if (outcome === 'double_fault') return 'fault';
  if (outcome === 'double_bounce') return 'double_bounce';
  if (outcome === 'winner') return 'winner';
  if (outcome === 'let') return 'let';
  return 'other';
}

function mapPredOutcome(endEvents, lastPointReason) {
  const f = endEvents.find((e) => e.type === 'fault' || e.type === 'double_fault');
  if (f) return 'fault';
  const pe = endEvents.find((e) => e.type === 'point_end');
  if (!pe) return 'none';
  if (pe.mlOutcome === 'rally_out') return 'out';
  if (pe.mlOutcome === 'rally_net') return 'net';
  if (pe.mlOutcome === 'winner') return 'winner';
  if (pe.reason === 'out') return 'out';
  if (pe.reason === 'net') return 'net';
  if (pe.reason === 'double_bounce') return 'double_bounce';
  if (pe.reason === 'own_side') return 'fault';
  if (pe.reason === 'no_return' || /winner|no return/i.test(lastPointReason || '')) return 'winner';
  return pe.reason || 'other';
}

async function main() {
  const opts = parseArgs(process.argv);

  if (!fs.existsSync(opts.annotationsPath)) {
    throw new Error(`Annotations file not found: ${opts.annotationsPath}`);
  }
  const ann = JSON.parse(fs.readFileSync(opts.annotationsPath, 'utf8'));
  const rallies = Array.isArray(ann.rallies) ? ann.rallies : [];
  if (rallies.length === 0) {
    console.log('No rallies found in annotations file.');
    return;
  }

  let cache = {};
  if (!opts.noCache && fs.existsSync(opts.cachePath)) {
    try {
      cache = JSON.parse(fs.readFileSync(opts.cachePath, 'utf8')) || {};
    } catch {
      cache = {};
    }
  }

  const videoBase = path.basename(opts.videoPath);
  const padBefore = 2.0;
  const padAfter = 2.5;
  const missingTasks = [];

  for (let i = 0; i < rallies.length; i += 1) {
    const r = rallies[i];
    const winStart = Number(Math.max(0, r.start_sec - padBefore).toFixed(1));
    const winEnd = Number((r.end_sec + padAfter).toFixed(1));
    const winDur = Number((winEnd - winStart).toFixed(1));
    const key = `${videoBase}|${r.id}|${r.start_sec}|${r.end_sec}`;
    if (!opts.noCache && cache[key] && Array.isArray(cache[key].frames)) {
      continue;
    }
    missingTasks.push({
      key,
      label: `#${i + 1} (${r.start_sec.toFixed(1)}–${r.end_sec.toFixed(1)}s ${r.outcome})`,
      winStart,
      winDur,
    });
  }

  const bundlePath = buildEngineBundle();
  try {
    const {
      OnDeviceLineJudge,
      detectCourtQuadFromRgba,
      isPointInActiveCourtVolume,
      MatchTurnTracker,
      DEFAULT_CONFIRM_DELAY_MS,
    } = await import(`file://${bundlePath}`);
    const confirmDelayMs = opts.confirmDelayMs !== null ? opts.confirmDelayMs : DEFAULT_CONFIRM_DELAY_MS;
    console.log(`Confirm lookahead delay: ${confirmDelayMs} ms`);

    if (missingTasks.length > 0) {
      if (!fs.existsSync(opts.videoPath)) {
        throw new Error(`Video file not found: ${opts.videoPath}`);
      }
      console.log(
        `Extracting TrackNet detections for ${missingTasks.length}/${rallies.length} rallies via Headless Chrome + WebGPU...`
      );
      await extractWithChromeWebGPU(missingTasks, opts.videoPath, detectCourtQuadFromRgba, (entry) => {
        cache[entry.key] = entry;
        if (!opts.noCache) {
          fs.mkdirSync(path.dirname(opts.cachePath), { recursive: true });
          fs.writeFileSync(opts.cachePath, JSON.stringify(cache), 'utf8');
        }
      });
    } else {
      console.log(`Loaded all ${rallies.length} rallies from cache (${opts.cachePath})`);
    }

    // Stage 2: deterministic replay using production TS modules
    const poseCache =
      opts.poseCachePath && fs.existsSync(opts.poseCachePath)
        ? JSON.parse(fs.readFileSync(opts.poseCachePath, 'utf8'))
        : null;
    if (poseCache) {
      console.log(`Loaded pose + dead-ball cache (${opts.poseCachePath})`);
    }
    const rows = [];
    const details = [];

    for (let i = 0; i < rallies.length; i += 1) {
      const r = rallies[i];
      const key = `${videoBase}|${r.id}|${r.start_sec}|${r.end_sec}`;
      const entry = cache[key];
      if (!entry || !entry.calib) {
        rows.push({ idx: i + 1, r, err: 'missing_calib_or_cache' });
        continue;
      }

      const judge = new OnDeviceLineJudge();
      const cal = judge.setManualQuad(entry.calib.quad);
      cal.excludeBoxes = entry.calib.excludeBoxes || [];
      const tracker = new MatchTurnTracker(
        r.server_side === 'far' ? 'far' : 'near',
        r.court_mode === 'singles' ? 'singles' : 'doubles',
        { confirmDelayMs }
      );

      let lastNX = -1;
      let lastNY = -1;
      let lastTs = -1;
      let rawHits = 0;
      let volPass = 0;
      let committed = 0;
      let bounces = 0;
      let nets = 0;
      let rackets = 0;

      let predStartSec = null;
      let predStartHow = null;
      let predEndSec = null;
      let predEndEvents = [];
      let predEndReason = '';
      let predWinnerSide = null;
      const evLog = [];

      const baseWall = 10000;
      const gtIsServeFault = mapOutcomeCategory(r.outcome) === 'fault';
      const noteTrackerEvents = (events, vSec) => {
        for (const e of events || []) {
          const evSec =
            e.ts >= baseWall ? Number((entry.winStart + (e.ts - baseWall) / 1000).toFixed(1)) : vSec;
          if (predStartSec === null && (e.type === 'serve_started' || e.type === 'rally_confirmed')) {
            predStartSec = evSec;
            predStartHow = e.type;
          }
          if (e.type === 'serve_started') {
            evLog.push(`t=${evSec.toFixed(1)}s SERVE_START(${e.detail || ''})`);
          } else if (e.type === 'serve_in') {
            evLog.push(`t=${evSec.toFixed(1)}s RALLY_START(serve_in ${e.detail || ''})`);
          } else if (e.type === 'rally_confirmed') {
            evLog.push(`t=${evSec.toFixed(1)}s ${e.detail?.startsWith('Racket hit') ? 'HIT' : 'RALLY_START'}(${e.detail || ''})`);
          } else if (e.type === 'bounce_in' || e.type === 'fault' || e.type === 'let' || e.type === 'net') {
            evLog.push(`t=${evSec.toFixed(1)}s ${e.type.toUpperCase()}(${e.detail || ''})`);
          }
          if (
            predEndSec === null &&
            (e.type === 'point_end' || e.type === 'double_fault' || (gtIsServeFault && e.type === 'fault'))
          ) {
            predEndSec = evSec;
            predEndEvents.push(e);
            const st = tracker.getState();
            predEndReason = st.lastPointReason || e.detail || e.reason || e.type;
            predWinnerSide = st.lastPointWinnerSide || e.winnerSide || null;
            evLog.push(`t=${evSec.toFixed(1)}s POINT_END(${e.type}/${e.reason || ''} win=${predWinnerSide})`);
          }
        }
      };
      const poseEntry = poseCache?.rallies?.[key] || null;
      const poseByFi = new Map();
      if (poseEntry) {
        for (const pf of poseEntry.frames || []) poseByFi.set(pf.fi * 2, pf.persons);
      }
      for (const fr of entry.frames) {
        const wallNow = baseWall + fr.fi * 100;
        const vSec = Number((entry.winStart + fr.fi * 0.1).toFixed(1));
        const pPersons = poseByFi.get(fr.fi);
        if (pPersons) {
          judge.ingestPersons(
            pPersons,
            r.court_mode === 'singles' ? 'singles' : 'doubles',
            wallNow,
            16 / 9
          );
          tracker.onCourtAwareness(judge.getCourtAwarenessSnapshot(wallNow), wallNow);
        }
        const hasActive = lastNX >= 0 && wallNow - lastTs < 500;
        let best = null;
        for (const b of fr.blobs) {
          const minPk = b.cy < 0.65 ? 0.56 : 0.62;
          if (b.pk < minPk) continue;
          rawHits += 1;
          const inVol = isPointInActiveCourtVolume(
            b.cx,
            b.cy,
            cal,
            hasActive ? { hasActiveTrack: true, prevNormX: lastNX, prevNormY: lastNY } : undefined
          );
          if (inVol && (!best || b.pk > best.pk)) {
            best = {
              x: Math.round(b.cx * 1000),
              y: Math.round(b.cy * 1000),
              peak: Math.min(255, Math.round(160 + b.pk * 22)),
              area: b.area,
              pk: b.pk,
            };
          }
        }
        if (best) {
          volPass += 1;
          lastNX = best.x;
          lastNY = best.y;
          lastTs = wallNow;
        }

        const turnNow = tracker.getState();
        const res = judge.ingestNeuralDetection(best, 10, null, {
          courtMode: r.court_mode === 'singles' ? 'singles' : 'doubles',
          startedAtMs: baseWall - Math.round(entry.winStart * 1000),
          nowMs: wallNow,
          videoSec: vSec,
          turnPhase: turnNow.phase,
          serverSide: turnNow.serverSide,
          serveBox: turnNow.serveBox,
        });

        if (res.serveLaunch) {
          tracker.onServeLaunch(res.serveLaunch.side, res.serveLaunch.u, res.serveLaunch.ts);
          noteTrackerEvents(tracker.lastEvents, vSec);
        }
        if (res.racketHit) {
          rackets += 1;
          tracker.onRacketHit(res.racketHit.u, res.racketHit.v, res.racketHit.ts);
          noteTrackerEvents(tracker.lastEvents, vSec);
          evLog.push(`t=${vSec.toFixed(1)}s RACKET(${res.racketHit.side} ${res.racketHit.u},${res.racketHit.v})`);
        }
        if (res.ball) {
          committed += 1;
          tracker.onBallSample(res.ball.u, res.ball.v, wallNow, {
            zM: res.ball.heightM,
            calibrationLocked: true,
          });
          noteTrackerEvents(tracker.lastEvents, vSec);
        }
        if (res.bounceEvent) {
          const ev = res.bounceEvent;
          if (ev.is_net || ev.court_side === 'net') {
            nets += 1;
            tracker.onNetContact(ev.verdict === 'LET', wallNow);
            noteTrackerEvents(tracker.lastEvents, vSec);
            evLog.push(`t=${vSec.toFixed(1)}s NET(${ev.verdict})`);
          } else {
            bounces += 1;
            const { events } = tracker.onClassifiedBounce(ev.court_xy[0], ev.court_xy[1], wallNow);
            const evTags = events.map((e) => e.type).join(',');
            evLog.push(`t=${vSec.toFixed(1)}s BOUNCE(${ev.call_label} xy=${ev.court_xy[0]},${ev.court_xy[1]} ev=${evTags})`);
            noteTrackerEvents(events, vSec);
          }
        }
        const tickChanged = tracker.onTick(wallNow);
        if (tickChanged) noteTrackerEvents(tracker.lastEvents, vSec);
      }

      // Trailing ticks (3.5s) to allow inactivity / no-return winner settlement
      const lastWall = baseWall + entry.frames.length * 100;
      for (let tAdd = 200; tAdd <= 3600; tAdd += 200) {
        const wNow = lastWall + tAdd;
        const vSec = Number((entry.winStart + entry.frames.length * 0.1 + tAdd / 1000).toFixed(1));
        const tickChanged = tracker.onTick(wNow);
        if (tickChanged) noteTrackerEvents(tracker.lastEvents, vSec);
      }

      const gtCat = mapOutcomeCategory(r.outcome);
      const predCat = mapPredOutcome(predEndEvents, predEndReason);
      const startDetected = predStartSec !== null;
      const startDelta = startDetected ? Number((predStartSec - r.start_sec).toFixed(1)) : null;
      const endDelta = predEndSec !== null ? Number((predEndSec - r.end_sec).toFixed(1)) : null;
      const earlyFalseEnd = predEndSec !== null && predEndSec < r.end_sec - 2.0;
      const outcomeMatch = predCat === gtCat;
      const winnerMatch = !r.winner_side || predWinnerSide === r.winner_side;

      let status = 'ok';
      if (!startDetected) status = 'missed_start';
      else if (earlyFalseEnd) status = 'false_early_end';
      else if (predEndSec === null) status = 'missed_end';
      else if (!outcomeMatch) status = 'wrong_outcome';
      else if (!winnerMatch) status = 'wrong_winner';

      rows.push({
        idx: i + 1,
        r,
        calibScore: entry.calib.score,
        rawHits,
        volPass,
        committed,
        bounces,
        nets,
        rackets,
        startDetected,
        predStartSec,
        predStartHow,
        startDelta,
        predEndSec,
        endDelta,
        gtCat,
        predCat,
        predEndReason,
        gtWin: r.winner_side || '?',
        predWin: predWinnerSide || '-',
        outcomeMatch,
        winnerMatch,
        status,
      });
      details.push({ idx: i + 1, r, status, evLog });
    }

    // Print summary table
    console.log('\n=== LINEJUDGE RALLY EVALUATION SCORECARD ===');
    console.log(
      ' # | GT Window        | GT Outcome      | Cal  | Hit/Vol/Cmt | B/N/Rk | Start(Δs)     | End(Δs)       | Pred Outcome    | Win(gt/pr) | Status'
    );
    console.log('-'.repeat(148));
    for (const row of rows) {
      if (row.err) {
        console.log(`${String(row.idx).padStart(2)} | ERROR: ${row.err}`);
        continue;
      }
      const win = `${row.r.start_sec.toFixed(1)}–${row.r.end_sec.toFixed(1)}s`.padEnd(16);
      const gtOut = row.r.outcome.padEnd(15);
      const calStr = row.calibScore.toFixed(2).padEnd(4);
      const hvc = `${row.rawHits}/${row.volPass}/${row.committed}`.padEnd(11);
      const bnr = `${row.bounces}/${row.nets}/${row.rackets}`.padEnd(6);
      const stStr = row.startDetected
        ? `${row.predStartSec.toFixed(1)} (${row.startDelta >= 0 ? '+' : ''}${row.startDelta})`.padEnd(13)
        : 'MISS'.padEnd(13);
      const enStr =
        row.predEndSec !== null
          ? `${row.predEndSec.toFixed(1)} (${row.endDelta >= 0 ? '+' : ''}${row.endDelta})`.padEnd(13)
          : 'MISS'.padEnd(13);
      const prOut = row.predCat.padEnd(15);
      const winCmp = `${row.gtWin}/${row.predWin}`.padEnd(10);
      console.log(
        `${String(row.idx).padStart(2)} | ${win} | ${gtOut} | ${calStr} | ${hvc} | ${bnr} | ${stStr} | ${enStr} | ${prOut} | ${winCmp} | ${row.status}`
      );
    }

    const valid = rows.filter((x) => !x.err);
    const total = valid.length;
    const startsOk = valid.filter((x) => x.startDetected).length;
    const endsOk = valid.filter((x) => x.predEndSec !== null).length;
    const outOk = valid.filter((x) => x.outcomeMatch).length;
    const winOk = valid.filter((x) => x.winnerMatch).length;
    const exactOk = valid.filter((x) => x.status === 'ok').length;
    const byStatus = {};
    for (const x of valid) byStatus[x.status] = (byStatus[x.status] || 0) + 1;
    const avgStartDelta =
      startsOk > 0
        ? (valid.filter((x) => x.startDelta !== null).reduce((s, x) => s + x.startDelta, 0) / startsOk).toFixed(2)
        : 'n/a';
    const serveStarts = valid.filter((x) => x.predStartHow === 'serve_started').length;
    const rallyRecs = valid.filter((x) => x.predStartHow === 'rally_confirmed').length;

    console.log('\n=== AGGREGATE ===');
    console.log(`Total rallies evaluated : ${total}`);
    console.log(`Start detected          : ${startsOk}/${total} (${((startsOk / total) * 100).toFixed(0)}%)  [serve_started=${serveStarts}, rally_confirmed=${rallyRecs}, avg Δ=${avgStartDelta}s]`);
    console.log(`End detected            : ${endsOk}/${total} (${((endsOk / total) * 100).toFixed(0)}%)`);
    console.log(`Outcome category match  : ${outOk}/${total} (${((outOk / total) * 100).toFixed(0)}%)`);
    console.log(`Winner side match       : ${winOk}/${total} (${((winOk / total) * 100).toFixed(0)}%)`);
    console.log(`Fully exact             : ${exactOk}/${total} (${((exactOk / total) * 100).toFixed(0)}%)`);
    console.log(`Failure breakdown       :`, byStatus);

    if (poseCache && Array.isArray(poseCache.deadGaps) && poseCache.deadGaps.length > 0) {
      let gapStarts = 0;
      let gapOuts = 0;
      let gapFaults = 0;
      for (const g of poseCache.deadGaps) {
        if (!g || !g.calib) continue;
        const gj = new OnDeviceLineJudge();
        const gcal = gj.setManualQuad(g.calib.quad);
        gcal.excludeBoxes = g.calib.excludeBoxes || [];
        const gt = new MatchTurnTracker('near', 'doubles', { confirmDelayMs });
        const gPoseByFi = new Map();
        for (const pf of g.poseFrames || []) gPoseByFi.set(pf.fi * 2, pf.persons);
        let glx = -1, gly = -1, glt = -1;
        const countGapEvs = (evs) => {
          for (const e of evs || []) {
            if (e.type === 'serve_started' || e.type === 'rally_confirmed') gapStarts += 1;
            if (e.type === 'point_end' && e.reason === 'out') gapOuts += 1;
            if (e.type === 'fault' || e.type === 'double_fault') gapFaults += 1;
          }
        };
        for (const fr of g.wasbFrames || []) {
          const wallNow = 10000 + fr.fi * 100;
          const vSec = Number((g.winStart + fr.fi * 0.1).toFixed(1));
          const pp = gPoseByFi.get(fr.fi);
          if (pp) {
            gj.ingestPersons(pp, 'doubles', wallNow, 16 / 9);
            gt.onCourtAwareness(gj.getCourtAwarenessSnapshot(wallNow), wallNow);
          }
          const hasAct = glx >= 0 && wallNow - glt < 500;
          let best = null;
          for (const b of fr.blobs || []) {
            const minPk = b.cy < 0.65 ? 0.56 : 0.62;
            if (b.pk < minPk) continue;
            if (isPointInActiveCourtVolume(b.cx, b.cy, gcal, hasAct ? { hasActiveTrack: true, prevNormX: glx, prevNormY: gly } : undefined)) {
              if (!best || b.pk > best.pk) {
                best = { x: Math.round(b.cx * 1000), y: Math.round(b.cy * 1000), peak: Math.min(255, Math.round(160 + b.pk * 22)), area: b.area };
              }
            }
          }
          if (best) { glx = best.x; gly = best.y; glt = wallNow; }
          const stNow = gt.getState();
          const res = gj.ingestNeuralDetection(best, 10, null, {
            courtMode: 'doubles', startedAtMs: 10000 - Math.round(g.winStart * 1000), nowMs: wallNow, videoSec: vSec,
            turnPhase: stNow.phase, serverSide: stNow.serverSide, serveBox: stNow.serveBox,
          });
          if (res.serveLaunch) { gt.onServeLaunch(res.serveLaunch.side, res.serveLaunch.u, res.serveLaunch.ts); countGapEvs(gt.lastEvents); }
          if (res.racketHit) { gt.onRacketHit(res.racketHit.u, res.racketHit.v, res.racketHit.ts); countGapEvs(gt.lastEvents); }
          if (res.ball) { gt.onBallSample(res.ball.u, res.ball.v, wallNow, { zM: res.ball.heightM, calibrationLocked: true }); countGapEvs(gt.lastEvents); }
          if (res.bounceEvent) {
            const ev = res.bounceEvent;
            if (ev.is_net || ev.court_side === 'net') { gt.onNetContact(ev.verdict === 'LET', wallNow); countGapEvs(gt.lastEvents); }
            else { const { events } = gt.onClassifiedBounce(ev.court_xy[0], ev.court_xy[1], wallNow); countGapEvs(events); }
          }
          gt.onTick(wallNow); countGapEvs(gt.lastEvents);
        }
        const gLastWall = 10000 + (g.wasbFrames?.length || 0) * 100;
        for (let tAdd = 200; tAdd <= confirmDelayMs + 400; tAdd += 200) {
          gt.onTick(gLastWall + tAdd); countGapEvs(gt.lastEvents);
        }
      }
      console.log(`\n=== DEAD-BALL / PRE-SERVE FALSE-ALARM CHECK (${poseCache.deadGaps.length} x ${poseCache.deadGaps[0]?.winDur || 10}s clips) ===`);
      console.log(`  False starts : ${gapStarts}  |  False OUTs : ${gapOuts}  |  False FAULTs : ${gapFaults}`);
    }

    console.log('\n=== PER-RALLY EVENT TIMELINES ===');
    for (const d of details) {
      console.log(
        `\n#${d.idx} [${d.status}] GT: ${d.r.start_sec.toFixed(1)}–${d.r.end_sec.toFixed(1)}s | ${d.r.outcome} by=${d.r.by_side} win=${d.r.winner_side} srv=${d.r.server_side}`
      );
      if (d.evLog.length === 0) console.log('  (no events emitted)');
      else for (const line of d.evLog) console.log(`  ${line}`);
    }
  } finally {
    try {
      fs.unlinkSync(bundlePath);
    } catch {
      // ignore
    }
  }
}

main().catch((err) => {
  console.error('EVAL FAILED:', err);
  process.exit(1);
});
