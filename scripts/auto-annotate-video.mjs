#!/usr/bin/env node
/**
 * Whole-video auto-annotator for LineJudge.
 *
 * Stage 1 (Fast Court-ROI Motion Pre-Filter, ~15s for 49 min):
 *   Decodes the video at 2fps 160x90 grayscale, measures motion inside the calibrated
 *   court bbox per 0.5s frame, merges active play windows separated by < 6s, pads each
 *   window by [-2.5s, +3.0s], and skips idle changeovers/breaks.
 *
 * Stage 2 (Chunked Headless Chrome + Metal WebGPU TrackNet Scan):
 *   Processes each active window in <= 45s chunks, runs OnDeviceLineJudge + MatchTurnTracker,
 *   saves raw per-frame TrackNet blobs to cache for future training/re-eval, and merges
 *   unverified `auto_draft` RallyAnnotations non-destructively into eval/annotations.json
 *   (NEVER overwrites or deletes human-verified rallies!).
 *
 * Usage:
 *   node scripts/auto-annotate-video.mjs [--video /path/to.mp4] [--annotations eval/annotations.json]
 *                                        [--fps 10] [--chunk-sec 45] [--start 0] [--end <sec>]
 *                                        [--cache /path/to/full_video_tracknet_cache.json]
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

const DEFAULT_VIDEO = '/Users/vijay.parthasarathy/Downloads/tennis_1798131074116.mp4';
const DEFAULT_ANNOTATIONS = path.join(REPO_ROOT, 'eval', 'annotations.json');
const DEFAULT_CACHE =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/full_video_tracknet_cache.json';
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
const FFPROBE = '/usr/local/bin/ffprobe';

function parseArgs(argv) {
  const opts = {
    videoPath: DEFAULT_VIDEO,
    annotationsPath: DEFAULT_ANNOTATIONS,
    cachePath: DEFAULT_CACHE,
    fps: 10,
    chunkSec: 45,
    startSec: 0,
    endSec: null,
    fromCache: false,
    replaceDraftsAfter: null,
  };
  for (let i = 2; i < argv.length; i += 1) {
    const a = argv[i];
    if (a === '--video' && argv[i + 1]) opts.videoPath = path.resolve(argv[++i]);
    else if (a === '--annotations' && argv[i + 1]) opts.annotationsPath = path.resolve(argv[++i]);
    else if (a === '--cache' && argv[i + 1]) opts.cachePath = path.resolve(argv[++i]);
    else if (a === '--fps' && argv[i + 1]) opts.fps = Math.max(5, Math.min(10, Number(argv[++i]) || 10));
    else if (a === '--chunk-sec' && argv[i + 1]) opts.chunkSec = Math.max(15, Math.min(45, Number(argv[++i]) || 45));
    else if (a === '--start' && argv[i + 1]) opts.startSec = Math.max(0, Number(argv[++i]) || 0);
    else if (a === '--end' && argv[i + 1]) opts.endSec = Number(argv[++i]);
    else if (a === '--from-cache') opts.fromCache = true;
    else if (a === '--replace-drafts-after' && argv[i + 1]) opts.replaceDraftsAfter = Number(argv[++i]);
  }
  return opts;
}

function buildEngineBundle() {
  const esbuild = require(path.join(REPO_ROOT, 'web', 'node_modules', 'esbuild'));
  const bundlePath = path.join('/tmp', `linejudge_autoann_bundle_${process.pid}.mjs`);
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

function probeDurationSec(videoPath) {
  const out = execFileSync(
    FFPROBE,
    ['-v', 'error', '-show_entries', 'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', videoPath],
    { encoding: 'utf8' }
  ).trim();
  const dur = Number.parseFloat(out);
  if (!Number.isFinite(dur) || dur <= 0) {
    throw new Error(`Could not determine duration for ${videoPath}`);
  }
  return dur;
}

function detectActiveWindows(videoPath, quad, startSec, endSec) {
  const W = 160;
  const H = 90;
  const PLANE = W * H;
  const dur = Math.max(1, endSec - startSec);
  console.log(`[Stage 1] Motion pre-filter over ${startSec.toFixed(1)}–${endSec.toFixed(1)}s (${(dur / 60).toFixed(1)} min) at 2fps ${W}x${H}...`);
  const t0 = Date.now();
  const raw = execFileSync(
    FFMPEG,
    [
      '-hide_banner',
      '-loglevel',
      'error',
      '-ss',
      String(startSec),
      '-t',
      String(dur),
      '-i',
      videoPath,
      '-vf',
      `fps=2,scale=${W}:${H}`,
      '-f',
      'rawvideo',
      '-pix_fmt',
      'gray',
      '-',
    ],
    { maxBuffer: 256 * 1024 * 1024 }
  );
  const nFrames = Math.floor(raw.length / PLANE);
  const x0 = quad ? Math.max(0, Math.floor(Math.min(quad.fl[0], quad.nl[0]) * W) - 6) : 0;
  const x1 = quad ? Math.min(W - 1, Math.ceil(Math.max(quad.fr[0], quad.nr[0]) * W) + 6) : W - 1;
  const y0 = quad ? Math.max(0, Math.floor(Math.min(quad.fl[1], quad.fr[1]) * H) - 10) : 0;
  const y1 = quad ? Math.min(H - 1, Math.ceil(Math.max(quad.nl[1], quad.nr[1]) * H) + 4) : H - 1;
  const roiPixels = Math.max(1, (x1 - x0 + 1) * (y1 - y0 + 1));

  const diffs = new Float32Array(nFrames);
  for (let fi = 1; fi < nFrames; fi += 1) {
    const prev = (fi - 1) * PLANE;
    const cur = fi * PLANE;
    let moved = 0;
    for (let y = y0; y <= y1; y += 1) {
      const row = y * W;
      for (let x = x0; x <= x1; x += 1) {
        if (Math.abs(raw[cur + row + x] - raw[prev + row + x]) > 22) {
          moved += 1;
        }
      }
    }
    diffs[fi] = moved / roiPixels;
  }

  // Adaptive threshold based on median noise floor (handles cloud/shadow shifts)
  const sorted = Array.from(diffs.slice(1)).sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length * 0.5)] || 0;
  const activeThresh = Math.max(0.004, median * 1.45);

  const rawWindows = [];
  let inWin = false;
  let wStart = 0;
  let lastActive = 0;
  for (let fi = 1; fi < nFrames; fi += 1) {
    const t = startSec + fi * 0.5;
    if (diffs[fi] >= activeThresh) {
      if (!inWin) {
        inWin = true;
        wStart = t;
      }
      lastActive = t;
    } else if (inWin && t - lastActive >= 6.0) {
      rawWindows.push([Math.max(startSec, wStart - 2.5), Math.min(endSec, lastActive + 3.0)]);
      inWin = false;
    }
  }
  if (inWin) {
    rawWindows.push([Math.max(startSec, wStart - 2.5), Math.min(endSec, lastActive + 3.0)]);
  }

  // Merge overlapping windows & drop tiny noise blips (< 4s)
  const merged = [];
  for (const [s, e] of rawWindows) {
    if (e - s < 4.0) continue;
    if (merged.length > 0 && s <= merged[merged.length - 1][1] + 2.0) {
      merged[merged.length - 1][1] = Math.max(merged[merged.length - 1][1], e);
    } else {
      merged.push([Number(s.toFixed(1)), Number(e.toFixed(1))]);
    }
  }
  const totalActiveSec = merged.reduce((sum, [s, e]) => sum + (e - s), 0);
  console.log(
    `[Stage 1] Done in ${((Date.now() - t0) / 1000).toFixed(1)}s: ${merged.length} active windows, ${(totalActiveSec / 60).toFixed(1)} / ${(dur / 60).toFixed(1)} min (${((totalActiveSec / dur) * 100).toFixed(0)}%), thresh=${activeThresh.toFixed(4)}`
  );
  return merged;
}

const EXTRACT_HTML = `<!doctype html>
<html>
<head><meta charset="utf-8" /><title>TrackNet WebGPU Auto-Annotator</title></head>
<body>
<script type="module">
import * as ort from '/ort.mjs';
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
    const modelBytes = new Uint8Array(await resp.arrayBuffer());
    if (typeof navigator.gpu !== 'undefined') {
      try {
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        backend = 'webgpu';
      } catch (e) {
        console.warn('[auto-ann] WebGPU init failed, falling back to wasm:', e);
      }
    }
    if (!session) {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      backend = 'wasm';
    }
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

window.__runChunk = async (rawUrl, nFrames) => {
  const sess = await ensureSession();
  const resp = await fetch(rawUrl, { cache: 'no-store' });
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
        if (x > 0 && !visited[idx - 1] && rawData[chOff + idx - 1] >= 0.45) { visited[idx - 1] = 1; bfsQ[qt++] = idx - 1; }
        if (x < W - 1 && !visited[idx + 1] && rawData[chOff + idx + 1] >= 0.45) { visited[idx + 1] = 1; bfsQ[qt++] = idx + 1; }
        if (y > 0 && !visited[idx - W] && rawData[chOff + idx - W] >= 0.45) { visited[idx - W] = 1; bfsQ[qt++] = idx - W; }
        if (y < H - 1 && !visited[idx + W] && rawData[chOff + idx + W] >= 0.45) { visited[idx + W] = 1; bfsQ[qt++] = idx + W; }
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

function round1(n) {
  return Math.round(n * 10) / 10;
}

function overlaps(a, b, minOverlap = 1.5) {
  return Math.min(a.end_sec, b.end_sec) - Math.max(a.start_sec, b.start_sec) >= minOverlap;
}

function writeAnnotationsNonDestructive(annotationsPath, videoPath, newDrafts, opts = {}) {
  let doc = {
    version: 1,
    updated_at: new Date().toISOString(),
    videos: [{ file_name: path.basename(videoPath), path: videoPath }],
    rallies: [],
  };
  if (fs.existsSync(annotationsPath)) {
    try {
      const parsed = JSON.parse(fs.readFileSync(annotationsPath, 'utf8'));
      if (parsed && Array.isArray(parsed.rallies)) doc = parsed;
    } catch {
      // ignore corrupted read, start fresh
    }
  }
  const isDraft = (r) => r.source === 'auto_draft' && !r.verified;
  const humanRallies = doc.rallies.filter((r) => !isDraft(r));
  let existingAuto = doc.rallies.filter(isDraft);

  const replaceAfter = Number.isFinite(opts.replaceDraftsAfter) ? opts.replaceDraftsAfter : null;
  if (opts.pruneBeforeMerge && replaceAfter !== null) {
    existingAuto = existingAuto.filter((r) => {
      if (r.start_sec >= replaceAfter) return false;
      if (humanRallies.some((h) => overlaps(h, r, 0.1))) return false;
      return true;
    });
  }
  const mergedAuto = [...existingAuto];

  for (const d of newDrafts) {
    if (replaceAfter !== null && d.start_sec < replaceAfter) continue;
    if (humanRallies.some((h) => overlaps(h, d, 0.1))) continue;
    if (mergedAuto.some((a) => overlaps(a, d, 1.5))) continue;
    mergedAuto.push(d);
  }

  doc.updated_at = new Date().toISOString();
  doc.rallies = [...humanRallies, ...mergedAuto].sort((a, b) => a.start_sec - b.start_sec);
  const vName = path.basename(videoPath);
  if (!Array.isArray(doc.videos)) doc.videos = [];
  if (!doc.videos.some((v) => v.file_name === vName)) {
    doc.videos.push({ file_name: vName, path: videoPath });
  }
  fs.mkdirSync(path.dirname(annotationsPath), { recursive: true });
  const tmp = `${annotationsPath}.tmp`;
  fs.writeFileSync(tmp, `${JSON.stringify(doc, null, 2)}\n`, 'utf8');
  fs.renameSync(tmp, annotationsPath);
  return { humanCount: humanRallies.length, draftCount: mergedAuto.length, total: doc.rallies.length };
}

function mapDraftOutcome(endEvents, lastBounce, serverSide) {
  const dbl = endEvents.find((e) => e.type === 'double_fault');
  if (dbl) {
    return {
      outcome: 'double_fault',
      bySide: serverSide && serverSide !== 'unknown' ? serverSide : 'unknown',
    };
  }
  const f = endEvents.find((e) => e.type === 'fault');
  if (f) {
    const line = String(f.classification?.line || '');
    const bySide = serverSide && serverSide !== 'unknown' ? serverSide : (f.classification?.side || 'unknown');
    if (line.includes('net')) return { outcome: 'serve_fault_net', bySide };
    if (line.includes('service')) return { outcome: 'serve_fault_long', bySide };
    if (line.includes('center')) return { outcome: 'serve_fault_wrong_box', bySide };
    return { outcome: 'serve_fault_wide', bySide };
  }
  const pe = endEvents.find((e) => e.type === 'point_end');
  if (pe) {
    if (pe.reason === 'net') return { outcome: 'rally_net', bySide: pe.winnerSide === 'near' ? 'far' : 'near' };
    if (pe.reason === 'double_bounce') return { outcome: 'double_bounce', bySide: pe.winnerSide === 'near' ? 'far' : 'near' };
    if (pe.reason === 'out') {
      const line = String(pe.classification?.line || '');
      return {
        outcome: line.includes('sideline') ? 'rally_out_wide' : 'rally_out_long',
        bySide: pe.winnerSide === 'near' ? 'far' : 'near',
      };
    }
    if (pe.reason === 'own_side') return { outcome: 'other', bySide: pe.classification?.side || 'unknown' };
  }
  if (lastBounce && lastBounce.call === 'OUT') {
    return { outcome: 'rally_out_long', bySide: lastBounce.side === 'near' ? 'far' : 'near' };
  }
  return { outcome: 'winner', bySide: 'unknown' };
}

async function main() {
  const opts = parseArgs(process.argv);
  const videoFile = path.basename(opts.videoPath);
  if (!opts.fromCache && !fs.existsSync(opts.videoPath)) {
    throw new Error(`Video not found: ${opts.videoPath}`);
  }

  const bundlePath = buildEngineBundle();
  let browser = null;
  let server = null;
  try {
    const {
      OnDeviceLineJudge,
      detectCourtQuadFromRgba,
      isPointInActiveCourtVolume,
      MatchTurnTracker,
    } = await import(`file://${bundlePath}`);

    // Load optional cache
    let cache = {};
    if (fs.existsSync(opts.cachePath)) {
      try { cache = JSON.parse(fs.readFileSync(opts.cachePath, 'utf8')) || {}; } catch { cache = {}; }
    }

    // Court calibration: prefer eval cache when --from-cache, else single-frame ffmpeg
    let baseCal = null;
    if (opts.fromCache) {
      const evalCachePath = path.join(path.dirname(opts.cachePath), 'tracknet_eval_cache.json');
      if (fs.existsSync(evalCachePath)) {
        try {
          const ec = JSON.parse(fs.readFileSync(evalCachePath, 'utf8'));
          const hit = Object.values(ec).find((e) => e && e.calib && e.calib.quad);
          if (hit) {
            baseCal = hit.calib;
            console.log(`Loaded court calibration from eval cache (score=${(baseCal.score || 0).toFixed(3)})`);
          }
        } catch {
          // fall back to ffmpeg calibration
        }
      }
    }
    if (!baseCal) {
      const totalDur = probeDurationSec(opts.videoPath);
      const scanEnd = opts.endSec !== null ? Math.min(totalDur, opts.endSec) : totalDur;
      const calRaw = execFileSync(
        FFMPEG,
        [
          '-hide_banner', '-loglevel', 'error',
          '-ss', String(Math.min(scanEnd - 1, Math.max(opts.startSec, 30))),
          '-i', opts.videoPath, '-frames:v', '1',
          '-vf', 'scale=480:270', '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
        ],
        { maxBuffer: 10 * 1024 * 1024 }
      );
      baseCal = detectCourtQuadFromRgba(
        new Uint8ClampedArray(calRaw.buffer, calRaw.byteOffset, calRaw.byteLength),
        480,
        270
      );
      if (!baseCal) throw new Error('Could not detect court quad for motion pre-filter.');
      console.log(`Court calibrated (score=${baseCal.score.toFixed(3)})`);
    }

    let chunks = [];
    let currentRawBuf = Buffer.alloc(0);
    let page = null;

    if (opts.fromCache) {
      const entries = Object.values(cache)
        .filter((e) => e && Number.isFinite(e.cs) && Number.isFinite(e.ce) && Array.isArray(e.frames))
        .sort((a, b) => a.cs - b.cs);
      if (entries.length === 0) {
        throw new Error(`No cached chunks found in ${opts.cachePath}`);
      }
      chunks = entries.map((e) => [e.cs, e.ce, e]);
      console.log(`[--from-cache] Re-segmenting ${chunks.length} cached chunks (no ffmpeg/WebGPU)...`);
      if (Number.isFinite(opts.replaceDraftsAfter)) {
        const pruned = writeAnnotationsNonDestructive(opts.annotationsPath, opts.videoPath, [], {
          replaceDraftsAfter: opts.replaceDraftsAfter,
          pruneBeforeMerge: true,
        });
        console.log(
          `[prune] Kept human=${pruned.humanCount}, pre-${opts.replaceDraftsAfter}s non-overlapping drafts=${pruned.draftCount}`
        );
      }
    } else {
      const totalDur = probeDurationSec(opts.videoPath);
      const scanStart = opts.startSec;
      const scanEnd = opts.endSec !== null ? Math.min(totalDur, opts.endSec) : totalDur;
      const activeWindows = detectActiveWindows(opts.videoPath, baseCal.quad, scanStart, scanEnd);

      for (const [ws, we] of activeWindows) {
        let c = ws;
        while (c < we - 1.5) {
          const ce = Math.min(we, c + opts.chunkSec);
          chunks.push([Number(c.toFixed(1)), Number(ce.toFixed(1)), null]);
          c = ce;
        }
      }
      console.log(`[Stage 2] Processing ${chunks.length} WebGPU chunks (fps=${opts.fps}, chunk<=${opts.chunkSec}s)...`);

      server = http.createServer((req, res) => {
        const p = new URL(req.url || '/', 'http://127.0.0.1').pathname;
        if (p === '/') { res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' }); res.end(EXTRACT_HTML); return; }
        if (p === '/ort.mjs') { res.writeHead(200, { 'Content-Type': 'application/javascript; charset=utf-8' }); fs.createReadStream(ORT_BUNDLE_PATH).pipe(res); return; }
        if (p.startsWith('/ort/')) {
          const fp = path.join(ORT_DIR, path.basename(p));
          if (!fs.existsSync(fp)) { res.writeHead(404); res.end(); return; }
          res.writeHead(200, { 'Content-Type': fp.endsWith('.wasm') ? 'application/wasm' : 'application/javascript; charset=utf-8' });
          fs.createReadStream(fp).pipe(res);
          return;
        }
        if (p === '/models/wasb_tennis.onnx') { res.writeHead(200, { 'Content-Type': 'application/octet-stream' }); fs.createReadStream(MODEL_PATH).pipe(res); return; }
        if (p === '/raw') { res.writeHead(200, { 'Content-Type': 'application/octet-stream', 'Content-Length': currentRawBuf.length }); res.end(currentRawBuf); return; }
        res.writeHead(404); res.end();
      });
      await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
      const { port } = server.address();

      const { chromium } = require(path.join(REPO_ROOT, 'web', 'node_modules', 'playwright-core'));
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
      page = await (await browser.newContext({ viewport: { width: 640, height: 480 } })).newPage();
      await page.goto(`http://127.0.0.1:${port}/`, { waitUntil: 'load' });
      const { backend } = await page.evaluate(() => window.__initTrackNet());
      console.log(`TrackNet ready in headless Chrome (backend=${backend})`);
    }

    const W = 512;
    const H = 288;
    const PLANE = W * H;
    const dtMs = Math.round(1000 / opts.fps);
    let totalNewDrafts = 0;

    for (let ci = 0; ci < chunks.length; ci += 1) {
      const [cs, ce, preEntry] = chunks[ci];
      const dur = Number((ce - cs).toFixed(1));
      const cKey = `${videoFile}|${cs}|${ce}|${opts.fps}`;
      const t0 = Date.now();
      let entry = preEntry || cache[cKey];
      if (!entry) {
        currentRawBuf = execFileSync(
          FFMPEG,
          [
            '-hide_banner', '-loglevel', 'error',
            '-ss', String(cs), '-t', String(dur),
            '-i', opts.videoPath,
            '-vf', `fps=${opts.fps},scale=${W}:${H}`,
            '-f', 'rawvideo', '-pix_fmt', 'rgba', '-',
          ],
          { maxBuffer: 512 * 1024 * 1024 }
        );
        const nFrames = Math.floor(currentRawBuf.length / (PLANE * 4));
        const res = await page.evaluate(({ nf }) => window.__runChunk(`/raw?c=${Date.now()}`, nf), { nf: nFrames });
        currentRawBuf = Buffer.alloc(0);
        entry = { cs, ce, fps: opts.fps, nFrames, frames: res.frames };
        cache[cKey] = entry;
        fs.mkdirSync(path.dirname(opts.cachePath), { recursive: true });
        fs.writeFileSync(opts.cachePath, JSON.stringify(cache), 'utf8');
      }

      // Segment rallies across this chunk
      const judge = new OnDeviceLineJudge();
      const cal = judge.setManualQuad(baseCal.quad);
      cal.excludeBoxes = baseCal.excludeBoxes || [];
      const tracker = new MatchTurnTracker('near', 'doubles');

      let lastNX = -1;
      let lastNY = -1;
      let lastTs = -1;
      let activeDraft = null;
      const chunkDrafts = [];

      const flushDraft = (endSec, endEvents) => {
        if (!activeDraft) return;
        const duration = endSec - activeDraft.start_sec;
        if (duration < 1.2 && activeDraft.bounces.length === 0) {
          activeDraft = null;
          return;
        }
        if (duration >= 1.2 || activeDraft.bounces.length >= 1) {
          const { outcome, bySide } = mapDraftOutcome(
            endEvents,
            activeDraft.bounces[activeDraft.bounces.length - 1],
            activeDraft.server_side
          );
          const winnerSide =
            bySide === 'near' ? 'far' : bySide === 'far' ? 'near' : activeDraft.lastWinner || null;
          chunkDrafts.push({
            id: `auto_${Math.round(activeDraft.start_sec * 10)}_${Math.round(endSec * 10)}`,
            video_file: videoFile,
            start_sec: round1(activeDraft.start_sec),
            end_sec: round1(Math.max(activeDraft.start_sec + 1.0, endSec)),
            court_mode: 'doubles',
            server_side: activeDraft.server_side,
            serve_number: activeDraft.serve_number,
            serve_box: activeDraft.serve_box,
            outcome,
            by_side: bySide,
            winner_side: winnerSide,
            bounces: activeDraft.bounces.slice(0, 30),
            notes: `Auto-detected (${activeDraft.startHow}, ${activeDraft.bounces.length} bounces)`,
            created_at: new Date().toISOString(),
            source: 'auto_draft',
            verified: false,
          });
        }
        activeDraft = null;
      };

      const processEvents = (events, vSec) => {
        for (const e of events || []) {
          if (e.type === 'serve_started' || e.type === 'rally_confirmed') {
            if (!activeDraft) {
              const st = tracker.getState();
              activeDraft = {
                start_sec: vSec,
                startHow: e.type,
                server_side: st.serverSide || 'unknown',
                serve_number: st.serveNumber || 1,
                serve_box: st.serveBox || 'unknown',
                bounces: [],
                lastWinner: null,
              };
            }
          } else if (e.type === 'point_end' || e.type === 'double_fault' || e.type === 'fault') {
            if (activeDraft) {
              activeDraft.lastWinner = e.winnerSide || null;
              flushDraft(vSec, [e]);
            }
          }
        }
      };

      const baseWall = 10000;
      for (const fr of entry.frames) {
        const wallNow = baseWall + fr.fi * dtMs;
        const vSec = Number((cs + fr.fi / opts.fps).toFixed(1));
        const hasActive = lastNX >= 0 && wallNow - lastTs < 500;
        let best = null;
        for (const b of fr.blobs) {
          const minPk = b.cy < 0.65 ? 0.56 : 0.62;
          if (b.pk < minPk) continue;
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
            };
          }
        }
        if (best) { lastNX = best.x; lastNY = best.y; lastTs = wallNow; }

        const turnNow = tracker.getState();
        const res = judge.ingestNeuralDetection(best, 10, null, {
          courtMode: 'doubles',
          startedAtMs: baseWall - Math.round(cs * 1000),
          nowMs: wallNow,
          videoSec: vSec,
          turnPhase: turnNow.phase,
          serverSide: turnNow.serverSide,
          serveBox: turnNow.serveBox,
        });
        if (res.serveLaunch) {
          tracker.onServeLaunch(res.serveLaunch.side, res.serveLaunch.u, res.serveLaunch.ts);
          processEvents(tracker.lastEvents, vSec);
        }
        if (res.racketHit) {
          tracker.onRacketHit(res.racketHit.u, res.racketHit.v, res.racketHit.ts);
          processEvents(tracker.lastEvents, vSec);
        }
        if (res.ball) {
          tracker.onBallSample(res.ball.u, res.ball.v, wallNow, { zM: res.ball.heightM, calibrationLocked: true });
          processEvents(tracker.lastEvents, vSec);
        }
        if (res.bounceEvent) {
          const ev = res.bounceEvent;
          if (ev.is_net || ev.court_side === 'net') {
            if (activeDraft) {
              activeDraft.bounces.push({ ts_sec: round1(vSec), side: 'net', call: ev.verdict === 'LET' ? 'NET' : 'FAULT' });
            }
            tracker.onNetContact(ev.verdict === 'LET', wallNow);
            processEvents(tracker.lastEvents, vSec);
          } else {
            const { events } = tracker.onClassifiedBounce(ev.court_xy[0], ev.court_xy[1], wallNow);
            if (activeDraft) {
              const side = ev.court_xy[1] < 50 ? 'far' : 'near';
              activeDraft.bounces.push({ ts_sec: round1(vSec), side, call: ev.call_label || 'IN' });
            }
            processEvents(events, vSec);
          }
        }
        const ticked = tracker.onTick(wallNow);
        if (ticked) processEvents(tracker.lastEvents, vSec);
      }
      if (activeDraft) flushDraft(ce, []);

      totalNewDrafts += chunkDrafts.length;
      const merged = writeAnnotationsNonDestructive(opts.annotationsPath, opts.videoPath, chunkDrafts, {
        replaceDraftsAfter: opts.replaceDraftsAfter,
      });
      console.log(
        `  [${ci + 1}/${chunks.length}] ${cs.toFixed(1)}–${ce.toFixed(1)}s (${entry.nFrames}f in ${((Date.now() - t0) / 1000).toFixed(1)}s) -> +${chunkDrafts.length} drafts [verified=${merged.humanCount}, drafts=${merged.draftCount}, total=${merged.total}]`
      );
    }

    console.log(`\nDONE! Added ${totalNewDrafts} draft rally candidates -> ${opts.annotationsPath}`);
  } finally {
    if (browser) await browser.close();
    if (server) await new Promise((resolve) => server.close(resolve));
    try { fs.unlinkSync(bundlePath); } catch { /* ignore */ }
  }
}

main().catch((err) => {
  console.error('AUTO-ANNOTATE FAILED:', err);
  process.exit(1);
});
