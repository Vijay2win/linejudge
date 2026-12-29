/**
 * Dedicated Web Worker running TrackNet (BallTrackerNet, 10.7M CNN) via ONNX Runtime Web
 * (WebGPU primary -> WASM SIMD fallback) completely off the UI main thread.
 *
 * Input: 3 consecutive 512x288 BGR frames stacked into (1, 9, 288, 512) float32 [0..1]
 * Output: Compact (1, 288, 512) argmax heatmap (0..255), post-processed via connected-component
 * blob centroid to isolate real tennis balls with zero false positives on players/net tape.
 */

import * as ort from 'onnxruntime-web/webgpu';

const W = 512;
const H = 288;
const PLANE = W * H;
const MODEL_URL = '/models/wasb_tennis.onnx';
const MEAN = [0.485, 0.456, 0.406] as const;
const STD = [0.229, 0.224, 0.225] as const;

let session: ort.InferenceSession | null = null;
let activeBackend: 'webgpu' | 'wasm' = 'wasm';
let initPromise: Promise<void> | null = null;

// 3-frame RGB ImageNet-normalized float32 ring buffer (zero per-frame heap allocations!)
const framePlanes: [Float32Array, Float32Array, Float32Array] = [
  new Float32Array(3 * PLANE),
  new Float32Array(3 * PLANE),
  new Float32Array(3 * PLANE),
];
let frameCount = 0;
let ringHead = 0;
const stackedInput = new Float32Array(9 * PLANE);
const visited = new Uint8Array(PLANE);
const bfsQueue = new Int32Array(PLANE);
let lastNormX = -1;
let lastNormY = -1;
let lastDetTs = 0;
let prevSampleLuma: Uint8Array | null = null;
// Active court 3x3 homography + 4 corners + neighboring-court exclusion boxes
// so TrackNet STRICTLY ignores adjacent courts, canopies & fence lights!
let activeHomography: number[] | null = null;
let activeQuad: { fl: [number, number]; fr: [number, number]; nr: [number, number]; nl: [number, number] } | null = null;
let activeExcludeBoxes: Array<[number, number, number, number]> = [];
// Dead-ball / static-spot suppression grid (24x16 cells) so stationary spare balls sitting on the court
// (e.g. behind a net player) never steal tracking from the live rally ball!
const STATIC_COLS = 24;
const STATIC_ROWS = 16;
const staticGrid = new Float32Array(STATIC_COLS * STATIC_ROWS);
let lastStaticDecayMs = 0;

async function ensureModel(): Promise<void> {
  if (session) return;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    const t0 = performance.now();
    ort.env.wasm.wasmPaths = '/ort/';
    // Multi-threaded WASM requires SharedArrayBuffer (COOP/COEP headers), which breaks Firebase Auth popups.
    // Use 1 thread when crossOriginIsolated is false so WASM fallback never hangs!
    ort.env.wasm.numThreads = self.crossOriginIsolated
      ? Math.min(4, Math.max(1, (self.navigator?.hardwareConcurrency || 4) - 1))
      : 1;
    ort.env.wasm.proxy = false;

    // Fetch model bytes once (leverages browser HTTP / CacheStorage cache)
    const resp = await fetch(MODEL_URL, { cache: 'force-cache' });
    if (!resp.ok) {
      throw new Error(`Failed to fetch TrackNet model (${resp.status})`);
    }
    const modelBytes = new Uint8Array(await resp.arrayBuffer());

    // Try WebGPU first for Apple Silicon / modern mobile GPU speed, fall back cleanly to WASM SIMD
    const hasGpu = typeof (self.navigator as Navigator & { gpu?: unknown })?.gpu !== 'undefined';
    if (hasGpu) {
      try {
        session = await ort.InferenceSession.create(modelBytes, {
          executionProviders: ['webgpu'],
          graphOptimizationLevel: 'all',
        });
        activeBackend = 'webgpu';
      } catch (gpuErr) {
        console.warn('[TrackNet] WebGPU init failed, falling back to WASM:', gpuErr);
      }
    }

    if (!session) {
      session = await ort.InferenceSession.create(modelBytes, {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'all',
      });
      activeBackend = 'wasm';
    }

    // Warmup 1 pass so shader compilation doesn't skew first live frames
    const warmTensor = new ort.Tensor('float32', stackedInput, [1, 9, H, W]);
    const warmOut = await session.run({ input: warmTensor });
    warmOut.heatmaps?.dispose?.();
    warmTensor.dispose?.();

    const loadMs = Math.round(performance.now() - t0);
    self.postMessage({ type: 'ready', backend: activeBackend, loadMs });
  })();

  return initPromise;
}

function resetState(): void {
  frameCount = 0;
  ringHead = 0;
  lastNormX = -1;
  lastNormY = -1;
  lastDetTs = 0;
  prevSampleLuma = null;
  staticGrid.fill(0);
  lastStaticDecayMs = 0;
}

/**
 * 2-Tier Active Court 3D Volume Gate + Neighboring-Court Exclusion Boxes:
 * - Always accepts points projecting onto our court + immediate OUT surround.
 * - Rejects points inside neighboring-court exclusion boxes unless continuing an active close track.
 * - Tier 1 (always allowed for seeding): low/mid-height airspace (drops 0.03..0.12).
 * - Tier 2 (continuation ONLY): high lobs/serves (drops 0.15..0.32) ONLY when actively tracking a close ball!
 */
function isInActiveCourtVolume(nx01: number, ny01: number, nowMs: number): boolean {
  if (!activeHomography || !activeQuad) return true;
  const H = activeHomography;
  const project = (x: number, y: number): [number, number] | null => {
    const w = H[6] * x + H[7] * y + H[8];
    if (Math.abs(w) < 1e-6) return null;
    return [(H[0] * x + H[1] * y + H[2]) / w, (H[3] * x + H[4] * y + H[5]) / w];
  };

  const hasRecent = lastNormX >= 0 && nowMs - lastDetTs < 500;
  const contDist = hasRecent ? Math.hypot(nx01 * 1000 - lastNormX, ny01 * 1000 - lastNormY) : Infinity;

  // 1. Direct ground-plane check (our court + immediate OUT surround)
  const g = project(nx01, ny01);
  if (g && g[0] >= -14 && g[0] <= 114 && g[1] >= -16 && g[1] <= 116) {
    return true;
  }

  // 2. Neighboring-court exclusion boxes
  for (let i = 0; i < activeExcludeBoxes.length; i += 1) {
    const [x1, y1, x2, y2] = activeExcludeBoxes[i];
    if (nx01 >= x1 && nx01 <= x2 && ny01 >= y1 && ny01 <= y2) {
      if (!hasRecent || contDist > 210) return false;
    }
  }

  // 2b. Extended active-track OUT surround (strictly AFTER excludeBoxes so neighbor courts stay blocked)
  if (hasRecent && contDist <= 220 && g && g[0] >= -24 && g[0] <= 124 && g[1] >= -24 && g[1] <= 124) {
    return true;
  }

  const farTopY = Math.min(activeQuad.fl[1], activeQuad.fr[1]);

  // 3. Tier 1: low/mid-height flight directly above our court (allowed for seeding)
  if (ny01 >= farTopY - 0.18) {
    for (const drop of [0.03, 0.07, 0.11, 0.15]) {
      const gy = ny01 + drop;
      if (gy > 0.995) break;
      const p = project(nx01, gy);
      if (p && p[0] >= -4 && p[0] <= 104 && p[1] >= -4 && p[1] <= 104) {
        return true;
      }
    }
  }

  // 4. Tier 2: high-lob / serve-toss airspace (continuation ONLY)
  if (hasRecent && contDist <= 165 && ny01 >= farTopY - 0.34) {
    for (const drop of [0.15, 0.2, 0.26, 0.32]) {
      const gy = ny01 + drop;
      if (gy > 0.995) break;
      const p = project(nx01, gy);
      if (p && p[0] >= -6 && p[0] <= 106 && p[1] >= -6 && p[1] <= 106) {
        return true;
      }
    }
  }

  return false;
}

/**
 * Verifies the candidate TrackNet blob actually MOVED compared to the previous frame
 * (eliminates static white fence string lights, net poles, and stationary dead balls on court!).
 */
function hasLocalFrameMotion(
  curPlane: Float32Array,
  prevPlane: Float32Array,
  cx: number,
  cy: number,
  isFarHalf = false
): boolean {
  const x0 = Math.max(0, Math.round(cx) - 3);
  const x1 = Math.min(W - 1, Math.round(cx) + 3);
  const y0 = Math.max(0, Math.round(cy) - 3);
  const y1 = Math.min(H - 1, Math.round(cy) + 3);
  const pxThresh = isFarHalf ? 0.052 : 0.075;
  let maxDiff = 0;
  let strongPixels = 0;
  for (let y = y0; y <= y1; y += 1) {
    const rowOff = y * W;
    for (let x = x0; x <= x1; x += 1) {
      const i = rowOff + x;
      const dR = Math.abs(curPlane[i] - prevPlane[i]) * STD[0];
      const dG = Math.abs(curPlane[PLANE + i] - prevPlane[PLANE + i]) * STD[1];
      const dB = Math.abs(curPlane[2 * PLANE + i] - prevPlane[2 * PLANE + i]) * STD[2];
      const d = (dR + dG + dB) / 3;
      if (d > maxDiff) maxDiff = d;
      if (d > pxThresh) strongPixels += 1;
    }
  }
  return isFarHalf ? (maxDiff >= 0.062 && strongPixels >= 1) : (maxDiff >= 0.095 && strongPixels >= 2);
}

/**
 * Extracts the single tightest compact moving ball blob from WASB's 512x288 probability heatmap
 * (channel 2 = current frame t), strictly constrained to our active court's 3D volume.
 */
function extractBallFromScoremap(
  sm: ArrayLike<number>,
  nowMs: number,
  curPlane: Float32Array,
  prevPlane: Float32Array,
  chOff = 2 * PLANE
): { x: number; y: number; peak: number; area: number } | null {
  visited.fill(0);
  if (nowMs - lastStaticDecayMs > 600) {
    for (let i = 0; i < staticGrid.length; i += 1) {
      staticGrid[i] *= 0.84;
    }
    lastStaticDecayMs = nowMs;
  }

  const candidates: Array<{ cx: number; cy: number; peak: number; area: number; staticHeat: number }> = [];
  const THRESH = 0.45;

  for (let i = 0; i < PLANE; i += 1) {
    if (sm[chOff + i] < THRESH || visited[i]) continue;

    let qHead = 0;
    let qTail = 0;
    bfsQueue[qTail++] = i;
    visited[i] = 1;

    let sumW = 0;
    let sumX = 0;
    let sumY = 0;
    let peak = 0;
    let area = 0;
    let minX = W;
    let maxX = 0;
    let minY = H;
    let maxY = 0;

    while (qHead < qTail) {
      const idx = bfsQueue[qHead++];
      const val = sm[chOff + idx];
      const y = (idx / W) | 0;
      const x = idx - y * W;
      const w = Math.max(0.1, val);
      sumW += w;
      sumX += x * w;
      sumY += y * w;
      if (val > peak) peak = val;
      area += 1;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      if (x > 0 && !visited[idx - 1] && sm[chOff + idx - 1] >= THRESH) {
        visited[idx - 1] = 1;
        bfsQueue[qTail++] = idx - 1;
      }
      if (x < W - 1 && !visited[idx + 1] && sm[chOff + idx + 1] >= THRESH) {
        visited[idx + 1] = 1;
        bfsQueue[qTail++] = idx + 1;
      }
      if (y > 0 && !visited[idx - W] && sm[chOff + idx - W] >= THRESH) {
        visited[idx - W] = 1;
        bfsQueue[qTail++] = idx - W;
      }
      if (y < H - 1 && !visited[idx + W] && sm[chOff + idx + W] >= THRESH) {
        visited[idx + W] = 1;
        bfsQueue[qTail++] = idx + W;
      }
    }

    const spanX = maxX - minX + 1;
    const spanY = maxY - minY + 1;
    const meanY = sumW > 0 ? sumY / sumW : minY;
    const isFarHalf = meanY < H * 0.65;
    const minArea = isFarHalf ? 1 : 2;
    const minPeak = isFarHalf ? 0.56 : 0.62;
    // Compact circular Gaussian ball peak (rejects huge non-ball regions)
    if (area >= minArea && area <= 260 && spanX <= 30 && spanY <= 30 && peak >= minPeak && sumW > 0) {
      const cx = sumX / sumW;
      const cy = meanY;
      // Reject static fence lights / net poles (must have real local motion vs prev frame)
      // AND strictly reject balls playing on adjacent courts outside our calibrated court volume!
      if (
        isInActiveCourtVolume(cx / W, cy / H, nowMs) &&
        hasLocalFrameMotion(curPlane, prevPlane, cx, cy, isFarHalf)
      ) {
        const gCol = Math.min(STATIC_COLS - 1, Math.max(0, Math.floor((cx / W) * STATIC_COLS)));
        const gRow = Math.min(STATIC_ROWS - 1, Math.max(0, Math.floor((cy / H) * STATIC_ROWS)));
        const heat = staticGrid[gRow * STATIC_COLS + gCol];
        // Suppress persistent dead balls sitting stationary on court (e.g. spare ball behind net player)
        if (heat < 4.5) {
          candidates.push({
            cx,
            cy,
            peak,
            area,
            staticHeat: heat,
          });
        }
      }
    }
  }

  if (candidates.length === 0) return null;

  const hasRecent = lastNormX >= 0 && nowMs - lastDetTs < 520;
  let best = candidates[0];
  let bestScore = -1e9;
  for (const c of candidates) {
    const nx = (c.cx / W) * 1000;
    const ny = (c.cy / H) * 1000;
    let score = c.peak * 25 + Math.min(c.area, 48) * 0.5 - c.staticHeat * 14;
    if (hasRecent) {
      const dist = Math.hypot(nx - lastNormX, ny - lastNormY);
      if (dist < 180) score += (180 - dist) * 1.3;
      else score -= 40;
    }
    if (score > bestScore) {
      bestScore = score;
      best = c;
    }
  }

  const normX = Math.round((best.cx / W) * 1000);
  const normY = Math.round((best.cy / H) * 1000);
  // If detection barely moved from the previous detection, heat up its static cell
  // so stationary dead balls sitting on court get suppressed automatically after a couple frames!
  // Far-side rally balls move fewer pixels due to perspective foreshortening, so use a smaller threshold there.
  const staticMoveThresh = normY < 650 ? 5 : 14;
  if (hasRecent && Math.hypot(normX - lastNormX, normY - lastNormY) < staticMoveThresh) {
    const gCol = Math.min(STATIC_COLS - 1, Math.max(0, Math.floor((best.cx / W) * STATIC_COLS)));
    const gRow = Math.min(STATIC_ROWS - 1, Math.max(0, Math.floor((best.cy / H) * STATIC_ROWS)));
    staticGrid[gRow * STATIC_COLS + gCol] += 1.4;
  }
  lastNormX = normX;
  lastNormY = normY;
  lastDetTs = nowMs;

  return {
    x: normX,
    y: normY,
    peak: Math.min(255, Math.round(160 + best.peak * 95)),
    area: best.area,
  };
}

self.onmessage = async (ev: MessageEvent) => {
  const msg = ev.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'init') {
    try {
      await ensureModel();
    } catch (err) {
      self.postMessage({
        type: 'error',
        message: err instanceof Error ? err.message : String(err),
      });
    }
    return;
  }

  if (msg.type === 'reset') {
    resetState();
    return;
  }

  if (msg.type === 'court_roi') {
    activeHomography = Array.isArray(msg.homography) && msg.homography.length === 9 ? msg.homography : null;
    activeQuad = msg.quad || null;
    activeExcludeBoxes = Array.isArray(msg.excludeBoxes) ? msg.excludeBoxes : [];
    return;
  }

  if (msg.type === 'frame') {
    const seq: number = msg.seq;
    const nowMs: number = msg.nowMs || Date.now();
    const rgba = new Uint8ClampedArray(msg.rgbaBuffer as ArrayBuffer);

    try {
      if (!session) {
        await ensureModel();
      }
      if (!session) {
        self.postMessage({ type: 'result', seq, skipped: true, ball: null, inferMs: 0, backend: activeBackend });
        return;
      }

      const t0 = performance.now();

      // Quick stride-16 duplicate frame check so paused/duplicate frames skip GPU inference
      const sampleLen = Math.floor(PLANE / 16);
      if (!prevSampleLuma || prevSampleLuma.length !== sampleLen) {
        prevSampleLuma = new Uint8Array(sampleLen);
      }
      let diffSum = 0;
      for (let s = 0; s < sampleLen; s += 1) {
        const p = s * 16 * 4;
        const luma = (rgba[p] * 77 + rgba[p + 1] * 150 + rgba[p + 2] * 29) >> 8;
        if (frameCount > 0) {
          diffSum += Math.abs(luma - prevSampleLuma[s]);
        }
        prevSampleLuma[s] = luma;
      }
      if (frameCount >= 3 && diffSum < sampleLen * 0.12) {
        self.postMessage({
          type: 'result',
          seq,
          skipped: true,
          ball: null,
          inferMs: Number((performance.now() - t0).toFixed(2)),
          backend: activeBackend,
        });
        return;
      }

      // Pack RGBA -> ImageNet-normalized RGB CHW float32 (exact WASB-SBDT format)
      const dst = framePlanes[ringHead];
      const inv255 = 1 / 255;
      const gOff = PLANE;
      const bOff = 2 * PLANE;
      for (let i = 0; i < PLANE; i += 1) {
        const p = i * 4;
        dst[i] = (rgba[p] * inv255 - MEAN[0]) / STD[0]; // R
        dst[gOff + i] = (rgba[p + 1] * inv255 - MEAN[1]) / STD[1]; // G
        dst[bOff + i] = (rgba[p + 2] * inv255 - MEAN[2]) / STD[2]; // B
      }

      const curIdx = ringHead;
      const prevIdx = (ringHead + 2) % 3;
      const prev2Idx = (ringHead + 1) % 3;
      ringHead = (ringHead + 1) % 3;
      frameCount += 1;

      if (frameCount < 3) {
        self.postMessage({
          type: 'result',
          seq,
          skipped: false,
          ball: null,
          inferMs: Number((performance.now() - t0).toFixed(2)),
          backend: activeBackend,
        });
        return;
      }

      // Stack oldest -> newest [prev2, prev, cur] -> (1, 9, H, W)
      stackedInput.set(framePlanes[prev2Idx], 0);
      stackedInput.set(framePlanes[prevIdx], 3 * PLANE);
      stackedInput.set(framePlanes[curIdx], 6 * PLANE);

      const inputTensor = new ort.Tensor('float32', stackedInput, [1, 9, H, W]);
      const outputs = await session.run({ input: inputTensor });
      const hmTensor = outputs.heatmaps;
      const hmData = (await hmTensor.getData()) as Float32Array;
      const ball = extractBallFromScoremap(hmData, nowMs, framePlanes[curIdx], framePlanes[prevIdx], 2 * PLANE);
      hmTensor.dispose?.();
      inputTensor.dispose?.();

      const inferMs = Number((performance.now() - t0).toFixed(2));
      self.postMessage({
        type: 'result',
        seq,
        skipped: false,
        ball,
        inferMs,
        backend: activeBackend,
      });
    } catch (err) {
      self.postMessage({
        type: 'error',
        seq,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
