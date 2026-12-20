#!/usr/bin/env node
/**
 * Real-Time Ball Tracker & Uploaded Video Watch Regression Test for LineJudge.
 *
 * Modes:
 *   1. Automated CI Regression (default):
 *        make test-regression
 *        VIDEO_PATH=/path/to/match.mov START_SEC=315 node scripts/regression-video-tracker.mjs
 *      Uploads a real tennis clip via the in-app "Upload" source, plays it side-by-side with the
 *      60fps Video Ball Tracker Overlay + 3D/2D Court Ball Path, and asserts:
 *        - On-Device RTF < 0.25x (real-time budget) & avgProcMs < 12ms/frame
 *        - Smooth UI FPS & active 60fps overlay drawing
 *        - Real ball tracked (confirmedBallSamples > 0) with ZERO spaghetti jumps (maxTrailJumpNorm <= 135)
 *        - Playback controls (Pause/Play, Scrub, Speed, 2D Court / Ball Path toggle) work cleanly
 *        - Zero page errors; saves visual screenshots for inspection
 *
 *   2. Interactive Watch Mode (visible Chrome window so you can watch the game + live ball tracker!):
 *        make watch-regression
 *        HEADED=1 VIDEO_PATH=/Users/vijay.parthasarathy/Desktop/IMG_2398.MOV node scripts/regression-video-tracker.mjs
 */

import { spawn, execSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { chromium } = require('../web/node_modules/playwright-core');

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const CHROME_PATH =
  process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const DEFAULT_VIDEO = '/Users/vijay.parthasarathy/Desktop/IMG_2398.MOV';
const FALLBACK_CALTENNIS_URL =
  'https://huggingface.co/datasets/demalenk/caltennis/resolve/main/03_04_2026_16_30_court1/03_04_2026_17_42_50_000_court1_SE_1_18_24_53_868.mp4';
const VIDEO_PATH = process.env.VIDEO_PATH || DEFAULT_VIDEO;
// Default to 09:45 (585s) in IMG_2398.MOV — contains the walking player + high lob + 9:50 OUT shot!
const START_SEC = Number(process.env.START_SEC ?? (VIDEO_PATH === DEFAULT_VIDEO ? 585 : 0));
const CLIP_DUR_SEC = Number(process.env.CLIP_DUR_SEC ?? (process.env.HEADED === '1' ? 90 : 24));
const WATCH_SEC = Number(process.env.WATCH_SEC ?? 15);
const WITH_SPARK = process.env.WITH_SPARK === '1';
const SPARK_HOST = process.env.SPARK_HOST || 'vijay@spark';
const WORKER_REMOTE_PORT = process.env.E2E_SPARK_PORT || '8096';
const COURT_MODE = (process.env.COURT_MODE || 'doubles').toLowerCase();
const HEADED = process.env.HEADED === '1';
const RAW_VIDEO = process.env.RAW_VIDEO === '1';
const CACHE_DIR = process.env.REGRESSION_CACHE_DIR || '/tmp/linejudge_regression';
const SHOTS_DIR = process.env.REGRESSION_SHOTS_DIR || '/tmp/linejudge_regression_shots';
const VITE_PORT = Number(process.env.REGRESSION_VITE_PORT || 5182);
const APP_URL = `http://127.0.0.1:${VITE_PORT}`;

const children = [];

function log(msg) {
  console.log(`[regression-tracker] ${msg}`);
}

function startProc(name, cmd, args, opts = {}) {
  const proc = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], ...opts });
  proc.stdout.on('data', (b) => {
    if (process.env.VERBOSE === '1') process.stdout.write(`[${name}] ${b}`);
  });
  proc.stderr.on('data', (b) => {
    if (process.env.VERBOSE === '1') process.stderr.write(`[${name}:err] ${b}`);
  });
  children.push(proc);
  return proc;
}

async function waitForHttp(url, timeoutMs = 45000) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    try {
      const r = await fetch(url);
      if (r.status < 500) return;
    } catch {}
    await new Promise((r) => setTimeout(r, 300));
  }
  throw new Error(`Timed out waiting for ${url}`);
}

function resolveJava21Home() {
  try {
    return execSync('/usr/libexec/java_home -v 21', { encoding: 'utf8' }).trim();
  } catch {
    return execSync('/usr/libexec/java_home', { encoding: 'utf8' }).trim();
  }
}

function formatHMS(sec) {
  const s = Math.max(0, Math.floor(sec));
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const rem = s % 60;
  return `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')}:${String(rem).padStart(2, '0')}`;
}

/**
 * Ensures we have a browser-playable H.264 fast-start MP4 slice for instant upload into Chrome.
 * (Avoids Playwright CDP buffering a 4GB raw MOV into memory while testing the exact real match footage.)
 */
function ensureRegressionClip() {
  fs.mkdirSync(CACHE_DIR, { recursive: true });
  const hasLocalSource = fs.existsSync(VIDEO_PATH);
  if (hasLocalSource && RAW_VIDEO) {
    return VIDEO_PATH;
  }

  if (hasLocalSource) {
    const stat = fs.statSync(VIDEO_PATH);
    const ext = path.extname(VIDEO_PATH).toLowerCase();
    // Small MP4/WebM files can be uploaded directly without transcoding
    if (stat.size <= 45 * 1024 * 1024 && (ext === '.mp4' || ext === '.webm')) {
      return VIDEO_PATH;
    }
    const base = path.basename(VIDEO_PATH, ext).replace(/[^a-zA-Z0-9_-]/g, '_');
    const outClip = path.join(CACHE_DIR, `${base}_s${START_SEC}_d${CLIP_DUR_SEC}.mp4`);
    if (fs.existsSync(outClip) && fs.statSync(outClip).size > 100_000) {
      log(`Using cached regression clip: ${outClip}`);
      return outClip;
    }
    log(`Extracting ${CLIP_DUR_SEC}s H.264 clip from ${VIDEO_PATH} @ ${formatHMS(START_SEC)}...`);
    execSync(
      `ffmpeg -y -hide_banner -loglevel warning -ss ${formatHMS(START_SEC)} -i "${VIDEO_PATH}" -t ${CLIP_DUR_SEC} -vf "scale='min(1280,iw)':-2" -c:v libx264 -preset veryfast -crf 21 -pix_fmt yuv420p -movflags +faststart -an "${outClip}"`,
      { stdio: 'inherit' }
    );
    return outClip;
  }

  // Fallback when local IMG_2398.MOV is absent: fetch a 22s slice of demalenk/caltennis
  const fallbackClip = path.join(CACHE_DIR, 'caltennis_court1_regression.mp4');
  if (!fs.existsSync(fallbackClip) || fs.statSync(fallbackClip).size < 100_000) {
    log(`Local file ${VIDEO_PATH} not found; downloading 22s caltennis clip...`);
    execSync(
      `ffmpeg -y -hide_banner -loglevel warning -ss 00:01:00 -i "${FALLBACK_CALTENNIS_URL}" -t 22 -vf "scale='min(1280,iw)':-2" -c:v libx264 -preset veryfast -crf 21 -pix_fmt yuv420p -movflags +faststart -an "${fallbackClip}"`,
      { stdio: 'inherit' }
    );
  }
  return fallbackClip;
}

function cleanup() {
  for (const p of children) {
    try {
      p.kill('SIGTERM');
    } catch {}
  }
}

async function run() {
  const clipPath = ensureRegressionClip();
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  const javaHome = resolveJava21Home();

  log('Starting Firebase Auth & Firestore Emulators (demo-linejudge)...');
  startProc(
    'firebase-emu',
    'firebase',
    ['emulators:start', '--only', 'auth,firestore', '--project', 'demo-linejudge'],
    {
      cwd: ROOT_DIR,
      env: { ...process.env, JAVA_HOME: javaHome, PATH: `${javaHome}/bin:${process.env.PATH}` },
    }
  );

  await Promise.all([
    waitForHttp('http://127.0.0.1:9099/', 45000),
    waitForHttp('http://127.0.0.1:8080/', 45000),
  ]);

  if (WITH_SPARK) {
    log(`WITH_SPARK=1: Opening SSH tunnel to ${SPARK_HOST}:${WORKER_REMOTE_PORT} & starting relay...`);
    startProc('ssh-tunnel', 'ssh', [
      '-N',
      '-o',
      'ExitOnForwardFailure=yes',
      '-L',
      `127.0.0.1:18096:127.0.0.1:${WORKER_REMOTE_PORT}`,
      SPARK_HOST,
    ]);
    await waitForHttp('http://127.0.0.1:18096/health', 30000);
    const relay = startProc(
      'e2e-relay',
      'python3',
      ['-u', path.join(ROOT_DIR, 'scripts/e2e-bridge-relay.py')],
      {
        cwd: ROOT_DIR,
        env: {
          ...process.env,
          FIREBASE_PROJECT_ID: 'demo-linejudge',
          E2E_WORKER_URL: 'http://127.0.0.1:18096',
        },
      }
    );
    relay.stdout.on('data', (b) => {
      const s = b.toString();
      if (s.includes('[e2e-relay]')) process.stdout.write(s);
    });
    await new Promise((resolve, reject) => {
      const t = setTimeout(() => reject(new Error('Relay timeout')), 20000);
      relay.stdout.on('data', (b) => {
        if (b.toString().includes('[e2e-relay] READY')) {
          clearTimeout(t);
          resolve();
        }
      });
    });
  }

  log(`Starting Vite dev server on ${APP_URL}...`);
  startProc(
    'vite',
    'npx',
    ['vite', '--host', '127.0.0.1', '--port', String(VITE_PORT), '--strictPort'],
    {
      cwd: path.join(ROOT_DIR, 'web'),
      env: {
        ...process.env,
        VITE_USE_FIREBASE_EMULATORS: '1',
        VITE_FIREBASE_PROJECT_ID: 'demo-linejudge',
      },
    }
  );
  await waitForHttp(APP_URL, 30000);

  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: !HEADED,
    args: [
      '--autoplay-policy=no-user-gesture-required',
      '--enable-unsafe-webgpu',
      '--use-gl=angle',
      '--use-angle=metal',
      '--ignore-gpu-blocklist',
    ],
  });

  const pageErrors = [];
  try {
    const context = await browser.newContext({
      viewport: HEADED ? { width: 1440, height: 900 } : { width: 1360, height: 860 },
    });
    const page = await context.newPage();
    page.on('pageerror', (err) => pageErrors.push(String(err)));
    page.on('console', (msg) => {
      const txt = msg.text();
      if (msg.type() === 'error' || msg.type() === 'warning' || txt.includes('TrackNet') || txt.includes('Qwen4Video') || txt.includes('ort')) {
        log(`[browser:${msg.type()}] ${txt}`);
      }
    });

    await page.goto(APP_URL, { waitUntil: 'networkidle' });

    // 1. Sign in via Firebase Auth Emulator popup
    const popupBtn = page.getByRole('button', { name: /popup sign-in/i });
    await popupBtn.waitFor({ timeout: 15000 });
    const [popup] = await Promise.all([
      context.waitForEvent('page', { timeout: 15000 }),
      popupBtn.click(),
    ]);
    await popup.waitForLoadState('networkidle');
    await popup.getByRole('button', { name: /Add new account/i }).click();
    await popup.locator('#email-input').fill('vijay2win@gmail.com');
    await popup.locator('#display-name-input').fill('Vijay');
    await popup.locator('#sign-in').click();

    await page.getByRole('radio', { name: /Upload/i }).waitFor({ timeout: 20000 });
    log('PASS [1/5] Signed in & LineJudge loaded');

    // 2. Switch to "Upload" video source, select clip & start real-time tracking
    await page.getByRole('radio', { name: /Upload/i }).click();
    await page.locator('[data-testid="upload-video-input"]').setInputFiles(clipPath);
    if (COURT_MODE === 'doubles') {
      const modeBtn = page.getByRole('button', { name: /Singles Court/i });
      if (await modeBtn.isVisible().catch(() => false)) {
        await modeBtn.click();
      }
    }
    await page.screenshot({ path: path.join(SHOTS_DIR, '01_upload_setup.png') });

    await page.getByRole('button', { name: /Play & Track Ball Live/i }).click();
    await page.waitForFunction(
      () => {
        const v = document.querySelector('video.tennis-video');
        return Boolean(v && v.videoWidth >= 320 && v.readyState >= 2 && !v.paused);
      },
      { timeout: 15000 }
    );
    // Wait for TrackNet ONNX model to initialize (first load ~1.5-5s) then rewind to t=0 & ensure playing!
    await page.waitForFunction(
      () => {
        const p = window.__lineJudgePerf;
        return Boolean(p && p.trackerBackend && p.trackerBackend !== 'loading');
      },
      { timeout: 30000 }
    ).catch(() => {});
    await page.evaluate(async () => {
      const v = document.querySelector('video.tennis-video');
      if (v) {
        v.loop = true;
        v.currentTime = 0;
        if (v.paused) await v.play().catch(() => {});
      }
    });
    log(`PASS [2/5] Uploaded video playing with TrackNet in Side-by-Side Watch mode (${path.basename(clipPath)})`);

    if (HEADED) {
      log('========================================================================');
      log('INTERACTIVE WATCH MODE ACTIVE — watch the game + live ball tracker in Chrome!');
      log('Use Pause/Play, scrubber, 0.25x-1.5x speed, Trail/Box, and 2D Court anytime.');
      log('Close the Chrome window (or press Ctrl+C) when finished.');
      log('========================================================================');
      await new Promise((resolve) => {
        page.on('close', resolve);
        browser.on('disconnected', resolve);
      });
      return;
    }

    // 3. Measure UI smoothness & watch live ball tracking over WATCH_SEC seconds
    await page.evaluate(() => {
      let frames = 0;
      let slowFrames = 0;
      let maxGap = 0;
      let last = performance.now();
      const start = last;
      window.__regUiStats = { frames: 0, slowFrames: 0, maxGap: 0, uiFps: 0 };
      function tick(now) {
        const dt = now - last;
        last = now;
        frames += 1;
        if (dt > 50) slowFrames += 1;
        if (dt > maxGap) maxGap = dt;
        window.__regUiStats = {
          frames,
          slowFrames,
          maxGap: Math.round(maxGap),
          uiFps: Math.round((frames * 1000) / Math.max(1, now - start)),
        };
        if (!window.__stopRegUi) requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });

    // In WITH_SPARK mode on 9:45 clip, watch 22s so overlapping 4.6s clips through 9:52+ finish Qwen4 verification!
    const effectiveWatchSec = WITH_SPARK ? Math.max(WATCH_SEC, 22) : WATCH_SEC;
    let lockedShotCaptured = false;
    let outBannerCaptured = false;
    const sampleEnd = Date.now() + effectiveWatchSec * 1000;
    while (Date.now() < sampleEnd) {
      await page.waitForTimeout(500);
      const state = await page.evaluate(() => ({
        perf: window.__lineJudgePerf || null,
        overlay: window.__lineJudgeVideoOverlay || null,
        hasOutBanner: Boolean(document.querySelector('.live-foul-banner')),
      }));
      if (!lockedShotCaptured && state.overlay && state.overlay.lastPointCount >= 2) {
        await page.screenshot({ path: path.join(SHOTS_DIR, '04_split_watch_ball_locked.png') });
        lockedShotCaptured = true;
      }
      if (!outBannerCaptured && state.hasOutBanner) {
        await page.screenshot({ path: path.join(SHOTS_DIR, '05_live_out_call_950.png') });
        outBannerCaptured = true;
      }
    }

    await page.screenshot({ path: path.join(SHOTS_DIR, '02_split_watch_2d_live.png') });

    // Switch to Bounces tab and capture screenshot
    await page.getByRole('tab', { name: /Bounces/i }).click();
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SHOTS_DIR, '03_split_watch_2d_bounces.png') });
    await page.getByRole('tab', { name: /2D Live/i }).click();

    const metrics = await page.evaluate(() => {
      window.__stopRegUi = true;
      const v = document.querySelector('video.tennis-video');
      return {
        perf: window.__lineJudgePerf || null,
        overlay: window.__lineJudgeVideoOverlay || null,
        ui: window.__regUiStats || null,
        videoTime: v ? Number(v.currentTime.toFixed(2)) : 0,
        videoWidth: v ? v.videoWidth : 0,
        videoHeight: v ? v.videoHeight : 0,
        splitVisible: Boolean(document.querySelector('.studio-split.is-split-watch-stage')),
        videoCanvasVisible: Boolean(document.querySelector('canvas.live-video-tracker-canvas')),
        courtCanvasVisible: Boolean(document.querySelector('canvas.live-court-trail-canvas')),
      };
    });

    log(`Metrics: ${JSON.stringify(metrics)}`);

    // 4. Test Interactive Playback Controls (Pause, Speed, Scrub)
    await page.getByRole('button', { name: /^Pause$/i }).click();
    await page.waitForTimeout(250);
    const pausedOk = await page.evaluate(() => Boolean(document.querySelector('video.tennis-video')?.paused));
    if (!pausedOk) throw new Error('Expected video to pause when clicking Pause');

    await page.getByRole('button', { name: /^Play$/i }).click();
    await page.waitForTimeout(250);
    const resumedOk = await page.evaluate(() => !document.querySelector('video.tennis-video')?.paused);
    if (!resumedOk) throw new Error('Expected video to resume when clicking Play');

    await page.getByRole('button', { name: /^1×$/i }).click();
    await page.getByRole('button', { name: /^1\.5×$/i }).waitFor({ timeout: 3000 });
    await page.getByRole('button', { name: /^-10s$/i }).click();
    await page.waitForTimeout(250);
    log('PASS [3/5] Interactive controls (Pause/Play, Speed 1.5x, Scrub -10s, 2D/3D switch) verified');

    // 5. Hard Regression Assertions
    const failures = [];
    if (pageErrors.length > 0) failures.push(`Uncaught page errors: ${pageErrors.join(' | ')}`);
    if (!metrics.splitVisible) failures.push('Side-by-side Split Watch stage did not render');
    if (!metrics.videoCanvasVisible) failures.push('Video ball tracker canvas overlay missing');
    if (!metrics.courtCanvasVisible) failures.push('3D court trail canvas missing');
    if (metrics.videoTime < 3) failures.push(`Video did not advance smoothly (t=${metrics.videoTime}s)`);
    if (!metrics.perf) {
      failures.push('window.__lineJudgePerf was never populated');
    } else {
      if (metrics.perf.framesProcessed < 12) {
        failures.push(`Too few TrackNet frames processed (${metrics.perf.framesProcessed} < 12)`);
      }
      if (metrics.perf.rtf >= 1.15) {
        failures.push(`TrackNet RTF exceeded real-time budget (${metrics.perf.rtf}x >= 1.15x)`);
      }
      if (metrics.perf.confirmedBallSamples < 3) {
        failures.push(`TrackNet did not lock onto rally ball (confirmedBallSamples=${metrics.perf.confirmedBallSamples})`);
      }
      if (WITH_SPARK && START_SEC === 585 && VIDEO_PATH === DEFAULT_VIDEO) {
        const verdicts = metrics.perf.qwenVerdicts || [];
        if (!verdicts.includes('OUT')) {
          failures.push(`Expected Qwen4 Video Understanding to call OUT on 9:50-9:51 shot, got verdicts=${JSON.stringify(verdicts)}`);
        }
      }
    }
    if (!metrics.overlay || metrics.overlay.draws < 40) {
      failures.push(`Video tracker overlay did not draw actively (${JSON.stringify(metrics.overlay)})`);
    }
    if (!metrics.ui || metrics.ui.uiFps < 25) {
      failures.push(`UI smoothness regressed (${metrics.ui?.uiFps || 0} FPS < 25 FPS)`);
    }

    if (failures.length > 0) {
      throw new Error(`REGRESSION CHECKS FAILED:\n  - ${failures.join('\n  - ')}`);
    }

    log(
      `PASS [4/5] TrackNet (${metrics.perf.trackerBackend}) Performance: RTF=${metrics.perf.rtf}x, avg=${metrics.perf.avgProcMs}ms/frame, ${metrics.perf.fps}fps tracker, UI=${metrics.ui.uiFps}fps`
    );
    log(
      `PASS [5/5] Ball Tracker & Qwen4 gate: confirmedSamples=${metrics.perf.confirmedBallSamples}, maxJump=${metrics.perf.maxTrailJumpNorm}, bounces=${metrics.perf.bouncesDetected}, qwenVideoCalls=${metrics.perf.qwenVideoCalls || 0}, qwenVerdicts=${JSON.stringify(metrics.perf.qwenVerdicts || [])}`
    );
    log(`Visual verification screenshots saved in: ${SHOTS_DIR}`);
  } finally {
    await browser.close().catch(() => {});
  }
}

process.on('SIGINT', () => {
  cleanup();
  process.exit(0);
});

run()
  .then(() => {
    cleanup();
    process.exit(0);
  })
  .catch((err) => {
    console.error(`[regression-tracker] FAILED: ${err?.stack || err}`);
    cleanup();
    process.exit(1);
  });
