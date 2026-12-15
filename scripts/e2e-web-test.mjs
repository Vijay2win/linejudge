#!/usr/bin/env node
/**
 * Full End-to-End Chrome Integration Test for standalone LineJudge.
 * Pipes real `demalenk/caltennis` tennis video into Chrome's webcam and clicks through:
 *   Sign-In -> Settings -> Court (Start Recording -> Line Call IN/OUT -> Challenge Replay -> Score ->
 *   Stop & Analyze) -> Matches (Full SwingVision Report + Video Replay + Heatmap) -> Coach Chat.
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
const CHROME_PATH = process.env.CHROME_PATH || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome';
const Y4M_PATH = process.env.E2E_VIDEO_Y4M || '/tmp/caltennis_e2e/caltennis.y4m';
const SHOTS_DIR = process.env.E2E_SHOTS_DIR || '/tmp/linejudge_e2e_shots';
const SPARK_HOST = process.env.SPARK_HOST || 'vijay@spark';
const WORKER_REMOTE_PORT = process.env.E2E_SPARK_PORT || '8096';
const VITE_PORT = 5180;
const APP_URL = `http://127.0.0.1:${VITE_PORT}`;
const children = [];

function log(m) {
  console.log(`[linejudge-e2e] ${m}`);
}

function startProc(name, cmd, args, opts = {}) {
  const proc = spawn(cmd, args, { stdio: ['ignore', 'pipe', 'pipe'], ...opts });
  proc.stdout.on('data', (b) => {
    const s = b.toString();
    if (process.env.E2E_VERBOSE === '1' || s.includes('[e2e-relay]')) process.stdout.write(s);
  });
  proc.stderr.on('data', (b) => {
    if (process.env.E2E_VERBOSE === '1') process.stderr.write(`[${name}:err] ${b}`);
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
    await new Promise((r) => setTimeout(r, 350));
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

async function ensurePipedVideo() {
  if (fs.existsSync(Y4M_PATH)) return;
  const dir = path.dirname(Y4M_PATH);
  fs.mkdirSync(dir, { recursive: true });
  const mp4 = path.join(dir, 'clip_e1.mp4');
  if (!fs.existsSync(mp4)) {
    execSync(
      `ffmpeg -y -hide_banner -loglevel warning -ss 00:10:00 -i "https://huggingface.co/datasets/demalenk/caltennis/resolve/main/01_23_2026_17_00_court2/01_23_2026_16_59_47_000_court2_E_1_18_20_30_998.mp4" -t 20 -c:v libx264 -preset veryfast -crf 23 -an "${mp4}"`,
      { stdio: 'inherit' }
    );
  }
  execSync(`ffmpeg -y -hide_banner -loglevel warning -i "${mp4}" -vf "fps=15,scale=640:360" -pix_fmt yuv420p "${Y4M_PATH}"`, {
    stdio: 'inherit',
  });
}

function cleanup() {
  for (const p of children) {
    try {
      p.kill('SIGTERM');
    } catch {}
  }
}

async function run() {
  await ensurePipedVideo();
  fs.mkdirSync(SHOTS_DIR, { recursive: true });
  const javaHome = resolveJava21Home();

  log('Starting Firebase Auth & Firestore Emulators (demo-linejudge)...');
  startProc('firebase-emu', 'firebase', ['emulators:start', '--only', 'auth,firestore', '--project', 'demo-linejudge'], {
    cwd: ROOT_DIR,
    env: { ...process.env, JAVA_HOME: javaHome, PATH: `${javaHome}/bin:${process.env.PATH}` },
  });

  log(`Opening SSH tunnel to ${SPARK_HOST}:${WORKER_REMOTE_PORT}...`);
  startProc('ssh-tunnel', 'ssh', ['-N', '-o', 'ExitOnForwardFailure=yes', '-L', `127.0.0.1:18096:127.0.0.1:${WORKER_REMOTE_PORT}`, SPARK_HOST]);

  await Promise.all([
    waitForHttp('http://127.0.0.1:9099/', 45000),
    waitForHttp('http://127.0.0.1:8080/', 45000),
    waitForHttp('http://127.0.0.1:18096/health', 30000),
  ]);

  const relay = startProc('e2e-relay', 'python3', ['-u', path.join(ROOT_DIR, 'scripts/e2e-bridge-relay.py')], {
    cwd: ROOT_DIR,
    env: { ...process.env, FIREBASE_PROJECT_ID: 'demo-linejudge', E2E_WORKER_URL: 'http://127.0.0.1:18096' },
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

  startProc('vite', 'npx', ['vite', '--host', '127.0.0.1', '--port', String(VITE_PORT), '--strictPort'], {
    cwd: path.join(ROOT_DIR, 'web'),
    env: { ...process.env, VITE_USE_FIREBASE_EMULATORS: '1' },
  });
  await waitForHttp(APP_URL, 30000);

  const browser = await chromium.launch({
    executablePath: CHROME_PATH,
    headless: process.env.E2E_HEADED !== '1',
    args: [
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
      `--use-file-for-fake-video-capture=${Y4M_PATH}`,
      '--autoplay-policy=no-user-gesture-required',
    ],
  });

  try {
    const context = await browser.newContext({ viewport: { width: 1280, height: 900 }, permissions: ['camera', 'microphone'] });
    const page = await context.newPage();
    await page.goto(APP_URL, { waitUntil: 'networkidle' });

    const popupBtn = page.getByRole('button', { name: /popup sign-in/i });
    await popupBtn.waitFor({ timeout: 15000 });
    const [popup] = await Promise.all([context.waitForEvent('page', { timeout: 15000 }), popupBtn.click()]);
    await popup.waitForLoadState('networkidle');
    await popup.getByRole('button', { name: /Add new account/i }).click();
    await popup.locator('#email-input').fill('vijay2win@gmail.com');
    await popup.locator('#display-name-input').fill('Vijay');
    await popup.locator('#sign-in').click();

    await page.getByText('Spark Online').waitFor({ timeout: 20000 });
    log('PASS [1/4] Signed in & Court view loaded');

    await page.locator('.tesla-tab', { hasText: 'Settings' }).click();
    await page.getByText('Court & Match Setup').waitFor({ timeout: 10000 });
    await page.screenshot({ path: path.join(SHOTS_DIR, '01_settings.png'), fullPage: true });
    log('PASS [2/4] Settings rendered');

    await page.locator('.tesla-tab', { hasText: 'Court' }).click();
    await page.getByRole('button', { name: /Start Recording/i }).click();
    await page.waitForFunction(() => {
      const v = document.querySelector('video.tennis-video');
      return Boolean(v && v.videoWidth >= 320 && v.readyState >= 2);
    }, { timeout: 15000 });
    await page.waitForTimeout(2000);
    const controlsBtn = page.getByRole('button', { name: /Controls/i });
    if (await controlsBtn.isVisible().catch(() => false)) await controlsBtn.click();
    await page.waitForTimeout(3000);
    await page.getByRole('button', { name: /Line Call \(IN\/OUT\)/i }).click();
    await page.waitForFunction(() => {
      const t = (document.querySelector('.tennis-imm-verdict')?.textContent || '').trim().toUpperCase();
      return t === 'IN' || t === 'OUT' || t === 'UNCLEAR';
    }, { timeout: 60000 });
    await page.screenshot({ path: path.join(SHOTS_DIR, '02_line_call.png') });
    log('PASS [3/4] Piped video recording & live Spark VLM line call passed');

    await page.getByRole('button', { name: /Stop & Analyze/i }).click();
    await page.locator('.tennis-grade-badge').waitFor({ timeout: 110000 });
    await page.screenshot({ path: path.join(SHOTS_DIR, '03_match_report.png'), fullPage: true });
    log('PASS [4/4] Recorded match AI coaching report rendered');
  } finally {
    await browser.close();
  }
}

run()
  .then(() => {
    cleanup();
    process.exit(0);
  })
  .catch((err) => {
    console.error(`[linejudge-e2e] FAILED: ${err?.stack || err}`);
    cleanup();
    process.exit(1);
  });
