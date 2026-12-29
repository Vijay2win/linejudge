#!/usr/bin/env node
/**
 * Trains the lightweight browser-native 3-class in-rally outcome classifier
 * (`rally_out` | `rally_net` | `winner`) on human-verified rallies in
 * `eval/annotations.json` + cached TrackNet detections using Leave-One-Out CV
 * and class-balanced L2-regularized multinomial logistic regression, then
 * writes the compact 11-feature weights into `web/src/rallyOutcomeModel.ts`.
 *
 * Uses the exact same `RallyFeatureCollector` from `web/src/rallyOutcomeModel.ts`
 * so training and runtime features are 100% identical by construction.
 *
 * Usage:
 *   node scripts/train-rally-classifier.mjs
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';
import { generateSyntheticRallyExamples } from './synth-tennis-data.mjs';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const ANNOTATIONS_PATH = path.join(REPO_ROOT, 'eval', 'annotations.json');
const MODEL_TS_PATH = path.join(REPO_ROOT, 'web', 'src', 'rallyOutcomeModel.ts');
const WASB_EVAL_CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/wasb/wasb_eval_56_cache.json';
const FULL_CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/full_video_tracknet_cache.json';
const EVAL_CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/tracknet_eval_cache.json';

const CLASSES = ['rally_out', 'rally_net', 'winner'];
const REG_GRID = [0.3, 0.6, 1.0, 1.5];
const SYNTH_WEIGHT_GRID = [0.0, 0.05, 0.12, 0.25];

function mapGtClass(outcome) {
  if (outcome === 'rally_out_long' || outcome === 'rally_out_wide') return 'rally_out';
  if (outcome === 'rally_net') return 'rally_net';
  if (outcome === 'winner' || outcome === 'double_bounce') return 'winner';
  return null;
}

function buildBundle() {
  const esbuild = require(path.join(REPO_ROOT, 'web', 'node_modules', 'esbuild'));
  const bundlePath = path.join('/tmp', `lj_train_bundle_${process.pid}.mjs`);
  esbuild.buildSync({
    stdin: {
      contents: `
        export * from './onDeviceJudge.ts';
        export * from './matchTurnTracker.ts';
        export * from './rallyOutcomeModel.ts';
        export * as physics from './physics.ts';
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

function fitSoftmaxBalanced(train, D, K, reg) {
  const mean = Array(D).fill(0);
  const std = Array(D).fill(1);
  for (let j = 0; j < D; j += 1) {
    mean[j] = train.reduce((s, ex) => s + ex.feats[j], 0) / Math.max(1, train.length);
    const variance =
      train.reduce((s, ex) => s + (ex.feats[j] - mean[j]) ** 2, 0) / Math.max(1, train.length);
    std[j] = Math.sqrt(variance) || 1;
  }
  const classCounts = Array(K).fill(0);
  let wSum = 0;
  for (const ex of train) {
    const sw = ex.sampleWeight ?? 1;
    classCounts[ex.y] += sw;
    wSum += sw;
  }

  const norm = (f) => f.map((v, j) => (v - mean[j]) / std[j]);
  const weights = Array.from({ length: K }, () => Array(D).fill(0));
  const bias = Array(K).fill(0);
  const lr = 0.08;
  const epochs = 250;

  for (let ep = 0; ep < epochs; ep += 1) {
    const gW = Array.from({ length: K }, () => Array(D).fill(0));
    const gB = Array(K).fill(0);
    for (const ex of train) {
      const sw = ex.sampleWeight ?? 1;
      const cw = sw * (wSum / (K * (classCounts[ex.y] || 1)));
      const x = norm(ex.feats);
      const logits = weights.map((w, k) => bias[k] + w.reduce((s, wj, j) => s + wj * x[j], 0));
      const mx = Math.max(...logits);
      const exps = logits.map((l) => Math.exp(l - mx));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      for (let k = 0; k < K; k += 1) {
        const err = cw * (exps[k] / sum - (k === ex.y ? 1 : 0));
        gB[k] += err / wSum;
        for (let j = 0; j < D; j += 1) {
          gW[k][j] += (err * x[j]) / wSum;
        }
      }
    }
    for (let k = 0; k < K; k += 1) {
      bias[k] -= lr * gB[k];
      for (let j = 0; j < D; j += 1) {
        weights[k][j] -= lr * (gW[k][j] + reg * weights[k][j]);
      }
    }
  }
  return { mean, std, weights, bias };
}

function predictOne(model, feats) {
  const x = feats.map((v, j) => (v - model.mean[j]) / (model.std[j] || 1));
  const logits = model.weights.map((w, k) => model.bias[k] + w.reduce((s, wj, j) => s + wj * x[j], 0));
  return logits.indexOf(Math.max(...logits));
}

function round6(n) {
  return Number(n.toFixed(6));
}

async function main() {
  const bundlePath = buildBundle();
  try {
    const {
      OnDeviceLineJudge,
      MatchTurnTracker,
      isPointInActiveCourtVolume,
      projectFrameToCourt,
      RallyFeatureCollector,
      RALLY_FEATURE_NAMES,
      physics,
    } = await import(`file://${bundlePath}`);

    const ann = JSON.parse(fs.readFileSync(ANNOTATIONS_PATH, 'utf8'));
    const useWasbCache = fs.existsSync(WASB_EVAL_CACHE_PATH);
    const wasbCache = useWasbCache ? JSON.parse(fs.readFileSync(WASB_EVAL_CACHE_PATH, 'utf8')) : {};
    const fullCache = !useWasbCache && fs.existsSync(FULL_CACHE_PATH)
      ? JSON.parse(fs.readFileSync(FULL_CACHE_PATH, 'utf8'))
      : {};
    const evalCache = fs.existsSync(EVAL_CACHE_PATH)
      ? JSON.parse(fs.readFileSync(EVAL_CACHE_PATH, 'utf8'))
      : {};
    const calib =
      Object.values(wasbCache).find((e) => e && e.calib && e.calib.quad)?.calib ||
      Object.values(evalCache).find((e) => e && e.calib && e.calib.quad)?.calib;
    if (!calib) throw new Error('No court calibration found in cache');
    console.log(`Using ${useWasbCache ? 'WASB 512x288 cache' : 'legacy TrackNetV2 cache'} for training`);

    const frameByTenths = new Map();
    if (!useWasbCache) {
      for (const chunk of Object.values(fullCache)) {
        for (const fr of chunk.frames) {
          const t = Math.round((chunk.cs + fr.fi * 0.1) * 10);
          if (!frameByTenths.has(t) || fr.blobs.length > frameByTenths.get(t).length) {
            frameByTenths.set(t, fr.blobs);
          }
        }
      }
    }

    const isDraft = (r) => r.source === 'auto_draft' && !r.verified;
    const verified = ann.rallies
      .filter((r) => !isDraft(r))
      .sort((a, b) => a.start_sec - b.start_sec);

    const dataset = [];
    for (const r of verified) {
      const label = mapGtClass(r.outcome);
      if (!label) continue;
      const videoBase = path.basename(r.video_file || 'tennis_1798131074116.mp4');
      const rKey = `${videoBase}|${r.id}|${r.start_sec}|${r.end_sec}`;
      const wasbEntry = useWasbCache ? wasbCache[rKey] : null;
      const activeCalib = wasbEntry?.calib || calib;

      const judge = new OnDeviceLineJudge();
      const cal = judge.setManualQuad(activeCalib.quad);
      cal.excludeBoxes = activeCalib.excludeBoxes || [];
      const tracker = new MatchTurnTracker(
        r.server_side === 'far' ? 'far' : 'near',
        r.court_mode === 'singles' ? 'singles' : 'doubles'
      );
      const collector = new RallyFeatureCollector();
      const winStart = wasbEntry ? wasbEntry.winStart : Math.max(0, r.start_sec - 1.0);
      const winEnd = wasbEntry ? wasbEntry.winStart + (wasbEntry.frames.length - 1) * 0.1 : r.end_sec + 1.2;
      const baseWall = 10000;
      const t0 = Math.round(winStart * 10);
      const t1 = Math.round(winEnd * 10);
      const startWall = baseWall + Math.round((r.start_sec - winStart) * 1000);
      const endWall = baseWall + Math.round((r.end_sec - winStart) * 1000);
      collector.reset(startWall);

      let lastNX = -1;
      let lastNY = -1;
      let lastTs = -1;
      const feedEvents = (evs) => {
        for (const e of evs || []) collector.onEngineEvent(e);
      };

      for (let tt = t0; tt <= t1; tt += 1) {
        const wallNow = baseWall + (tt - t0) * 100;
        const vSec = tt / 10;
        const blobs = wasbEntry
          ? (wasbEntry.frames[tt - t0]?.blobs || [])
          : (frameByTenths.get(tt) || []);
        const hasActive = lastNX >= 0 && wallNow - lastTs < 500;
        let best = null;
        for (const b of blobs) {
          const minPk = b.cy < 0.65 ? 0.56 : 0.62;
          if (b.pk < minPk) continue;
          if (
            isPointInActiveCourtVolume(
              b.cx,
              b.cy,
              cal,
              hasActive ? { hasActiveTrack: true, prevNormX: lastNX, prevNormY: lastNY } : undefined
            )
          ) {
            if (!best || b.pk > best.pk) {
              best = {
                x: Math.round(b.cx * 1000),
                y: Math.round(b.cy * 1000),
                peak: Math.min(255, Math.round(160 + b.pk * 22)),
                area: b.area,
              };
            }
          }
        }
        if (best) {
          lastNX = best.x;
          lastNY = best.y;
          lastTs = wallNow;
        }
        const turnNow = tracker.getState();
        const res = judge.ingestNeuralDetection(best, 10, null, {
          courtMode: r.court_mode === 'singles' ? 'singles' : 'doubles',
          startedAtMs: baseWall - Math.round(winStart * 1000),
          nowMs: wallNow,
          videoSec: vSec,
          turnPhase: turnNow.phase,
          serverSide: turnNow.serverSide,
          serveBox: turnNow.serveBox,
        });
        if (res.serveLaunch) {
          tracker.onServeLaunch(res.serveLaunch.side, res.serveLaunch.u, res.serveLaunch.ts);
          feedEvents(tracker.lastEvents);
        }
        if (res.racketHit) {
          collector.onRacketHit(res.racketHit.ts);
          tracker.onRacketHit(res.racketHit.u, res.racketHit.v, res.racketHit.ts);
          feedEvents(tracker.lastEvents);
        }
        if (res.ball) {
          const rawG = projectFrameToCourt(res.ball.x / 1000, res.ball.y / 1000, cal);
          collector.onBall(rawG.u, rawG.v, wallNow);
          tracker.onBallSample(res.ball.u, res.ball.v, wallNow, {
            zM: res.ball.heightM,
            calibrationLocked: true,
          });
          feedEvents(tracker.lastEvents);
        }
        if (res.bounceEvent) {
          const ev = res.bounceEvent;
          if (ev.is_net || ev.court_side === 'net') {
            collector.onNet(wallNow);
            tracker.onNetContact(ev.verdict === 'LET', wallNow);
            feedEvents(tracker.lastEvents);
          } else {
            collector.onBounce(ev.court_xy[0], ev.court_xy[1], ev.call_label || 'IN', wallNow);
            const { events } = tracker.onClassifiedBounce(ev.court_xy[0], ev.court_xy[1], wallNow);
            feedEvents(events);
          }
        }
      }

      const feats = collector.extractFeatures(endWall, r.end_sec - r.start_sec);
      dataset.push({ id: r.id, label, y: CLASSES.indexOf(label), feats });
    }

    const synthRaw = generateSyntheticRallyExamples({ RallyFeatureCollector, physics, countPerClass: 140 });
    console.log(`Synthetic (train-only): ${synthRaw.length} episodes (140/class via 3D physics)`);

    const D = RALLY_FEATURE_NAMES.length;
    const K = CLASSES.length;
    let bestReg = REG_GRID[0];
    let bestSynthW = 0.0;
    let bestAcc = -1;
    let bestMacroRec = -1;
    let bestCm = null;
    let bestCorrect = 0;

    console.log(`\nTraining 3-class in-rally outcome classifier on ${dataset.length} REAL verified rallies (${D} features, real-only LOOCV)...`);
    for (const synthW of SYNTH_WEIGHT_GRID) {
      const synthWeighted = synthW > 0 ? synthRaw.map((sx) => ({ ...sx, sampleWeight: synthW })) : [];
      for (const reg of REG_GRID) {
        let correct = 0;
        const cm = Array.from({ length: K }, () => Array(K).fill(0));
        for (let i = 0; i < dataset.length; i += 1) {
          const test = dataset[i];
          const train = [...dataset.filter((_, idx) => idx !== i), ...synthWeighted];
          const model = fitSoftmaxBalanced(train, D, K, reg);
          const pred = predictOne(model, test.feats);
          if (pred === test.y) correct += 1;
          cm[test.y][pred] += 1;
        }
        const acc = correct / dataset.length;
        const macroRec = CLASSES.reduce((s, _, k) => {
          const tot = cm[k].reduce((a, b) => a + b, 0) || 1;
          return s + cm[k][k] / tot;
        }, 0) / K;
        console.log(`  synthW=${synthW.toFixed(2)} reg=${reg.toFixed(2)} -> LOOCV: ${correct}/${dataset.length} (${(acc * 100).toFixed(1)}%) | macroRec=${(macroRec * 100).toFixed(1)}%`);
        if (acc > bestAcc || (acc === bestAcc && macroRec > bestMacroRec)) {
          bestAcc = acc;
          bestMacroRec = macroRec;
          bestReg = reg;
          bestSynthW = synthW;
          bestCorrect = correct;
          bestCm = cm;
        }
      }
    }

    console.log(`\nBest synthW=${bestSynthW.toFixed(2)} reg=${bestReg.toFixed(2)}: ${bestCorrect}/${dataset.length} (${(bestAcc * 100).toFixed(1)}%) macroRec=${(bestMacroRec * 100).toFixed(1)}%`);
    console.log('Confusion matrix (rows=GT, cols=Pred):', CLASSES);
    CLASSES.forEach((cls, i) => {
      const row = bestCm[i];
      const tot = row.reduce((a, b) => a + b, 0) || 1;
      console.log(`  ${cls.padEnd(12)} ${JSON.stringify(row).padEnd(14)} recall=${((row[i] / tot) * 100).toFixed(0)}%`);
    });

    const finalTrain = bestSynthW > 0
      ? [...dataset, ...synthRaw.map((sx) => ({ ...sx, sampleWeight: bestSynthW }))]
      : dataset;
    const finalModel = fitSoftmaxBalanced(finalTrain, D, K, bestReg);
    const src = fs.readFileSync(MODEL_TS_PATH, 'utf8');
    const block = [
      '// BEGIN_TRAINED_MODEL_WEIGHTS',
      'export const RALLY_OUTCOME_MODEL = {',
      '  version: 2,',
      `  trainedOnCount: ${dataset.length},`,
      `  cvAccuracy: ${Number(bestAcc.toFixed(4))},`,
      `  regularization: ${bestReg},`,
      '  classes: RALLY_OUTCOME_CLASSES,',
      '  featureNames: RALLY_FEATURE_NAMES,',
      `  mean: ${JSON.stringify(finalModel.mean.map(round6))},`,
      `  std: ${JSON.stringify(finalModel.std.map(round6))},`,
      `  weights: ${JSON.stringify(finalModel.weights.map((row) => row.map(round6)))},`,
      `  bias: ${JSON.stringify(finalModel.bias.map(round6))},`,
      '};',
      '// END_TRAINED_MODEL_WEIGHTS',
    ].join('\n');

    const updated = src.replace(
      /\/\/ BEGIN_TRAINED_MODEL_WEIGHTS[\s\S]*?\/\/ END_TRAINED_MODEL_WEIGHTS/,
      block
    );
    if (updated === src) {
      throw new Error('Could not find BEGIN/END_TRAINED_MODEL_WEIGHTS markers in rallyOutcomeModel.ts');
    }
    fs.writeFileSync(MODEL_TS_PATH, updated, 'utf8');
    console.log(`\nWrote trained weights to ${MODEL_TS_PATH}`);
  } finally {
    try {
      fs.unlinkSync(bundlePath);
    } catch {
      // ignore
    }
  }
}

main().catch((err) => {
  console.error('TRAIN FAILED:', err);
  process.exit(1);
});
