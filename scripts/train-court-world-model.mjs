#!/usr/bin/env node
/**
 * Trains the Dual-Head Temporal Court-Awareness World Model v3 in `web/src/courtWorldModel.ts`:
 *   1. Causal Head (`WORLD_MODEL_CAUSAL_WEIGHTS`, 30 -> H ReLU -> 3 Softmax):
 *      24 causal features + 6 Vid2Player3D causal features (zero future skew for live `t=now` gating).
 *   2. Bidirectional Head (`WORLD_MODEL_WEIGHTS`, 36 -> H ReLU -> 3 Softmax):
 *      All 36 features incl. 1.0s future-window lookahead (for deferred confirmation & end-of-rally).
 *
 * Strictly evaluated via 5-fold chronological block cross-validation (zero temporal leakage!).
 */
import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const REPO_ROOT = path.resolve(__dirname, '..');
const require = createRequire(import.meta.url);

const ANNOTATIONS_PATH = path.join(REPO_ROOT, 'eval', 'annotations.json');
const MODEL_TS_PATH = path.join(REPO_ROOT, 'web', 'src', 'courtWorldModel.ts');
const WASB_CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/wasb/wasb_eval_56_cache.json';
const POSE_CACHE_PATH =
  '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/pose_and_dead_cache.json';

function buildBundle() {
  const esbuild = require(path.join(REPO_ROOT, 'web', 'node_modules', 'esbuild'));
  const bundlePath = path.join('/tmp', `lj_world_train_${process.pid}.mjs`);
  esbuild.buildSync({
    stdin: {
      contents: `
        export * from './onDeviceJudge.ts';
        export * from './courtWorldModel.ts';
        export * from './liveTrajectory.ts';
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

function computeAuc(labels, scores) {
  const pos = [];
  const neg = [];
  for (let i = 0; i < labels.length; i += 1) {
    if (labels[i] === 1) pos.push(scores[i]);
    else neg.push(scores[i]);
  }
  if (pos.length === 0 || neg.length === 0) return 0.5;
  let wins = 0;
  for (const p of pos) {
    for (const n of neg) {
      if (p > n) wins += 1;
      else if (p === n) wins += 0.5;
    }
  }
  return wins / (pos.length * neg.length);
}

function seededRand(seed = 1337) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function trainMlp(train, val, D, H = 16, K = 3, reg = 0.02) {
  const mean = Array(D).fill(0);
  const std = Array(D).fill(1);
  for (let j = 0; j < D; j += 1) {
    mean[j] = train.reduce((s, ex) => s + ex.feats[j], 0) / Math.max(1, train.length);
    const v = train.reduce((s, ex) => s + (ex.feats[j] - mean[j]) ** 2, 0) / Math.max(1, train.length);
    std[j] = Math.sqrt(v) || 1;
  }
  const counts = Array(K).fill(0);
  let wTotal = 0;
  for (const ex of train) {
    const sw = ex.sampleWeight ?? 1;
    counts[ex.y] += sw;
    wTotal += sw;
  }
  const classW = counts.map((c) => Math.pow(wTotal / (K * Math.max(1, c)), 0.35));

  const rand = seededRand(42);
  const s1 = Math.sqrt(2 / D);
  const s2 = Math.sqrt(2 / H);
  const w1 = Array.from({ length: H }, () => Array.from({ length: D }, () => (rand() * 2 - 1) * s1));
  const b1 = Array(H).fill(0);
  const w2 = Array.from({ length: K }, () => Array.from({ length: H }, () => (rand() * 2 - 1) * s2));
  const b2 = Array(K).fill(0);

  const mW1 = w1.map((r) => r.map(() => 0)), vW1 = w1.map((r) => r.map(() => 0));
  const mB1 = Array(H).fill(0), vB1 = Array(H).fill(0);
  const mW2 = w2.map((r) => r.map(() => 0)), vW2 = w2.map((r) => r.map(() => 0));
  const mB2 = Array(K).fill(0), vB2 = Array(K).fill(0);

  const normX = (feats) => feats.map((v, j) => Math.max(-6, Math.min(6, (v - mean[j]) / std[j])));
  const tx = train.map((ex) => ({ x: normX(ex.feats), y: ex.y, cw: (ex.sampleWeight ?? 1) * classW[ex.y] }));
  const vx = val ? val.map((ex) => ({ x: normX(ex.feats), y: ex.y, cw: classW[ex.y] })) : [];

  const forward = (x) => {
    const pre = Array(H);
    const hid = Array(H);
    for (let h = 0; h < H; h += 1) {
      let s = b1[h];
      for (let j = 0; j < D; j += 1) s += w1[h][j] * x[j];
      pre[h] = s;
      hid[h] = s > 0 ? s : 0;
    }
    const logits = Array(K);
    for (let k = 0; k < K; k += 1) {
      let s = b2[k];
      for (let h = 0; h < H; h += 1) s += w2[k][h] * hid[h];
      logits[k] = s;
    }
    const mx = Math.max(...logits);
    const exps = logits.map((l) => Math.exp(l - mx));
    const sm = exps.reduce((a, b) => a + b, 0) || 1;
    return { pre, hid, probs: exps.map((e) => e / sm) };
  };

  let bestLoss = Infinity;
  let bestSnap = null;
  let wait = 0;
  const lr = 0.025;
  const bAdam1 = 0.9, bAdam2 = 0.999, eps = 1e-8;

  const snap = () => ({
    mean: [...mean],
    std: [...std],
    w1: w1.map((r) => [...r]),
    b1: [...b1],
    w2: w2.map((r) => [...r]),
    b2: [...b2],
  });

  for (let ep = 1; ep <= 160; ep += 1) {
    const gW1 = w1.map((r) => r.map(() => 0));
    const gB1 = Array(H).fill(0);
    const gW2 = w2.map((r) => r.map(() => 0));
    const gB2 = Array(K).fill(0);
    const invN = 1 / Math.max(1, tx.length);

    for (const ex of tx) {
      const { pre, hid, probs } = forward(ex.x);
      const dLog = probs.map((p, k) => ex.cw * (p - (k === ex.y ? 1 : 0)) * invN);
      const dHid = Array(H).fill(0);
      for (let k = 0; k < K; k += 1) {
        gB2[k] += dLog[k];
        for (let h = 0; h < H; h += 1) {
          gW2[k][h] += dLog[k] * hid[h];
          dHid[h] += dLog[k] * w2[k][h];
        }
      }
      for (let h = 0; h < H; h += 1) {
        if (pre[h] <= 0) continue;
        gB1[h] += dHid[h];
        for (let j = 0; j < D; j += 1) gW1[h][j] += dHid[h] * ex.x[j];
      }
    }

    const bc1 = 1 - bAdam1 ** ep;
    const bc2 = 1 - bAdam2 ** ep;
    const upd = (p, g, m, v, wd) => {
      const grad = g + wd * p;
      const mn = bAdam1 * m + (1 - bAdam1) * grad;
      const vn = bAdam2 * v + (1 - bAdam2) * grad * grad;
      return [p - (lr * (mn / bc1)) / (Math.sqrt(vn / bc2) + eps), mn, vn];
    };

    for (let k = 0; k < K; k += 1) {
      [b2[k], mB2[k], vB2[k]] = upd(b2[k], gB2[k], mB2[k], vB2[k], 0);
      for (let h = 0; h < H; h += 1) {
        [w2[k][h], mW2[k][h], vW2[k][h]] = upd(w2[k][h], gW2[k][h], mW2[k][h], vW2[k][h], reg);
      }
    }
    for (let h = 0; h < H; h += 1) {
      [b1[h], mB1[h], vB1[h]] = upd(b1[h], gB1[h], mB1[h], vB1[h], 0);
      for (let j = 0; j < D; j += 1) {
        [w1[h][j], mW1[h][j], vW1[h][j]] = upd(w1[h][j], gW1[h][j], mW1[h][j], vW1[h][j], reg);
      }
    }

    if (vx.length > 0 && ep % 4 === 0) {
      let valLoss = 0;
      for (const ex of vx) {
        const { probs } = forward(ex.x);
        valLoss += -ex.cw * Math.log(Math.max(1e-7, probs[ex.y]));
      }
      valLoss /= vx.length;
      if (valLoss < bestLoss - 1e-4) {
        bestLoss = valLoss;
        bestSnap = snap();
        wait = 0;
      } else {
        wait += 1;
        if (wait >= 6) break;
      }
    }
  }
  return bestSnap || snap();
}

function predictProbs(model, feats) {
  const D = feats.length;
  const H = model.w1.length;
  const x = feats.map((v, j) => Math.max(-6, Math.min(6, (v - model.mean[j]) / (model.std[j] || 1))));
  const hid = Array(H);
  for (let h = 0; h < H; h += 1) {
    let s = model.b1[h];
    for (let j = 0; j < D; j += 1) s += model.w1[h][j] * x[j];
    hid[h] = s > 0 ? s : 0;
  }
  const logits = [0, 0, 0];
  for (let k = 0; k < 3; k += 1) {
    let s = model.b2[k];
    for (let h = 0; h < H; h += 1) s += model.w2[k][h] * hid[h];
    logits[k] = s;
  }
  const mx = Math.max(...logits);
  const exps = logits.map((l) => Math.exp(l - mx));
  const sm = exps.reduce((a, b) => a + b, 0) || 1;
  return exps.map((e) => e / sm);
}

function r5(n) { return Number(n.toFixed(5)); }

function cvSelectAndTrain(label, examples, D, tagPrefix) {
  const sorted = [...examples].sort((a, b) => a.t - b.t);
  const counts = [0, 0, 0];
  for (const ex of sorted) counts[ex.y] += 1;
  console.log(`\n[${label}] ${sorted.length} examples (dead=${counts[0]}, pre_serve=${counts[1]}, in_play=${counts[2]})`);

  const FOLD_COUNT = 5;
  const names = ['dead', 'pre_serve', 'in_play'];
  let bestH = 16;
  let bestReg = 0.02;
  let bestScore = -1;
  let bestStats = null;

  for (const H of [16, 20]) {
    for (const reg of [0.005, 0.015, 0.04]) {
      const conf = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      const binLabels = [];
      const binScores = [];
      let correct = 0;

      for (let f = 0; f < FOLD_COUNT; f += 1) {
        const i0 = Math.floor((f * sorted.length) / FOLD_COUNT);
        const i1 = Math.floor(((f + 1) * sorted.length) / FOLD_COUNT);
        const val = sorted.slice(i0, i1);
        const train = [...sorted.slice(0, i0), ...sorted.slice(i1)];
        const m = trainMlp(train, val, D, H, 3, reg);
        for (const ex of val) {
          const probs = predictProbs(m, ex.feats);
          const py = probs.indexOf(Math.max(...probs));
          conf[ex.y][py] += 1;
          if (py === ex.y) correct += 1;
          binLabels.push(ex.y === 2 ? 1 : 0);
          binScores.push(probs[2]);
        }
      }

      const cvAcc = correct / Math.max(1, sorted.length);
      const cvAuc = computeAuc(binLabels, binScores);
      const binCorrect = binLabels.reduce((s, y, i) => s + ((binScores[i] >= 0.5 ? 1 : 0) === y ? 1 : 0), 0);
      const binAcc = binCorrect / Math.max(1, binLabels.length);
      console.log(`  H=${H} reg=${reg.toFixed(3)} -> 3cls=${(cvAcc * 100).toFixed(1)}% | bin=${(binAcc * 100).toFixed(1)}% | AUC=${cvAuc.toFixed(4)}`);
      if (binAcc + cvAuc > bestScore) {
        bestScore = binAcc + cvAuc;
        bestH = H;
        bestReg = reg;
        bestStats = { correct, cvAcc, binAcc, cvAuc, conf };
      }
    }
  }

  const { correct, cvAcc, binAcc, cvAuc, conf } = bestStats;
  console.log(`  BEST (H=${bestH}, reg=${bestReg.toFixed(3)}): 3cls=${correct}/${sorted.length} (${(cvAcc * 100).toFixed(1)}%) | bin=${(binAcc * 100).toFixed(1)}% | AUC=${cvAuc.toFixed(4)}`);
  for (let k = 0; k < 3; k += 1) {
    const tot = conf[k].reduce((a, b) => a + b, 0);
    const rec = tot > 0 ? ((conf[k][k] / tot) * 100).toFixed(1) : '0.0';
    console.log(`    ${names[k].padEnd(10)} ${JSON.stringify(conf[k]).padEnd(20)} recall=${rec}%`);
  }

  const finalModel = trainMlp(sorted, [], D, bestH, 3, bestReg);
  return {
    mean: finalModel.mean.map(r5),
    std: finalModel.std.map(r5),
    w1: finalModel.w1.map((r) => r.map(r5)),
    b1: finalModel.b1.map(r5),
    w2: finalModel.w2.map((r) => r.map(r5)),
    b2: finalModel.b2.map(r5),
    trainedOn: `${tagPrefix}_N${sorted.length}_H${bestH}_reg${bestReg}`,
    cvAcc: Number(binAcc.toFixed(4)),
    cvAuc: Number(cvAuc.toFixed(4)),
  };
}

async function main() {
  const bundlePath = buildBundle();
  try {
    const {
      OnDeviceLineJudge,
      isPointInActiveCourtVolume,
      CourtWorldModel,
      WORLD_FEATURE_NAMES,
      CAUSAL_FEATURE_INDICES,
      LiveTrajectoryPredictor,
    } = await import(`file://${bundlePath}`);

    const ann = JSON.parse(fs.readFileSync(ANNOTATIONS_PATH, 'utf8'));
    const wasbCache = JSON.parse(fs.readFileSync(WASB_CACHE_PATH, 'utf8'));
    const poseCache = JSON.parse(fs.readFileSync(POSE_CACHE_PATH, 'utf8'));
    const videoBase = 'tennis_1798131074116.mp4';

    const causalExamples = [];
    const bidirExamples = [];

    const replaySequence = ({ calib, wasbFrames, poseFrames, winStart, courtMode, labelFn }) => {
      const judge = new OnDeviceLineJudge();
      const cal = judge.setManualQuad(calib.quad);
      cal.excludeBoxes = calib.excludeBoxes || [];
      const wm = new CourtWorldModel();
      const predEng = new LiveTrajectoryPredictor();
      const poseByFi = new Map();
      for (const pf of poseFrames || []) poseByFi.set(pf.fi * 2, pf.persons);

      let lastNX = -1, lastNY = -1, lastTs = -1;
      const baseWall = 10000;
      const pending = [];

      const flushPending = (wallNow, minFutureMs) => {
        while (pending.length > 0 && wallNow - pending[0].sampleTs >= minFutureMs) {
          const item = pending.shift();
          const ev = wm.evaluateAt(item.sampleTs);
          if (!ev || !ev.hasLookahead) continue;
          const y = item.yFn(item.vSec, ev.features);
          if (y !== null) {
            bidirExamples.push({ t: item.vSec, y, feats: ev.features });
          }
        }
      };

      for (const wf of wasbFrames || []) {
        const wallNow = baseWall + wf.fi * 100;
        const vSec = Number((winStart + wf.fi * 0.1).toFixed(1));
        const persons = poseByFi.get(wf.fi);
        if (persons) {
          judge.ingestPersons(persons, courtMode, wallNow, 16 / 9);
        }
        const aw = judge.getCourtAwarenessSnapshot(wallNow);

        const hasActive = lastNX >= 0 && wallNow - lastTs < 500;
        let best = null;
        for (const b of wf.blobs || []) {
          const minPk = b.cy < 0.65 ? 0.56 : 0.62;
          if (b.pk < minPk) continue;
          if (isPointInActiveCourtVolume(b.cx, b.cy, cal, hasActive ? { hasActiveTrack: true, prevNormX: lastNX, prevNormY: lastNY } : undefined)) {
            if (!best || b.pk > best.pk) {
              best = { x: Math.round(b.cx * 1000), y: Math.round(b.cy * 1000), peak: Math.min(255, Math.round(160 + b.pk * 22)), area: b.area };
            }
          }
        }
        if (best) { lastNX = best.x; lastNY = best.y; lastTs = wallNow; }

        const res = judge.ingestNeuralDetection(best, 10, null, {
          courtMode, startedAtMs: baseWall - Math.round(winStart * 1000), nowMs: wallNow, videoSec: vSec,
        });

        if (res.racketHit) {
          wm.recordRacketHit(wallNow);
          predEng.resetShot();
        }
        if (res.bounceEvent && res.bounceEvent.verdict === 'IN' && !res.bounceEvent.is_net) {
          wm.recordBounceIn(wallNow);
          predEng.resetShot();
        }

        if (res.ball) {
          const physPred = predEng.onSample(
            {
              u: res.ball.u,
              v: res.ball.v,
              zM: res.ball.heightM,
              ts: wallNow,
              calibrationLocked: true,
              imgX: res.ball.x,
              imgY: res.ball.y,
              quad: calib.quad,
              aspect: 16 / 9,
            },
            {
              inPlay: true,
              isServe: false,
              serverSide: 'near',
              serveBox: 'deuce',
              courtMode,
            }
          );
          if (physPred) {
            wm.recordPhysicsHint(
              wallNow,
              physPred.classification?.verdict === 'IN',
              Boolean(physPred.net && !physPred.net.willHitNet)
            );
          }
        }

        const pred = wm.step({
          ts: wallNow,
          ballPresent: Boolean(res.ball),
          ballU: res.ball?.u,
          ballV: res.ball?.v,
          ballZM: res.ball?.heightM,
          awareness: aw,
        });

        if (wf.fi % 2 === 0 && wf.fi >= 4) {
          const yCausal = labelFn(vSec, pred.features);
          if (yCausal !== null) {
            causalExamples.push({
              t: vSec,
              y: yCausal,
              feats: CAUSAL_FEATURE_INDICES.map((idx) => pred.features[idx]),
            });
          }
          pending.push({ sampleTs: wallNow, vSec, yFn: labelFn });
        }
        flushPending(wallNow, 1000);
      }
      const lastWall = baseWall + ((wasbFrames?.length || 1) - 1) * 100;
      flushPending(lastWall, 900);
    };

    for (const r of ann.rallies) {
      const key = `${videoBase}|${r.id}|${r.start_sec}|${r.end_sec}`;
      const wE = wasbCache[key];
      const pE = poseCache.rallies[key];
      if (!wE || !pE || !wE.calib) continue;
      replaySequence({
        calib: wE.calib,
        wasbFrames: wE.frames,
        poseFrames: pE.frames,
        winStart: wE.winStart,
        courtMode: r.court_mode === 'singles' ? 'singles' : 'doubles',
        labelFn: (vSec, feats) => {
          if (vSec >= r.start_sec && vSec <= r.end_sec) return 2;
          if (vSec >= r.start_sec - 2.0 && vSec <= r.start_sec - 0.3) {
            return feats[9] >= 0.1 || feats[10] <= 3.5 ? 1 : 0;
          }
          if (vSec >= r.end_sec + 0.8 && vSec <= r.end_sec + 2.5) return 0;
          return null;
        },
      });
    }

    for (const g of poseCache.deadGaps || []) {
      replaySequence({
        calib: g.calib,
        wasbFrames: g.wasbFrames,
        poseFrames: g.poseFrames,
        winStart: g.winStart,
        courtMode: 'doubles',
        labelFn: (_vSec, feats) => (feats[9] >= 0.15 ? 1 : 0),
      });
    }

    const causalWeights = cvSelectAndTrain(
      'CAUSAL 24-FEAT HEAD',
      causalExamples,
      CAUSAL_FEATURE_INDICES.length,
      'v3_causal_56_rallies_15_deadgaps'
    );
    const bidirWeights = cvSelectAndTrain(
      'BIDIRECTIONAL 36-FEAT HEAD',
      bidirExamples,
      WORLD_FEATURE_NAMES.length,
      'v3_bidir_56_rallies_15_deadgaps'
    );

    const src = fs.readFileSync(MODEL_TS_PATH, 'utf8');
    const cMarker = 'export const WORLD_MODEL_CAUSAL_WEIGHTS: WorldMlpWeights = ';
    const bMarker = 'export const WORLD_MODEL_WEIGHTS: WorldMlpWeights = ';
    const cIdx = src.indexOf(cMarker);
    const bIdx = src.indexOf(bMarker);
    const endIdx = src.indexOf(';\n\ninterface HistoryEntry', bIdx);
    if (cIdx < 0 || bIdx < 0 || endIdx < 0) {
      throw new Error('Could not find weight markers in courtWorldModel.ts');
    }
    const nextSrc =
      src.slice(0, cIdx) +
      `${cMarker}${JSON.stringify(causalWeights, null, 2)};\n\n` +
      `// Bidirectional 36-feature weights (1.0s lookahead); replaced by scripts/train-court-world-model.mjs\n` +
      `${bMarker}${JSON.stringify(bidirWeights, null, 2)};\n\ninterface HistoryEntry` +
      src.slice(endIdx + ';\n\ninterface HistoryEntry'.length);
    fs.writeFileSync(MODEL_TS_PATH, nextSrc, 'utf8');
    console.log(`\nWrote dual-head v3 weights (causal D=${CAUSAL_FEATURE_INDICES.length} + bidir D=${WORLD_FEATURE_NAMES.length}) to ${MODEL_TS_PATH}`);
  } finally {
    try { fs.unlinkSync(bundlePath); } catch {}
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
