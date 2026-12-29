// Synthetic-physics + point-segmentation tests.
// Run: node --test web/tests/physics-point-engine.test.mjs
// (Node >= 22 type-stripping imports the .ts sources directly; no install.)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  COURT, propagateBall, predictFlight, fitTrajectory3D,
  classifyCourtBounce, courtMToUv, netHeightAtM,
  cameraFromCourtQuad, projectCourtPoint, fitTrajectoryImage,
  longitudinalMetresPerNormY,
} from '../src/physics.ts';
import { PointEngine } from '../src/pointEngine.ts';
import { CourtWorldModel, WORLD_FEATURE_NAMES } from '../src/courtWorldModel.ts';
import { createInitialScore } from '../src/tennisScore.ts';

// Generate ground-truth samples from a known launch, with optional noise
// and one gross outlier, by integrating the same drag model at fine steps
// from an independent initial state.
function synthSamples(launch, { n = 14, dtMs = 33, noiseM = 0, outlierAt = -1, magnusAz = 0 } = {}) {
  const samples = [];
  let st = { ...launch, ts: 0 };
  let seed = 42;
  const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
  for (let i = 0; i < n; i++) {
    samples.push({
      x: st.x + rand() * 2 * noiseM,
      y: st.y + rand() * 2 * noiseM,
      z: Math.max(0.03, st.z + rand() * 2 * noiseM),
      ts: i * dtMs,
    });
    if (i === outlierAt) samples[i].x += 1.2; // fence-light lock-on
    st = propagateBall(st, dtMs / 1000, 0, magnusAz);
  }
  return samples;
}

test('drag matters: 50 m/s serve bounce is metres short of vacuum parabola', () => {
  const launch = { x: 0.5, y: 11.9, z: 2.9, vx: -1, vy: -50, vz: -1.5, ts: 0 };
  const pred = predictFlight(launch);
  assert.ok(pred.bounce, 'bounce predicted');
  // Vacuum: t solves 2.9 -1.5t -4.905t^2=0 -> t=0.63s, y=11.9-31.5=-19.6 (way long)
  const tVac = (-1.5 + Math.sqrt(2.25 + 4 * 4.905 * 2.9)) / (2 * 4.905);
  const yVac = 11.9 - 50 * tVac;
  assert.ok(pred.bounce.point.y > yVac + 2,
    `drag bounce y=${pred.bounce.point.y.toFixed(2)} vs vacuum ${yVac.toFixed(2)}`);
  assert.ok(pred.netCrossing && !pred.netCrossing.willHitNet, 'clears net');
  assert.ok(pred.postBounce && pred.postBounce.vz > 0, 'post-bounce rises');
});

test('fit recovers launch velocity and predicts bounce within 25 cm', () => {
  const launch = { x: 1.0, y: 11.5, z: 2.8, vx: -2.5, vy: -38, vz: 0.5, ts: 0 };
  const truth = predictFlight(launch);
  const samples = synthSamples(launch, { n: 12, noiseM: 0.015 });
  const fit = fitTrajectory3D(samples);
  assert.ok(fit, 'fit succeeds');
  assert.ok(Math.abs(fit.initial.vy - -38) < 2.5, `vy=${fit.initial.vy}`);
  const pred = predictFlight(fit.latest, {
    magnusAx: fit.magnusAx, magnusAz: fit.magnusAz, uncertaintyM: fit.rmsErrM * 2,
  });
  assert.ok(pred.bounce);
  const err = Math.hypot(pred.bounce.point.x - truth.bounce.point.x,
    pred.bounce.point.y - truth.bounce.point.y);
  assert.ok(err < 0.25, `bounce err ${err.toFixed(3)} m`);
  assert.ok(pred.bounce.sigmaAlongM > 0 && pred.bounce.confidence > 0.3);
});

test('fit rejects a gross outlier sample', () => {
  const launch = { x: 0, y: 10, z: 1.2, vx: 1, vy: -24, vz: 3.5, ts: 0 };
  const samples = synthSamples(launch, { n: 14, noiseM: 0.01, outlierAt: 6 });
  const fit = fitTrajectory3D(samples);
  assert.ok(fit);
  assert.ok(fit.samplesRejected >= 1, `rejected=${fit.samplesRejected}`);
  assert.ok(Math.abs(fit.initial.vy - -24) < 3, `vy=${fit.initial.vy}`);
});

test('topspin (negative Magnus) pulls bounce shorter and is fitted', () => {
  const launch = { x: 0, y: 11, z: 1.1, vx: 0, vy: -26, vz: 4.2, ts: 0 };
  const flat = predictFlight(launch);
  const spin = predictFlight(launch, { magnusAz: -4 });
  assert.ok(spin.bounce.point.y > flat.bounce.point.y + 0.3, 'topspin dips');
  const samples = synthSamples(launch, { n: 14, noiseM: 0.01, magnusAz: -4 });
  const fit = fitTrajectory3D(samples);
  assert.ok(fit && fit.magnusAz < -1.5, `magnusAz=${fit?.magnusAz}`);
});

test('net prediction: low ball hits net, high ball clears with margin', () => {
  const intoNet = predictFlight({ x: 0, y: 4, z: 0.8, vx: 0, vy: -20, vz: 0.5, ts: 0 });
  assert.ok(intoNet.netCrossing?.willHitNet);
  const over = predictFlight({ x: 0, y: 8, z: 1.4, vx: 0, vy: -20, vz: 2.5, ts: 0 });
  assert.ok(over.netCrossing && over.netCrossing.clearanceM > 0.1);
  assert.ok(netHeightAtM(0) < netHeightAtM(5), 'net sags at centre');
});

test('court classification: lines are in, alleys depend on mode', () => {
  const onSinglesLine = courtMToUv({ x: COURT.singlesHalfWidthM, y: 5 });
  assert.equal(classifyCourtBounce(onSinglesLine.u, onSinglesLine.v).verdict, 'IN');
  const alley = courtMToUv({ x: 4.8, y: 5 });
  assert.equal(classifyCourtBounce(alley.u, alley.v, { courtMode: 'singles' }).verdict, 'OUT');
  assert.equal(classifyCourtBounce(alley.u, alley.v, { courtMode: 'doubles' }).verdict, 'IN');
  const long = courtMToUv({ x: 0, y: COURT.baselineYM + 0.4 });
  const cls = classifyCourtBounce(long.u, long.v);
  assert.equal(cls.verdict, 'OUT');
  assert.ok(cls.marginM < -0.3 && cls.line === 'baseline');
});

test('serve classification: only the diagonal box is legal', () => {
  // Near server, deuce: target is far box x<0, y in [-6.4, 0]
  const good = courtMToUv({ x: -2, y: -3 });
  assert.equal(classifyCourtBounce(good.u, good.v,
    { isServe: true, serverSide: 'near', serveBox: 'deuce' }).verdict, 'IN');
  const wrongBox = courtMToUv({ x: 2, y: -3 });
  assert.equal(classifyCourtBounce(wrongBox.u, wrongBox.v,
    { isServe: true, serverSide: 'near', serveBox: 'deuce' }).verdict, 'FAULT');
  const alleyServe = courtMToUv({ x: -4.8, y: -3 }); // doubles alley: fault even in doubles
  assert.equal(classifyCourtBounce(alleyServe.u, alleyServe.v,
    { isServe: true, serverSide: 'near', serveBox: 'deuce', courtMode: 'doubles' }).verdict, 'FAULT');
  const longServe = courtMToUv({ x: -2, y: -7.5 });
  assert.equal(classifyCourtBounce(longServe.u, longServe.v,
    { isServe: true, serverSide: 'near', serveBox: 'deuce' }).verdict, 'FAULT');
  const ownSide = courtMToUv({ x: -2, y: 3 });
  assert.equal(classifyCourtBounce(ownSide.u, ownSide.v,
    { isServe: true, serverSide: 'near', serveBox: 'deuce' }).verdict, 'FAULT');
});

// ─── Point segmentation scenarios ────────────────────────────────────────────

function serveBall(engine, ts, side = 'near') {
  // Ball at server baseline moving toward net, serve speed + height.
  const v = side === 'near' ? 98 : 2;
  engine.onBall({ u: 45, v, zM: 2.8, speedMps: 5, ts });
  return engine.onBall({
    u: 46, v: side === 'near' ? 92 : 8, zM: 2.9, speedMps: 42, ts: ts + 100,
  });
}

test('dead ball: passes, rolls and bounces between points never call OUT', () => {
  const e = new PointEngine({ serverSide: 'near' });
  let ts = 0;
  // Slow pass across the net, several bounces, a verified OUT from Qwen4.
  for (let i = 0; i < 10; i++) {
    ts += 200;
    const ev = e.onBall({ u: 50, v: 90 - i * 8, zM: 1.0, speedMps: 4, ts });
    assert.equal(ev.length, 0);
  }
  const b = e.onBounce(95, 105, ts + 100); // way out, but dead ball
  assert.equal(b[0].type, 'dead_ball_ignored');
  const q = e.onVerifiedCall('OUT', 'far', ts + 200);
  assert.equal(q[0].type, 'dead_ball_ignored');
  assert.equal(e.getState().phase, 'between_points');
  assert.equal(e.getState().pointNumber, 1);
});

test('serve fault -> second serve -> double fault ends point and scores', () => {
  const score = createInitialScore('ME', 'OPP', 'me', 'best_of_3', 'singles', false);
  const e = new PointEngine({ serverSide: 'near', score });
  serveBall(e, 1000);
  assert.equal(e.getState().phase, 'serve_flight');
  const wide = courtMToUv({ x: 3, y: -3 }); // wrong box for deuce
  let ev = e.onBounce(wide.u, wide.v, 1600);
  assert.equal(ev[0].type, 'fault');
  assert.equal(e.getState().serveNumber, 2);
  assert.equal(e.getState().phase, 'between_points');
  serveBall(e, 5000);
  ev = e.onNetContact(5400, false); // into net, no cross
  assert.equal(ev[0].type, 'double_fault');
  assert.equal(e.getState().phase, 'point_over');
  assert.equal(e.getState().lastPointWinnerSide, 'far');
  assert.equal(e.score.pointsOpp, 1, 'receiver wins the point');
  assert.equal(e.getState().serveBox, 'ad', 'next point ad box');
});

test('let: net cord + in box replays same serve; cord + out is fault', () => {
  const e = new PointEngine({ serverSide: 'near' });
  serveBall(e, 1000);
  e.onNetContact(1300, true);
  const good = courtMToUv({ x: -2, y: -3 });
  let ev = e.onBounce(good.u, good.v, 1600);
  assert.equal(ev[0].type, 'let');
  assert.equal(e.getState().serveNumber, 1, 'same serve replayed');
  serveBall(e, 4000);
  e.onNetContact(4300, true);
  const out = courtMToUv({ x: -2, y: -8 });
  ev = e.onBounce(out.u, out.v, 4600);
  assert.equal(ev[0].type, 'fault');
  assert.equal(e.getState().serveNumber, 2);
});

test('full point: serve in, rally, out bounce ends point for hitter', () => {
  const e = new PointEngine({ serverSide: 'near' });
  serveBall(e, 1000);
  const box = courtMToUv({ x: -2, y: -3 });
  let ev = e.onBounce(box.u, box.v, 1500);
  assert.equal(ev[0].type, 'serve_in');
  assert.equal(e.getState().phase, 'rally');
  // Return crosses back and bounces in near court
  e.onBall({ u: 50, v: 40, zM: 1.2, speedMps: 22, ts: 2000 });
  e.onBall({ u: 52, v: 62, zM: 1.0, speedMps: 22, ts: 2200 });
  const inNear = courtMToUv({ x: 1, y: 6 });
  ev = e.onBounce(inNear.u, inNear.v, 2500);
  assert.equal(ev[0].type, 'bounce_in');
  // Next shot long past far baseline
  e.onBall({ u: 50, v: 60, zM: 1.1, speedMps: 24, ts: 3000 });
  e.onBall({ u: 50, v: 38, zM: 1.3, speedMps: 24, ts: 3200 });
  const long = courtMToUv({ x: 0, y: -13 });
  ev = e.onBounce(long.u, long.v, 3500);
  assert.equal(ev[0].type, 'point_end');
  assert.equal(ev[0].reason, 'out');
  assert.equal(ev[0].winnerSide, 'far');
  // Dead ball after point: ignored
  const dead = e.onBounce(50, 110, 4200);
  assert.equal(dead[0].type, 'dead_ball_ignored');
});

test('double bounce and no-return winner', () => {
  const e = new PointEngine({ serverSide: 'far' });
  serveBall(e, 1000, 'far');
  // Far deuce target: near box x>0
  const box = courtMToUv({ x: 2, y: 3 });
  e.onBounce(box.u, box.v, 1500);
  assert.equal(e.getState().phase, 'rally');
  const again = courtMToUv({ x: 2.5, y: 7 });
  const ev = e.onBounce(again.u, again.v, 2300);
  assert.equal(ev[0].reason, 'double_bounce');
  assert.equal(ev[0].winnerSide, 'far');
});

test('game segmentation: four straight double faults lose the game', () => {
  const score = createInitialScore('ME', 'OPP', 'me', 'best_of_3', 'singles', false);
  const e = new PointEngine({ serverSide: 'near', score });
  let ts = 0;
  for (let point = 0; point < 4; point++) {
    for (let serve = 0; serve < 2; serve++) {
      ts += 4000;
      serveBall(e, ts);
      const out = courtMToUv({ x: 0, y: -9 });
      e.onBounce(out.u, out.v, ts + 600);
    }
    ts += 3000;
    e.onTick(ts); // cooldown -> between points
  }
  assert.equal(e.score.gamesOpp, 1, 'game to receiver');
  assert.equal(e.score.pointsOpp, 0, 'points reset for new game');
  assert.equal(e.score.server, 'opp', 'serve alternates');
});

// ─── Live trajectory wiring (per-frame samples -> 3D predictor -> engine) ────
//
// These drive the actual realtime path TennisCoach uses:
// MatchTurnTracker.onBallSample(u, v, ts, { zM, calibrationLocked }) at
// ~30 fps, with samples generated from known launches. No bounce detector
// is involved unless a test calls onClassifiedBounce explicitly.

import { MatchTurnTracker } from '../src/matchTurnTracker.ts';
import { LiveTrajectoryPredictor, PREDICT_MIN_INTERVAL_MS } from '../src/liveTrajectory.ts';

function feedLiveShot(tracker, launch, { magnusAz = 0, n = 40, dtMs = 33, zFn = null, withHeight = true } = {}) {
  let st = { ...launch };
  const events = [];
  const predictions = [];
  let fed = 0;
  for (let i = 0; i < n; i++) {
    const uv = courtMToUv(st);
    tracker.onBallSample(uv.u, uv.v, Math.round(st.ts), {
      zM: withHeight ? (zFn ? zFn(i, st) : Math.max(0.03, st.z)) : undefined,
      calibrationLocked: true,
    });
    events.push(...tracker.lastEvents);
    if (tracker.getLastPrediction()) predictions.push(tracker.getLastPrediction());
    fed += 1;
    st = propagateBall(st, dtMs / 1000, 0, magnusAz);
    if (st.z <= 0.04) break;
  }
  return { events, predictions, fed };
}

function feedPostBounce(tracker, truth, { magnusAz = 0, n = 6 } = {}) {
  let st = { ...truth.postBounce };
  const events = [];
  for (let i = 0; i < n; i++) {
    st = propagateBall(st, 0.033, 0, magnusAz);
    const uv = courtMToUv(st);
    tracker.onBallSample(uv.u, uv.v, Math.round(st.ts), {
      zM: Math.max(0.03, st.z), calibrationLocked: true,
    });
    events.push(...tracker.lastEvents);
  }
  return events;
}

const KICK_SERVE = { x: 0.8, y: 11.6, z: 2.9, vx: -1.5, vy: -30, vz: 1.0, ts: 1000 };

test('live path: topspin serve samples flow into 3D predictor, sane bounce + net clearance', () => {
  const truth = predictFlight(KICK_SERVE, { magnusAz: -4 });
  const tracker = new MatchTurnTracker('near');
  const { events, predictions, fed } = feedLiveShot(tracker, KICK_SERVE, { magnusAz: -4 });

  const stats = tracker.getPredictionStats();
  assert.equal(stats.samplesIngested, fed, 'every per-frame sample ingested');
  assert.equal(stats.samplesWithoutHeight, 0);
  assert.ok(stats.fitsRun >= 3, `fits ran during flight (${stats.fitsRun})`);
  // Throttle: at 33 ms samples and a 66 ms fit interval, fits <= samples/2 + 1.
  assert.ok(stats.fitsRun <= Math.ceil(fed / 2) + 1,
    `fits throttled: ${stats.fitsRun} fits / ${fed} samples (interval ${PREDICT_MIN_INTERVAL_MS} ms)`);

  const pred = tracker.getLastPrediction();
  assert.ok(pred?.bounce, 'predicted bounce computed during the point');
  const err = Math.hypot(pred.bounce.xM - truth.bounce.point.x, pred.bounce.yM - truth.bounce.point.y);
  assert.ok(err < 0.35, `predicted bounce within 35 cm of truth (err ${err.toFixed(3)} m)`);
  assert.ok(pred.magnusAz < -1.5, `topspin fitted live (magnusAz ${pred.magnusAz.toFixed(2)})`);
  assert.ok(pred.bounce.sigmaAlongM > 0 && pred.bounce.confidence > 0.5, 'uncertainty + confidence present');
  assert.equal(pred.classification.verdict, 'FAULT'); // 0.54 m long of the service line
  assert.equal(pred.decisive, true);
  // Net clearance was computed while the ball was still approaching the net.
  const withNet = predictions.find((p) => p.net);
  assert.ok(withNet && withNet.net.clearanceM > 0.5 && !withNet.net.willHitNet,
    `net clearance predicted (${withNet?.net.clearanceM.toFixed(2)} m)`);
  // Engine armed + surfaced it, without ending the point on prediction alone.
  assert.ok(events.some((e) => e.type === 'predicted_bounce'));
  assert.equal(tracker.getState().phase, 'serving');
  assert.equal(tracker.getState().prediction?.verdict, 'FAULT');
  assert.match(tracker.getState().statusLine, /pred FAULT/);
});

test('live path: dead ball passed around between points never predicts or calls OUT', () => {
  const tracker = new MatchTurnTracker('near');
  // Fast ball thrown/passed from mid-court (not a serve pattern), heading
  // long past the far baseline: exactly the passed-around ball that must
  // not produce a prediction-driven OUT.
  const { events } = feedLiveShot(tracker,
    { x: 0, y: 5, z: 1.2, vx: 0, vy: -24, vz: 2, ts: 1000 });
  assert.equal(events.length, 0, 'no events for a dead ball');
  assert.equal(tracker.getPredictionStats().fitsRun, 0, 'no fits between points');
  assert.equal(tracker.getLastPrediction(), null);
  assert.equal(tracker.getState().phase, 'ready_to_serve');
  assert.equal(tracker.getState().prediction, null);
  const bounce = tracker.onClassifiedBounce(50, 4, 3000); // way long, still dead
  assert.equal(bounce.events[0].type, 'dead_ball_ignored');
  assert.equal(tracker.getState().pointNumber, 1);
});

test('live path: no calibrated height means no metric prediction (no invented z)', () => {
  const tracker = new MatchTurnTracker('near');
  const { fed } = feedLiveShot(tracker, KICK_SERVE, { magnusAz: -4, withHeight: false });
  const stats = tracker.getPredictionStats();
  assert.equal(stats.samplesWithoutHeight, fed);
  assert.equal(stats.fitsRun, 0);
  assert.equal(tracker.getLastPrediction(), null);
  assert.equal(tracker.getState().phase, 'serving', 'segmentation still works without height');
});

test('live path: missed bounce recovered from decisive prediction; late detection deduped', () => {
  const truth = predictFlight(KICK_SERVE, { magnusAz: -4 });
  const tracker = new MatchTurnTracker('near');
  feedLiveShot(tracker, KICK_SERVE, { magnusAz: -4 });
  assert.equal(tracker.getState().phase, 'serving');
  // Bounce detector stays silent; ball seen rising after the predicted bounce.
  const events = feedPostBounce(tracker, truth, { magnusAz: -4 });
  const fault = events.find((e) => e.type === 'fault');
  assert.ok(fault, `recovery fault fired (${events.map((e) => e.type)})`);
  assert.match(fault.detail, /missed-bounce recovery/);
  assert.equal(tracker.getState().serveNumber, 2);
  assert.equal(tracker.getState().phase, 'ready_to_serve');
  // The real bounce detection arriving late must not double-count.
  const dup = tracker.onClassifiedBounce(truth.bounce.u, truth.bounce.v, Math.round(truth.bounce.ts) + 250);
  assert.equal(dup.events[0].type, 'duplicate_bounce_ignored');
  assert.equal(tracker.getState().serveNumber, 2);
});

test('live path: ball lost at decisive predicted bounce recovers on tick', () => {
  const truth = predictFlight(KICK_SERVE, { magnusAz: -4 });
  const tracker = new MatchTurnTracker('near');
  feedLiveShot(tracker, KICK_SERVE, { magnusAz: -4 });
  const state = tracker.onTick(Math.round(truth.bounce.ts) + 600);
  assert.ok(state, 'tick surfaced the recovery');
  assert.ok(tracker.lastEvents.some((e) => e.type === 'fault' && /missed-bounce recovery/.test(e.detail)));
  assert.equal(tracker.getState().serveNumber, 2);
});

test('live path: close-call prediction defers instead of recovering or calling loudly', () => {
  // Kick serve landing ~0.11 m long: inside prediction uncertainty.
  const launch = { ...KICK_SERVE, vy: -29.2 };
  const truth = predictFlight(launch, { magnusAz: -4 });
  const tracker = new MatchTurnTracker('near');
  const { events } = feedLiveShot(tracker, launch, { magnusAz: -4 });
  const pred = tracker.getLastPrediction();
  assert.equal(pred.closeCall, true);
  assert.equal(pred.decisive, false);
  assert.ok(events.some((e) => e.type === 'predicted_bounce' && e.deferToReview));
  // Rising ball after the bounce must NOT trigger recovery for a close call.
  const post = feedPostBounce(tracker, truth, { magnusAz: -4 });
  assert.ok(!post.some((e) => e.type === 'fault' || e.type === 'point_end'));
  assert.equal(tracker.getState().phase, 'serving');
  // The measured bounce decides, flagged for Qwen4/replay deferral.
  const bounce = tracker.onClassifiedBounce(truth.bounce.u, truth.bounce.v, Math.round(truth.bounce.ts) + 300);
  assert.equal(bounce.events[0].type, 'fault');
  assert.equal(bounce.events[0].deferToReview, true);
});

test('live path: predicted net hit warns early but does not end the point alone', () => {
  const tracker = new MatchTurnTracker('near');
  const { events } = feedLiveShot(tracker, { ...KICK_SERVE, vz: -4 }, { n: 14 });
  assert.ok(events.some((e) => e.type === 'predicted_net'));
  assert.equal(tracker.getState().phase, 'serving', 'prediction alone does not fault the serve');
  assert.equal(tracker.getState().prediction?.willHitNet, true);
  const net = tracker.onNetContact(false, 1600);
  assert.equal(net.state.serveNumber, 2, 'actual net contact registers the fault');
});

test('live path: noisy height fit is not decisive and cannot drive recovery', () => {
  const truth = predictFlight(KICK_SERVE, { magnusAz: -4 });
  const tracker = new MatchTurnTracker('near');
  feedLiveShot(tracker, KICK_SERVE, {
    magnusAz: -4,
    zFn: (i, st) => Math.max(0.05, st.z + 0.45 * Math.sin(i * 1.7)),
  });
  const pred = tracker.getLastPrediction();
  assert.ok(pred, 'fit still produced for diagnostics/deferral');
  assert.notEqual(pred.quality, 'good', `rms ${pred.rmsErrM.toFixed(2)} m is not good`);
  assert.equal(pred.decisive, false);
  const post = feedPostBounce(tracker, truth, { magnusAz: -4 });
  assert.ok(!post.some((e) => e.type === 'fault'), 'no recovery from a noisy fit');
  assert.equal(tracker.getState().phase, 'serving');
});

test('predictor: racket-hit reversal resets the shot buffer', () => {
  const predictor = new LiveTrajectoryPredictor();
  const ctx = {
    inPlay: true, isServe: false, serverSide: 'near', serveBox: 'deuce',
    courtMode: 'singles', expectedSide: 'far',
  };
  let st = { x: 0, y: 8, z: 1.1, vx: 0, vy: -22, vz: 3, ts: 0 };
  for (let i = 0; i < 10; i++) {
    const uv = courtMToUv(st);
    predictor.onSample({ u: uv.u, v: uv.v, zM: st.z, ts: st.ts, calibrationLocked: true }, ctx);
    st = propagateBall(st, 0.033);
  }
  assert.ok(predictor.lastPrediction?.bounce?.yM < 0, 'first shot heading far');
  // Return: direction reverses at shot speed.
  st = { x: 0, y: -7, z: 1.0, vx: 0, vy: 22, vz: 3, ts: st.ts + 33 };
  const ctx2 = { ...ctx, expectedSide: 'near' };
  for (let i = 0; i < 10; i++) {
    const uv = courtMToUv(st);
    predictor.onSample({ u: uv.u, v: uv.v, zM: st.z, ts: st.ts, calibrationLocked: true }, ctx2);
    st = propagateBall(st, 0.033);
  }
  assert.ok(predictor.stats.shotResets >= 1, 'hit reversal reset the buffer');
  assert.ok(predictor.lastPrediction?.bounce?.yM > 0, 'return predicted on near side');
});

// ── Camera-model image-space fitting (far-side accuracy) ─────────────────
// Simulated fence camera behind near baseline: 24 m back, 6 m up, f=700px
// at 1280x720. Far baseline ball is ~1.3 px; 2 px vertical error there is
// ~0.61 m longitudinal vs ~0.08 m near (measured), which is why uv+fake-z
// fitting failed far and image-space fitting is required.
const SIM = { x: 0, y: 24, z: 6, f: 700, w: 1280, h: 720 };
function simProject(p) {
  const norm = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const fwd = norm([0, -SIM.y, 0.9 - SIM.z]);
  const right = norm(cross([0, 0, 1], fwd));
  const up = cross(fwd, right);
  const d = [p.x - SIM.x, p.y - SIM.y, p.z - SIM.z];
  const dot = (a) => d[0]*a[0] + d[1]*a[1] + d[2]*a[2];
  return { x: (SIM.w/2 + SIM.f * dot(right)/dot(fwd)) / SIM.w,
           y: (SIM.h/2 - SIM.f * dot(up)/dot(fwd)) / SIM.h };
}
function simQuad() {
  const c = [[-5.486,-11.887],[5.486,-11.887],[5.486,11.887],[-5.486,11.887]]
    .map(([x, y]) => simProject({ x, y, z: 0 }));
  return { fl: [c[0].x, c[0].y], fr: [c[1].x, c[1].y], nr: [c[2].x, c[2].y], nl: [c[3].x, c[3].y] };
}

test('camera recovery from court quad: focal, position, elevated projection', () => {
  const cam = cameraFromCourtQuad(simQuad(), 16 / 9);
  assert.ok(cam, 'camera recovered');
  assert.ok(Math.abs(cam.focalNormX - SIM.f / SIM.w) < 0.01, `focal ${cam.focalNormX}`);
  assert.ok(Math.abs(cam.cameraPosM.y - 24) < 0.2 && Math.abs(cam.cameraPosM.z - 6) < 0.2,
    `pos ${JSON.stringify(cam.cameraPosM)}`);
  assert.ok(cam.cornerRmsNorm < 1e-6);
  // Elevated ball must project UP in image (left-handed court coords trap)
  const ground = projectCourtPoint(cam, 0, -11.887, 0);
  const air = projectCourtPoint(cam, 0, -11.887, 2);
  assert.ok(air.y < ground.y, 'airborne far ball above ground point in image');
  // Far longitudinal gain >> near
  const farGain = longitudinalMetresPerNormY(cam, 0, -11.887);
  const nearGain = longitudinalMetresPerNormY(cam, 0, 11.887);
  assert.ok(farGain > 6 * nearGain, `far gain ${farGain} vs near ${nearGain}`);
});

test('image-space fit: far OUT and near IN bounce error < 1.2 m at 1.2px noise', () => {
  const cam = cameraFromCourtQuad(simQuad(), 16 / 9);
  let seed = 99;
  const rand = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648 - 0.5; };
  const cases = [
    { name: 'far out', launch: { x: 1, y: 10.5, z: 1, vx: -1, vy: -30, vz: 4.2, ts: 0 }, verdict: 'OUT' },
    { name: 'far in', launch: { x: -2, y: 9, z: 1, vx: 1, vy: -20, vz: 2.6, ts: 0 }, verdict: 'IN' },
    { name: 'near out', launch: { x: -1, y: -10.5, z: 1, vx: 1, vy: 32, vz: 4.4, ts: 0 }, verdict: 'OUT' },
  ];
  for (const { name, launch, verdict } of cases) {
    const truth = predictFlight(launch);
    let st = { ...launch };
    const samples = [];
    for (let i = 0; i < 60; i++) {
      if (i / 30 * 1000 > truth.bounce.ts) break;
      const px = simProject(st);
      samples.push({ x: px.x + rand() * 1.2 / SIM.w, y: px.y + rand() * 1.2 / SIM.h, ts: i * 1000 / 30 });
      st = propagateBall(st, 1 / 30);
    }
    const cut = Math.max(8, Math.floor(samples.length * 0.85));
    const init = { x: launch.x, y: launch.y - 1, z: 1.1, vx: launch.vx, vy: launch.vy * 0.95, vz: 1, ts: 0 };
    const fit = fitTrajectoryImage(samples.slice(0, cut), cam, init);
    assert.ok(fit, `${name} fit`);
    assert.ok(fit.rmsImageNorm < 2.5, `${name} rms ${fit.rmsImageNorm}`);
    const pred = predictFlight(fit.latest, { magnusAx: fit.magnusAx, magnusAz: fit.magnusAz });
    const err = Math.hypot(pred.bounce.point.x - truth.bounce.point.x,
                           pred.bounce.point.y - truth.bounce.point.y);
    assert.ok(err < 1.2, `${name} bounce err ${err.toFixed(2)} m`);
    const cls = classifyCourtBounce(pred.bounce.u, pred.bounce.v, {
      isServe: false, expectedSide: verdict === 'OUT' && launch.vy > 0 ? 'near' : 'far',
    });
    assert.equal(cls.verdict, verdict, `${name} verdict`);
  }
});

test('far close call defers: margin inside inflated sigma is closeCall', () => {
  // Bounce 0.2 m past far baseline with far-scale uncertainty 0.5 m
  const uv = courtMToUv({ x: 0, y: -12.09 });
  const cls = classifyCourtBounce(uv.u, uv.v, {
    isServe: false, expectedSide: 'far', uncertaintyM: 0.5,
  });
  assert.equal(cls.verdict, 'OUT');
  assert.equal(cls.closeCall, true);
  const uv2 = courtMToUv({ x: 0, y: -13.5 });
  const cls2 = classifyCourtBounce(uv2.u, uv2.v, {
    isServe: false, expectedSide: 'far', uncertaintyM: 0.5,
  });
  assert.equal(cls2.closeCall, false, 'clear far out is decisive');
});

test('overhead serve starts fresh even when a previous rally went quiet (>=2.2s)', () => {
  const e = new PointEngine({ serverSide: 'near' });
  const srv = e.onServeLaunch('near', 65, 1000);
  assert.equal(srv.length, 1);
  assert.equal(srv[0].type, 'serve_started');
  const box = courtMToUv({ x: -2, y: -3 });
  e.onBounce(box.u, box.v, 1500);
  assert.equal(e.getState().phase, 'rally');
  // Too soon (1.0s after bounce): must NOT interrupt active rally
  assert.equal(e.onServeLaunch('far', 35, 2500).length, 0);
  // Stale quiet rally (2.5s after last bounce): new overhead serve closes old rally & starts fresh!
  const fresh = e.onServeLaunch('far', 35, 4000);
  assert.equal(fresh.length, 2);
  assert.equal(fresh[0].type, 'point_end');
  assert.equal(fresh[1].type, 'serve_started');
  assert.equal(e.getState().phase, 'serve_flight');
  assert.equal(e.getState().serverSide, 'far');
  assert.equal(e.getState().rallyShots, 1);
});

test('pre-serve bounce next to server is suppressed by CourtWorldModel', () => {
  const e = new PointEngine({ serverSide: 'near' });
  e.setWorldPrediction({
    ts: 1000,
    state: 'pre_serve',
    probs: { dead: 0.15, pre_serve: 0.78, in_play: 0.07 },
    preServeBounceActive: true,
    overheadServeSide: null,
    features: [],
  });
  assert.equal(e.onServeLaunch('near', 62, 1200).length, 0);
  assert.equal(e.onBall({ u: 62, v: 97, zM: 2.0, speedMps: 15, ts: 1300 }).length, 0);
  assert.equal(e.getState().phase, 'between_points');
});

// ─── Deferred lookahead confirmation & dual-head CourtWorldModel tests ───────

test('confirmDelayMs=1200: false mid-rally OUT vetoed by fast net crossing back', () => {
  const e = new PointEngine({ serverSide: 'near', confirmDelayMs: 1200 });
  serveBall(e, 1000, 'near');
  const box = courtMToUv({ x: -2, y: -3 });
  assert.equal(e.onBounce(box.u, box.v, 1500)[0].type, 'serve_in');
  assert.equal(e.getState().phase, 'rally');

  // Tentative OUT long past far baseline — deferred, rally stays live
  const longUv = courtMToUv({ x: 0, y: -13 });
  assert.equal(e.onBounce(longUv.u, longUv.v, 2000).length, 0);
  assert.equal(e.hasPendingCall(), true);
  assert.equal(e.getState().phase, 'rally');

  // Ball crosses cleanly back toward near side at shot speed within 1.2s -> vetoes OUT!
  e.onBall({ u: 50, v: 45, zM: 1.4, speedMps: 20, ts: 2200 });
  const vetoEv = e.onBall({ u: 50, v: 64, zM: 1.3, speedMps: 20, ts: 2400 });
  assert.equal(e.hasPendingCall(), false);
  assert.equal(e.getState().phase, 'rally');
  assert.equal(vetoEv.some((ev) => ev.type === 'point_end'), false);
  // After confirm window passes, no deferred OUT fires
  assert.equal(e.onTick(3500).length, 0);
  assert.equal(e.getState().phase, 'rally');
});

test('confirmDelayMs=1200: false mid-rally NET vetoed by subsequent IN bounce', () => {
  const e = new PointEngine({ serverSide: 'near', confirmDelayMs: 1200 });
  serveBall(e, 1000, 'near');
  const box = courtMToUv({ x: -2, y: -3 });
  e.onBounce(box.u, box.v, 1500);
  assert.equal(e.getState().phase, 'rally');

  // Tentative net contact — deferred
  assert.equal(e.onNetContact(2000, false).length, 0);
  assert.equal(e.hasPendingCall(), true);

  // Genuine IN bounce 400ms later vetoes the false net call
  const inUv = courtMToUv({ x: 1, y: 5 });
  const bEv = e.onBounce(inUv.u, inUv.v, 2400);
  assert.equal(e.hasPendingCall(), false);
  assert.equal(bEv[0].type, 'bounce_in');
  assert.equal(e.getState().phase, 'rally');
  assert.equal(e.onTick(3500).length, 0);
});

test('confirmDelayMs=1200: false serve fault vetoed by return; own-side bounce does NOT veto', () => {
  // Case 1: valid fault on receiving side after approaching net -> receiver returns -> serve_in
  const e1 = new PointEngine({ serverSide: 'near', confirmDelayMs: 1200 });
  serveBall(e1, 1000, 'near');
  e1.onBall({ u: 44, v: 35, zM: 1.5, speedMps: 30, ts: 1300 }); // approached net
  const faultFar = courtMToUv({ x: -2, y: -8.5 });
  assert.equal(e1.onBounce(faultFar.u, faultFar.v, 1500).length, 0);
  assert.equal(e1.hasPendingCall(), true);
  assert.equal(e1.getState().serveNumber, 1);

  const returnInNear = courtMToUv({ x: 1, y: 5 });
  const veto = e1.onBounce(returnInNear.u, returnInNear.v, 2100);
  assert.equal(veto[0].type, 'serve_in');
  assert.equal(e1.hasPendingCall(), false);
  assert.equal(e1.getState().phase, 'rally');

  // Case 2: fault on serverSide (e.g. baseline dribble before crossing net) MUST NOT veto into rally
  const e2 = new PointEngine({ serverSide: 'near', confirmDelayMs: 1200 });
  serveBall(e2, 1000, 'near');
  const faultOwn = courtMToUv({ x: 0, y: 5 }); // on near (server) side, never approached net
  assert.equal(e2.onBounce(faultOwn.u, faultOwn.v, 1400).length, 0);
  const dribble = courtMToUv({ x: 0, y: 9 });
  const ignored = e2.onBounce(dribble.u, dribble.v, 1800);
  assert.equal(ignored[0].type, 'duplicate_bounce_ignored');
  assert.equal(e2.hasPendingCall(), true);
  // Confirms as fault after 1200ms
  const settled = e2.onTick(2650);
  assert.equal(settled[0].type, 'fault');
  assert.equal(settled[0].ts, 1400);
  assert.equal(e2.getState().serveNumber, 2);
});

test('confirmDelayMs=1200: true OUT confirms after 1200ms preserving bounce timestamp', () => {
  const score = createInitialScore('ME', 'OPP', 'me', 'best_of_3', 'singles', false);
  const e = new PointEngine({ serverSide: 'near', score, confirmDelayMs: 1200 });
  serveBall(e, 1000, 'near');
  const box = courtMToUv({ x: -2, y: -3 });
  e.onBounce(box.u, box.v, 1500);

  const longUv = courtMToUv({ x: 0, y: -13.5 });
  assert.equal(e.onBounce(longUv.u, longUv.v, 2000).length, 0);
  assert.equal(e.onTick(3100).length, 0); // still waiting at 1100ms
  const evs = e.onTick(3200);
  assert.equal(evs.length, 1);
  assert.equal(evs[0].type, 'point_end');
  assert.equal(evs[0].reason, 'out');
  assert.equal(evs[0].ts, 2000, 'preserves original bounce timestamp');
  assert.equal(e.score.pointsOpp, 1, 'far wins point on near-side miss into far out');
});

test('confirmDelayMs=1200: true serve fault confirms after 1200ms and advances to 2nd serve', () => {
  const e = new PointEngine({ serverSide: 'near', confirmDelayMs: 1200 });
  serveBall(e, 1000, 'near');
  const wide = courtMToUv({ x: 3, y: -3 });
  assert.equal(e.onBounce(wide.u, wide.v, 1600).length, 0);
  assert.equal(e.getState().serveNumber, 1);
  assert.equal(e.onTick(2700).length, 0);
  const evs = e.onTick(2800);
  assert.equal(evs.length, 1);
  assert.equal(evs[0].type, 'fault');
  assert.equal(evs[0].ts, 1600);
  assert.equal(e.getState().serveNumber, 2);
});

test('CourtWorldModel: causal vs bidirectional evaluateAt populates lookahead, cycle & recovery', () => {
  const wm = new CourtWorldModel();
  const makeAw = (ts, nearV) => ({
    ts,
    playerCount: 2,
    nearCount: 1,
    farCount: 1,
    maxPlayerSpeedMps: 1.5,
    meanPlayerSpeedMps: 1.2,
    movingPlayersCount: 2,
    overheadNear: false,
    overheadFar: false,
    bentOverNear: false,
    bentOverFar: false,
    nearBaselineStationary: false,
    farBaselineStationary: false,
    serveReadyFormation: true,
    players: [
      { side: 'near', u: 50, v: nearV, speedMps: 1.5, overhead: false, wristsBelowWaist: false, bentOver: false, poseConf: 0.5 },
      { side: 'far', u: 50, v: 20, speedMps: 1.0, overhead: false, wristsBelowWaist: false, bentOver: false, poseConf: 0.5 },
    ],
  });

  // Push 2.4s sequence: near player moves from v=98 toward ready anchor v=82 (positive recovery),
  // ball crosses the net with high speed after t=2000ms.
  let causalPred = null;
  for (let i = 0; i <= 24; i += 1) {
    const ts = 1000 + i * 100;
    const nearV = Math.max(82, 98 - i * 0.7);
    const ballV = 90 - i * 3.0;
    if (i === 10) wm.recordRacketHit(ts);
    causalPred = wm.step({
      ts,
      ballPresent: true,
      ballU: 50,
      ballV,
      ballZM: 1.5,
      awareness: makeAw(ts, nearV),
    });
  }
  assert.equal(causalPred.hasLookahead, false);
  assert.equal(causalPred.features.length, WORLD_FEATURE_NAMES.length);

  const bidir = wm.evaluateAt(2000);
  assert.ok(bidir !== null);
  assert.equal(bidir.hasLookahead, true);
  // Future lookahead features (24..29) populated from (2000, 3000]
  assert.ok(bidir.features[24] > 0.9, `fut_ball_pres_10s=${bidir.features[24]}`);
  assert.ok(bidir.features[25] > 5, `fut_ball_speed_max_10s=${bidir.features[25]}`);
  // Crossing happened around i=13..14 (t=2300..2400) inside (2000, 3000]
  assert.ok(bidir.features[26] >= 1, `fut_net_cross_10s=${bidir.features[26]}`);
  // Cyclic phase anchored at racketHit t=2000 => theta=0 => sin=0, cos=1
  assert.ok(Math.abs(bidir.features[32]) < 1e-4, `cycle_sin=${bidir.features[32]}`);
  assert.ok(Math.abs(bidir.features[33] - 1) < 1e-4, `cycle_cos=${bidir.features[33]}`);
  // Near player recovering toward v=82 => positive recovery velocity
  assert.ok(bidir.features[35] > 0.2, `recovery_toward_center_15s=${bidir.features[35]}`);
});
