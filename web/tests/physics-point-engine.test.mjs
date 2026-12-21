// Synthetic-physics + point-segmentation tests.
// Run: node --test web/tests/physics-point-engine.test.mjs
// (Node >= 22 type-stripping imports the .ts sources directly; no install.)
import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  COURT, propagateBall, predictFlight, fitTrajectory3D,
  classifyCourtBounce, courtMToUv, netHeightAtM,
} from '../src/physics.ts';
import { PointEngine } from '../src/pointEngine.ts';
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
