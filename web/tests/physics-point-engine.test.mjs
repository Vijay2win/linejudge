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
