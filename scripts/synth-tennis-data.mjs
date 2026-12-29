/**
 * Deterministic 3D-physics synthetic tennis trajectory generator powered by
 * `web/src/physics.ts` (`propagateBall`, `courtMToUv`, `netHeightAtM`).
 *
 * Used strictly for zero-leakage synthetic pre-training / augmentation inside
 * the TRAINING split only — validation / CV folds stay 100% real held-out data.
 *
 * Simulates realistic club-match conditions:
 *   - 10 fps (100 ms) frame sampling with 15-30% WASB dropout
 *   - +/-1.5 court-unit projection jitter
 *   - 4-player CourtAwarenessSnapshot streams (stationary baselines, walking,
 *     pre-serve dribbles with wrists below waist, active rally movement)
 */

function makeRng(seed = 20261229) {
  let s = seed >>> 0;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 0x100000000;
  };
}

function randRange(rng, lo, hi) {
  return lo + (hi - lo) * rng();
}

function makeAwareness(ts, players) {
  let nearCount = 0;
  let farCount = 0;
  let maxSpd = 0;
  let sumSpd = 0;
  let moving = 0;
  let ohNear = false;
  let ohFar = false;
  let bentNear = false;
  let bentFar = false;
  let nearBlStat = false;
  let farBlStat = false;
  let hasBl = false;

  for (const p of players) {
    if (p.side === 'near') {
      nearCount += 1;
      if (p.overhead) ohNear = true;
      if (p.bentOver) bentNear = true;
      if (p.v >= 78 && p.speedMps < 0.85 && !p.overhead) nearBlStat = true;
      if (p.v >= 76) hasBl = true;
    } else {
      farCount += 1;
      if (p.overhead) ohFar = true;
      if (p.bentOver) bentFar = true;
      if (p.v <= 22 && p.speedMps < 0.85 && !p.overhead) farBlStat = true;
      if (p.v <= 24) hasBl = true;
    }
    if (p.speedMps > maxSpd) maxSpd = p.speedMps;
    sumSpd += p.speedMps;
    if (p.speedMps >= 1.2) moving += 1;
  }

  return {
    ts,
    playerCount: players.length,
    nearCount,
    farCount,
    maxPlayerSpeedMps: Number(maxSpd.toFixed(2)),
    meanPlayerSpeedMps: Number((players.length ? sumSpd / players.length : 0).toFixed(2)),
    movingPlayersCount: moving,
    overheadNear: ohNear,
    overheadFar: ohFar,
    bentOverNear: bentNear,
    bentOverFar: bentFar,
    nearBaselineStationary: nearBlStat,
    farBaselineStationary: farBlStat,
    serveReadyFormation: hasBl && nearCount > 0 && farCount > 0,
    players,
  };
}

function makeDoublesPlayers(rng, { serverSide = 'near', mode = 'in_play', tSec = 0 }) {
  const srvNear = serverSide === 'near';
  const baseSrvV = srvNear ? randRange(rng, 92, 102) : randRange(rng, -2, 8);
  const srvU = rng() < 0.5 ? randRange(rng, 25, 45) : randRange(rng, 55, 75);
  const recvV = srvNear ? randRange(rng, 2, 14) : randRange(rng, 86, 98);
  const recvU = srvU < 50 ? randRange(rng, 58, 82) : randRange(rng, 18, 42);
  const netSrvV = srvNear ? randRange(rng, 56, 70) : randRange(rng, 30, 44);
  const netRcvV = srvNear ? randRange(rng, 30, 44) : randRange(rng, 56, 70);

  const mk = (side, u, v, speedMps, overhead = false, wristsBelowWaist = true, bentOver = false) => ({
    side,
    u: Math.max(-15, Math.min(115, u)),
    v: Math.max(-15, Math.min(115, v)),
    speedMps: Number(speedMps.toFixed(2)),
    overhead,
    wristsBelowWaist,
    bentOver,
    poseConf: 0.75,
  });

  if (mode === 'dead') {
    const walk = () => randRange(rng, 0.25, 1.35);
    const pick = rng() < 0.28;
    return [
      mk(srvNear ? 'near' : 'far', srvU + randRange(rng, -8, 8), randRange(rng, srvNear ? 65 : 12, srvNear ? 105 : 38), walk(), false, true, pick),
      mk(srvNear ? 'near' : 'far', randRange(rng, 20, 80), randRange(rng, srvNear ? 55 : 22, srvNear ? 88 : 48), walk(), false, true, false),
      mk(srvNear ? 'far' : 'near', recvU + randRange(rng, -8, 8), randRange(rng, srvNear ? 10 : 62, srvNear ? 42 : 95), walk(), false, true, false),
      mk(srvNear ? 'far' : 'near', randRange(rng, 20, 80), randRange(rng, srvNear ? 18 : 55, srvNear ? 48 : 88), walk(), false, true, false),
    ];
  }

  if (mode === 'pre_serve') {
    return [
      mk(srvNear ? 'near' : 'far', srvU, baseSrvV, randRange(rng, 0.0, 0.65), false, true, rng() < 0.12),
      mk(srvNear ? 'near' : 'far', 100 - srvU, netSrvV, randRange(rng, 0.0, 0.55), false, true, false),
      mk(srvNear ? 'far' : 'near', recvU, recvV, randRange(rng, 0.0, 0.75), false, true, false),
      mk(srvNear ? 'far' : 'near', 100 - recvU, netRcvV, randRange(rng, 0.0, 0.55), false, true, false),
    ];
  }

  // in_play: brief overhead during first 0.6s, active footwork on 1-3 players
  const isOverhead = tSec >= 0.0 && tSec <= 0.6 && rng() < 0.65;
  return [
    mk(srvNear ? 'near' : 'far', srvU + randRange(rng, -10, 10), baseSrvV + (srvNear ? -randRange(rng, 0, 12) : randRange(rng, 0, 12)), randRange(rng, 1.3, 4.2), isOverhead, !isOverhead, false),
    mk(srvNear ? 'near' : 'far', 100 - srvU + randRange(rng, -8, 8), netSrvV + randRange(rng, -6, 6), randRange(rng, 0.7, 2.8), false, false, false),
    mk(srvNear ? 'far' : 'near', recvU + randRange(rng, -14, 14), recvV + randRange(rng, -8, 8), randRange(rng, 1.5, 4.5), false, false, false),
    mk(srvNear ? 'far' : 'near', 100 - recvU + randRange(rng, -8, 8), netRcvV + randRange(rng, -6, 6), randRange(rng, 0.6, 2.6), false, false, false),
  ];
}

function simulateRallyFlight(rng, physics, { ending = 'in_play', maxShots = 6 }) {
  const { propagateBall, courtMToUv, netHeightAtM } = physics;
  const frames = [];
  const bounces = [];
  let tMs = 0;
  let hitter = rng() < 0.5 ? 'near' : 'far';
  const nShots = Math.max(2, Math.floor(randRange(rng, 2, maxShots + 0.99)));

  const startX = randRange(rng, -3.5, 3.5);
  let curX = startX;
  let curY = hitter === 'near' ? randRange(rng, 10.6, 12.2) : -randRange(rng, 10.6, 12.2);

  for (let si = 0; si < nShots; si += 1) {
    const isServe = si === 0;
    const isLast = si === nShots - 1;
    const dir = hitter === 'near' ? -1 : 1;

    let targetX;
    let targetY;
    if (isServe) {
      targetX = randRange(rng, -3.8, 3.8);
      targetY = dir * randRange(rng, 2.0, 6.0);
    } else if (isLast && ending === 'rally_out') {
      if (rng() < 0.72) {
        targetX = randRange(rng, -4.6, 4.6);
        targetY = dir * randRange(rng, 12.5, 15.8); // long past baseline
      } else {
        targetX = (rng() < 0.5 ? -1 : 1) * randRange(rng, 5.9, 8.2); // wide past doubles sideline
        targetY = dir * randRange(rng, 3.0, 11.2);
      }
    } else if (isLast && ending === 'rally_net') {
      targetX = randRange(rng, -4.2, 4.2);
      targetY = dir * 0.2;
    } else {
      targetX = randRange(rng, -4.4, 4.4);
      targetY = dir * randRange(rng, 3.0, 10.8);
    }

    const startZ = isServe ? randRange(rng, 2.4, 3.05) : randRange(rng, 0.75, 1.45);
    const speedMag = isServe ? randRange(rng, 24, 42) : randRange(rng, 16, 29);
    const dx = targetX - curX;
    const dy = targetY - curY;
    const dist = Math.max(2, Math.hypot(dx, dy));
    const flightTime = dist / speedMag;
    const magnusAz = isServe ? randRange(rng, -3.5, 0.5) : randRange(rng, -5.0, 2.5);
    let vz;
    if (isLast && ending === 'rally_net') {
      const timeToNet = Math.abs(curY) / Math.max(6, Math.abs(dy / flightTime));
      const desiredNetZ = randRange(rng, 0.25, Math.max(0.4, netHeightAtM(targetX) - 0.12));
      vz = (desiredNetZ - startZ + 0.5 * 9.81 * timeToNet * timeToNet) / Math.max(0.1, timeToNet);
    } else {
      vz = (0.05 - startZ + 0.5 * (9.81 - magnusAz) * flightTime * flightTime) / Math.max(0.12, flightTime);
    }

    let st = {
      x: curX,
      y: curY,
      z: startZ,
      vx: (dx / dist) * speedMag,
      vy: (dy / dist) * speedMag,
      vz,
      ts: tMs,
    };

    let bounced = false;
    let hitNet = false;
    const prevSign = Math.sign(st.y);

    for (let step = 0; step < 26; step += 1) {
      const uv = courtMToUv(st);
      frames.push({
        ts: Math.round(st.ts),
        u: uv.u + randRange(rng, -1.5, 1.5),
        v: uv.v + randRange(rng, -1.5, 1.5),
        zM: Math.max(0.03, st.z + randRange(rng, -0.25, 0.25)),
        side: st.y >= 0 ? 'near' : 'far',
        isNetClip: false,
      });

      const next = propagateBall(st, 0.1, 0, magnusAz);
      // Net collision check
      if (isLast && ending === 'rally_net' && Math.sign(next.y) !== prevSign) {
        const netZ = netHeightAtM(next.x);
        if (next.z <= netZ + 0.18) {
          hitNet = true;
          const netUv = courtMToUv({ x: next.x, y: -prevSign * 0.2 });
          for (let d = 0; d < Math.floor(randRange(rng, 2, 6)); d += 1) {
            frames.push({
              ts: Math.round(next.ts + d * 100),
              u: netUv.u + randRange(rng, -2.5, 2.5),
              v: 50 + prevSign * (2 + d * 1.4) + randRange(rng, -1.5, 1.5),
              zM: Math.max(0.05, netZ - d * 0.22),
              side: prevSign > 0 ? 'near' : 'far',
              isNetClip: d === 0,
            });
          }
          tMs = Math.round(next.ts + 500);
          break;
        }
      }

      if (next.z <= 0.05) {
        bounced = true;
        const bUv = courtMToUv(next);
        const isOut = isLast && ending === 'rally_out';
        const bLabel = isOut ? 'OUT' : 'IN';
        bounces.push({ ts: Math.round(next.ts), u: bUv.u, v: bUv.v, label: bLabel });
        curX = Math.max(-5.5, Math.min(5.5, next.x + randRange(rng, -0.4, 0.4)));
        curY = next.y + dir * randRange(rng, 0.8, 2.6);
        tMs = Math.round(next.ts + (isLast ? 100 : randRange(rng, 180, 420)));

        // Trailing ball motion after final bounce on OUT / WINNER
        if (isLast) {
          const tailFrames = ending === 'rally_out' ? Math.floor(randRange(rng, 3, 7)) : Math.floor(randRange(rng, 2, 5));
          let tx = next.x;
          let ty = next.y;
          for (let tf = 1; tf <= tailFrames; tf += 1) {
            tx += next.vx * 0.065;
            ty += next.vy * 0.065;
            const tUv = courtMToUv({ x: tx, y: ty });
            frames.push({
              ts: Math.round(next.ts + tf * 100),
              u: tUv.u + randRange(rng, -1.8, 1.8),
              v: tUv.v + randRange(rng, -1.8, 1.8),
              zM: Math.max(0.05, 0.25 + tf * 0.14),
              side: ty >= 0 ? 'near' : 'far',
              isNetClip: false,
            });
          }
        }
        break;
      }
      st = next;
    }

    if (hitNet || !bounced) break;
    hitter = hitter === 'near' ? 'far' : 'near';
  }

  return { frames, bounces, durationSec: Math.max(1.2, tMs / 1000) };
}

/**
 * Generates synthetic 24-feature CourtWorldModel examples using the exact
 * runtime `CourtWorldModel.step(...)` & `recordBounceIn(...)` path.
 */
export function generateSyntheticWorldExamples({ CourtWorldModel, physics, countPerClass = 70, seed = 20261229 }) {
  const rng = makeRng(seed);
  const examples = [];

  for (let c = 0; c < countPerClass; c += 1) {
    // 1. dead (walking, underarm passes, pickups)
    {
      const wm = new CourtWorldModel();
      const srvSide = rng() < 0.5 ? 'near' : 'far';
      const durFrames = 75;
      let passU = randRange(rng, 18, 82);
      let passV = srvSide === 'near' ? randRange(rng, 70, 96) : randRange(rng, 4, 30);
      const passOn = rng() < 0.55;
      const passDir = srvSide === 'near' ? -1 : 1;
      const passSpdV = randRange(rng, 1.0, 2.8); // slow underarm pass (~3-8 m/s)
      const dropout = randRange(rng, 0.2, 0.55);

      for (let fi = 0; fi < durFrames; fi += 1) {
        const ts = 10000 + fi * 100;
        const players = makeDoublesPlayers(rng, { serverSide: srvSide, mode: 'dead', tSec: fi * 0.1 });
        const aw = makeAwareness(ts, players);
        const visible = passOn && rng() > dropout;
        if (passOn) {
          passV += passDir * passSpdV;
          passU += randRange(rng, -1.0, 1.0);
        }
        const pred = wm.step({
          ts,
          ballPresent: visible && passV >= -8 && passV <= 108,
          ballU: passU + randRange(rng, -1.5, 1.5),
          ballV: passV + randRange(rng, -1.5, 1.5),
          ballZM: randRange(rng, 0.1, 1.25),
          awareness: aw,
        });
        if (fi >= 4 && fi % 2 === 0) {
          examples.push({ y: 0, feats: pred.features, synthetic: true });
        }
      }
    }

    // 2. pre_serve (stationary server bouncing ball at baseline)
    {
      const wm = new CourtWorldModel();
      const srvSide = rng() < 0.5 ? 'near' : 'far';
      const players = makeDoublesPlayers(rng, { serverSide: srvSide, mode: 'pre_serve', tSec: 0 });
      const srv = players[0];
      const durFrames = 45;
      const dropout = randRange(rng, 0.12, 0.28);

      for (let fi = 0; fi < durFrames; fi += 1) {
        const ts = 10000 + fi * 100;
        // Slight jitter for stationary players
        const framePlayers = players.map((p) => ({
          ...p,
          u: p.u + randRange(rng, -0.4, 0.4),
          v: p.v + randRange(rng, -0.4, 0.4),
          speedMps: Number(randRange(rng, 0.0, 0.55).toFixed(2)),
        }));
        const aw = makeAwareness(ts, framePlayers);
        const bouncePhase = Math.abs(Math.sin((fi * Math.PI) / randRange(rng, 5.5, 7.5)));
        const visible = rng() > dropout;
        const pred = wm.step({
          ts,
          ballPresent: visible,
          ballU: srv.u + randRange(rng, -2.2, 2.2),
          ballV: srv.v + (srvSide === 'near' ? -1 : 1) * randRange(rng, 0.5, 3.0) + randRange(rng, -1.2, 1.2),
          ballZM: 0.05 + bouncePhase * randRange(rng, 0.75, 1.25),
          awareness: aw,
        });
        if (fi >= 4 && fi % 2 === 0) {
          examples.push({ y: 1, feats: pred.features, synthetic: true });
        }
      }
    }

    // 3. in_play (3D physics serve + cross-court rally)
    {
      const wm = new CourtWorldModel();
      const srvSide = rng() < 0.5 ? 'near' : 'far';
      const ending = rng() < 0.3 ? 'rally_out' : rng() < 0.6 ? 'rally_net' : 'winner';
      const ep = simulateRallyFlight(rng, physics, { ending, maxShots: 6 });
      const dropout = randRange(rng, 0.15, 0.30);
      const bMap = new Map();
      for (const b of ep.bounces) {
        if (b.label === 'IN') bMap.set(b.ts, b);
      }

      for (let i = 0; i < ep.frames.length; i += 1) {
        const f = ep.frames[i];
        const ts = 10000 + f.ts;
        if (bMap.has(f.ts)) wm.recordBounceIn(ts);
        const players = makeDoublesPlayers(rng, { serverSide: srvSide, mode: 'in_play', tSec: f.ts / 1000 });
        const aw = makeAwareness(ts, players);
        const visible = rng() > dropout;
        const pred = wm.step({
          ts,
          ballPresent: visible,
          ballU: f.u,
          ballV: f.v,
          ballZM: f.zM,
          awareness: aw,
        });
        if (i >= 4 && i % 2 === 0) {
          examples.push({ y: 2, feats: pred.features, synthetic: true });
        }
      }
    }
  }

  return examples;
}

/**
 * Generates synthetic 11-feature RallyFeatureCollector examples for
 * `rally_out`, `rally_net`, and `winner`.
 */
export function generateSyntheticRallyExamples({ RallyFeatureCollector, physics, countPerClass = 140, seed = 20261230 }) {
  const rng = makeRng(seed);
  const CLASSES = ['rally_out', 'rally_net', 'winner'];
  const examples = [];

  for (let y = 0; y < CLASSES.length; y += 1) {
    const label = CLASSES[y];
    for (let c = 0; c < countPerClass; c += 1) {
      const ep = simulateRallyFlight(rng, physics, { ending: label, maxShots: 8 });
      const collector = new RallyFeatureCollector();
      collector.reset(10000);
      const dropout = randRange(rng, 0.15, 0.30);

      for (const f of ep.frames) {
        if (rng() <= dropout) continue;
        collector.onBall(f.u, f.v, 10000 + f.ts);
        if (f.isNetClip && rng() < 0.42) {
          collector.onNet(10000 + f.ts);
        }
      }
      for (const b of ep.bounces) {
        if (rng() < 0.85) {
          collector.onBounce(b.u, b.v, b.label, 10000 + b.ts);
        }
      }
      const endTs = 10000 + Math.round(ep.durationSec * 1000);
      const feats = collector.extractFeatures(endTs, ep.durationSec);
      examples.push({ id: `synth_${label}_${c}`, label, y, feats, synthetic: true });
    }
  }

  return examples;
}
