# HANDOFF.md — LineJudge Live Session Context (OpenCode Pickup)

> Read [`AGENTS.md`](./AGENTS.md) first (auto-loaded by OpenCode) for architecture, port maps, and product invariants. This file captures the live state as of **2026-12-24** so you can continue immediately without re-investigating.

---

## 1. Session Snapshot

- **Date**: `2026-12-24`
- **Branch / HEAD**: `main` @ `3462822` (synced with `origin/main` before this docs commit)
- **Firebase Project**: `vijay-linejudge`
- **Live Deployments**:
  - **Web PWA**: `https://lj-tennis.web.app` and `https://vijay-linejudge.web.app` — **`3462822`**
  - **`linejudge-worker`** (`vijay@spark`, `127.0.0.1:8096`): **`c2a2963`** (`nvidia/Qwen4-35B-A3B-NVFP4` healthy)
  - **`linejudge-bridge`** (`vijay@spark`): **`ba02865`**
- **Protected Recordings on `vijay@spark` (`/app/data/recordings/` — DO NOT DELETE OR MODIFY)**:
  - `20261224_164722_tennis_1798130841553.mp4`
  - `20261224_165114_tennis_1798131074116.mp4` (source of `:50`–`:58` rally trace)
  - `20261224_193909_tennis_1798141149062.mp4`

---

## 2. Recent Commits & Invariants They Established

| Commit | Summary | Key Invariant / Decision |
|---|---|---|
| `3462822` | `fix(tracking,rally): tune 10fps serve jump, racket-hit filter, and serveBox deadzone` | Keep `excludeBoxes` unclipped (`x±0.02`, `y1-0.14`, `y2+0.01`), NO `allowLowOwnAir` override inside `excludeBoxes`, `serveBox` center deadzone `Math.abs(u - 50) >= 8` when `!this.score`, `candidateCrossings >= 1 && candidateBounceIn`, `ev.is_net` routing in `TennisCoach.tsx`, 10fps `maxJump`/`maxPredOutlier` scaling, tightened racket-hit check, dual `isFarApex` (`p2.v < 52 \|\| p2Ground.v < 52`). |
| `8f04296` | `feat(2d-map): mark every bounce numbered with IN/OUT/FAULT/NET pill and counts` | Always plot non-duplicate bounces on the 2D court map (`mergedBounces`); dead-ball gating suppresses audio shouts/scoring only. |
| `c2a2963` | `fix(point-engine,net): 3-way bounce/racket/net classifier, hide trajectory trails, sync doubles` | Separate ground bounce vs racket hit vs net hit (never call net hit `OUT`). Keep `ballTrailEnabled` default `false` and `showShotArrow={false}`. Includes `PointEngine.setCourtMode()` and `onRacketHit()`. |
| `0f2d78f` | `fix(tracking,2d): exclude neighboring courts and fix 2D bounce tracking & persistence` | Neighboring-court `excludeBoxes` + 2-tier active-court volume in both `onDeviceJudge.ts` and `tracknet.worker.ts`. |
| `ba02865` | `fix(calibration,video): 9-line single-court homography, 10fps oblique bounces, HD video quality` | Keep 9-line court overlay drawn on video (`detectCourtQuadFromRgba`, `LiveVideoBallOverlay.tsx`). HD replay quality: `36 MB` cap, `1280px` CRF 19/20/22 without forced `-r 24`; live `1080p`/`4 Mbps`. |
| `d282931` | `feat(ux): SwingVision MatchHub overhaul, thumbnails, rally trimming, strategy insights` | Replaced `ReplayLibrary.tsx` with `MatchHub.tsx`; JPEG poster thumbnails, `mode="rallies"` dead-time trimming, `strategy_insights`. Archive live camera & shared court stream links only (NOT uploaded local files). |

---

## 3. Verified Test Commands (Copy-Paste Ready)

```bash
# 1. Full standard check (26/26 Python + tsc && vite build + secret scan)
make test

# 2. Physics & point-engine suite (25/25 PASS)
#    Required on Mac Node v18.18.2 because `make test` skips native TS stripping (Node < 22)
node -e "const esbuild = require('./web/node_modules/esbuild'); esbuild.buildSync({ entryPoints: ['./web/tests/physics-point-engine.test.mjs'], bundle: true, format: 'esm', platform: 'node', outfile: '/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/physics_test_bundle.mjs', external: ['node:*'], logLevel: 'silent' });" \
  && node --test /Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/physics_test_bundle.mjs

# 3. Neighbor-court filter regression (8/8 PASS, score 0.8502)
node /Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/verify_neighbor_filter.mjs

# 4. Real 100-frame TrackNet ONNX trace on the 0:50-1:00 clip (~3.5 min on CPU WASM)
node /Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/scratch/clip_050/trace_50_60.mjs
```

---

## 4. Local Scratch Verification Assets (On This Mac)

All paths live under `/Users/vijay.parthasarathy/.gemini/antigravity-cli/brain/cb87124c-f20e-4345-b760-218dcbece823/`:

- **Real `:50`–`:58` rally clip (`10 fps`, `1920×1080` club HLS, 18s `t=48..66s` from `20261224_165114_tennis_1798131074116.mp4`)**:
  - `scratch/clip_050/clip_48_66.mp4`
  - `scratch/clip_050/contact_50_60.jpg`
  - `scratch/clip_050/trace_50_60.mjs`
- **Neighbor-court filter verification**:
  - `scratch/verify_neighbor_filter.mjs`
  - `scratch/verified_neighbor_filter.jpg`
  - `scratch/verified_court.jpg`
- **User-uploaded screenshots referenced during debugging**:
  - `.user_uploaded/uploaded_media_1798145855129.jpg` — court homography calibration (`score: 0.8478`)
  - `.user_uploaded/uploaded_media_1798148018530.jpg` — neighboring-court false `BALL` at `(0.235, 0.315)`
  - `.user_uploaded/uploaded_media_1798148793526.jpg` — net hit wrongly called `OUT`
  - `.user_uploaded/uploaded_media_1798149476882.jpg` — `:50`–`:58` rally missing serve/bounces/point

---

## 5. Active Open Debugging Leads (`:50`–`:58` Rally)

Latest trace of `clip_48_66.mp4` at **`3462822`** (`100` frames at `10 fps`, `100 ms/frame`):
- Summary: `rawHits: 79, volPass: 66, committed: 60, bounces: 1, nets: 2, rackets: 2`
- Final state: `Ready: Far 2nd Serve (Ad)` (`serveNumber: 2`, `lastPointReason: '1st Serve Fault → 2nd Serve'`) — no false `Double Fault`, and far-court bogus `RACKET(far, v=-10)` spam dropped from 4× consecutive down to 1 (`t=55.2s`).

**Known open issues to investigate next:**
1. **Scratch harness label mismatch (`trace_50_60.mjs` line 139)**:
   - The script still branches on `if (res.bounceEvent.line_name === 'net')` instead of `if (res.bounceEvent.is_net)`. (The live app in `web/src/TennisCoach.tsx` is already fixed to `if (ev.is_net)`.) Because of this, `t=53.5s` and `t=57.9s` print `NET(FAULT)` in the scratch log even for non-net `OWN_SIDE` faults.
2. **Near-left serve launch missed (`t=50.3–51.7s`)**:
   - `t=50.3–51.2s` tracked the toss/launch cleanly, `t=51.4s raw=(626,444)` was dropped across the 200ms gap, and the state stayed `ready_to_serve` instead of transitioning `ready_to_serve → serving`.
3. **Near-side bounce misclassified as `OWN_SIDE` serve fault (`t=53.5s`)**:
   - At `t=53.5s`, the ball descending from the far half (`v=47 → 70`) bounced cleanly in the near box `(u=43, v=70)`, but triggered `OWN_SIDE` serve fault (`line_name='net'`) because the tracker was still in `ready_to_serve` with `serverSide='near'` instead of `rally`.
4. **Late bounce ignored as dead ball (`t=55.7s`)**:
   - Bounce at `(68, -8)` logged `OUT` + `dead_ball_ignored` because the tracker didn't leave `ready_to_serve` until `t=55.8s`.

**Recommended next step for OpenCode:**
1. Fix `trace_50_60.mjs` to check `res.bounceEvent.is_net` (and log `ev.line_name` + `ev.reason` cleanly).
2. Inspect why `t=51.2 → 51.4 → 51.7s` dropped `t=51.4s` and didn't fire `serve_flight`.
3. Check `OWN_SIDE` fault vs rally recovery logic when a ball clearly arrives from the far half (`v=47 → 70`) before a serve was confirmed.
