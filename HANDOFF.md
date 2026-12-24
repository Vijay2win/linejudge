# HANDOFF.md — LineJudge Live Session Context (OpenCode Pickup)

> Read [`AGENTS.md`](./AGENTS.md) first (auto-loaded by OpenCode) for architecture, port maps, and product invariants. This file captures the live state as of **2026-12-24** so you can continue immediately without re-investigating.

---

## 1. Session Snapshot

- **Date**: `2026-12-24`
- **Branch / HEAD**: `main` (includes in-app Rally & Fault Annotator, 10fps tracking fixes, and 11 ground-truth rallies in `eval/annotations.json`)
- **Firebase Project**: `vijay-linejudge`
- **Live Deployments**:
  - **Web PWA**: `https://lj-tennis.web.app` and `https://vijay-linejudge.web.app` — deployed with in-app annotator + `10fps` tracking fixes
  - **`linejudge-worker`** (`vijay@spark`, `127.0.0.1:8096`): deployed with `rally_annotations` sidecar persistence (`nvidia/Qwen4-35B-A3B-NVFP4` healthy)
  - **`linejudge-bridge`** (`vijay@spark`): deployed with `rally_annotations` relay forwarding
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

## 5. Ground-Truth Annotations (`eval/annotations.json`) & Latest Traces

- **Saved ground-truth rallies**: **`eval/annotations.json`** now holds **11 annotated doubles rallies** from `/Users/vijay.parthasarathy/Downloads/tennis_1798131074116.mp4` (`29.2–36.6s`, `48.4–58.3s`, `76.9–81.8s`, `736.5–746.5s`, `763.9–769.8s`, `1115.5–1121.5s`, `1137.1–1145.1s`, `1180.4–1190.2s`, `1266.7–1272.1s`, `1309.1–1315.7s`, `1332.7–1348.5s`).
- **In-app Rally & Fault Annotator**: Built into LineJudge under **Settings → Video Annotator & Human Corrections** (`advancedVideoTools`, default ON), **MatchHub → Video toolbar `⚙️ Advanced ▾`** (and `⋯` menu), and **Split Watch → `Advanced ▾`**. Saves offline to `localStorage` (`linejudge.rally_annotations.v1`) and syncs to Spark archive sidecars (`rally_annotations`) via `update_stream_archive`.
- **Standalone local annotator**: `make annotate` (`scripts/annotate-server.mjs` + `tools/annotator/index.html`) streams local videos via HTTP Range at `http://127.0.0.1:8765` and writes atomically to `eval/annotations.json`.

**Latest real-clip traces (with `outlierSeed` 2-frame track switch, time-normalized `spdIn`/`spdOut`, `contDist <= 210`, `< 500ms` window, `lowFallingParallax` guard, and `ev.is_net || ev.court_side === 'net'` routing):**
- **`1:46`–`1:56` (`tennis_1798131074116.mp4`, 102 frames)**:
  - `volPass: 54/71` (up from 46; tracks full serve toss `107.5–108.3s`), `committed: 44` (up from 36), `bounces: 4`, `nets: 0`, `rackets: 1`.
  - Real bounces: `109.4s IN (70,21)` (`dead_ball_ignored`), `111.1s IN (35,70) serve_in`, `113.0s IN (75,16) bounce_in`, `114.4s IN (12,72) bounce_in`.
  - Eliminated hallucinated far serve (`112.6s`), bogus `FAULT line=net` (`113.0s`, `114.3s`), and bogus `RACKET(near)` (`111.0s`).
  - Final state: `Rally: 3 shots • → Near`.
- **`0:50`–`1:00` (`clip_48_66.mp4`, 100 frames)**:
  - `rawHits: 79, volPass: 66, committed: 60, bounces: 3, nets: 0, rackets: 2`.
  - Bounces: `53.6s IN (45,70)` (previously `NET(FAULT)`), `55.7s OUT (68,-8)`, `57.9s FAULT (17,7)`.
  - Final state: `Ready: Far 2nd Serve (Ad)` (no false `Double Fault`).

**Recommended next step for OpenCode:**
1. Run an automated eval script over all 11 annotated rallies in `eval/annotations.json` against `tennis_1798131074116.mp4` comparing predicted rally start/end, outcome, and side (`rally_out_long`, `rally_out_wide`, `rally_net`, `winner`).
2. Focus on why `t=109.4s` (`ev=dead_ball_ignored`) and `t=53.6s` (`ev=dead_ball_ignored`) landed right before the `serve_flight` transition.
