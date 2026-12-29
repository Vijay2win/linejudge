# HANDOFF.md — LineJudge Live Session Context (OpenCode Pickup)

> Read [`AGENTS.md`](./AGENTS.md) first (auto-loaded by OpenCode) for architecture, port maps, and product invariants. This file captures the live state as of **2026-12-24** so you can continue immediately without re-investigating.

---

## 1. Session Snapshot

- **Date**: `2026-12-28`
- **Branch / HEAD**: `main` (includes guided Review Queue annotator UI, 56 human-verified rallies in `eval/annotations.json`, overhead-serve vs. floor-pass filter, silent `serve_flight` expiry, and 3-class in-rally ML outcome classifier `web/src/rallyOutcomeModel.ts`)
- **Firebase Project**: `vijay-linejudge`
- **Live Deployments**:
  - **Web PWA**: `https://lj-tennis.web.app` and `https://vijay-linejudge.web.app` — deployed with guided Review Queue modal, overhead serve filter, silent `serve_flight` expiry, and 3-class ML outcome classifier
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

- **Saved ground-truth rallies**: **`eval/annotations.json`** now holds **56 human-verified doubles rallies** (`0` drafts left, `0:29`–`22:50`, median `6.1s`) from `/Users/vijay.parthasarathy/Downloads/tennis_1798131074116.mp4` (`winner: 15`, `rally_net: 11`, `rally_out_long: 8`, `serve_fault_net: 7`, `serve_fault_long: 4`, `rally_out_wide: 3`, `double_fault: 3`, `serve_fault_wide: 2`, `other: 2`, `double_bounce: 1`).
- **Guided Review Queue**: Both `tools/annotator/index.html` (`make annotate` at `http://127.0.0.1:8765`) and `web/src/RallyAnnotatorModal.tsx` now default to **✨ Review Drafts** (auto-loop one clip → `👍 Good [Y]` / `👎 Bad — Fix [N]` / `🗑️ Not a rally [X]` / `↩ Undo [Z]` + overlap cleanup) with **📝 Manual / All** preserved.
- **Model upgrade — WASB HRNet (`web/public/models/wasb_tennis.onnx`, `4.9 MB`, `512×288`)**:
  - Replaced `20 MB` `tracknet_384x224_fp16.onnx` (`4.1×` smaller, `98–149 ms/f` on Metal WebGPU, RGB ImageNet-normalized `[t-2, t-1, t]`, output channel `2`).
  - Head-to-head on 22 hardest rallies (`11 rally_out + 11 rally_net`): raw ball hit rate **`54.9% → 76.0%`**, court-volume pass rate **`47.3% → 72.4%`**, precision inside court vol. **`86.0% → 95.3%`**, final `2.5s` of `rally_out` **`61.2% → 79.7%`**, far-side bounces **`40 → 65 (+63%)`**, `rally_out` match **`3/11 → 5/11 (+67%)`**.
  - Full 56-rally apples-to-apples (`minPk=0.50`, `056f5c9`): **`243` bounces (`129` far!)**, **`22` net hits**, **`11/16` serve faults**, **`5/11` `rally_out`**, **`24/56 (43%)`** match (rules-only rose **`22/56 → 24/56`**; `starts: 51/56`, `11/11` `rally_out` starts), initial 3-class ML `LOOCV: 17/38 (44.7%)`.
  - **Tuned WASB + root-bug fixes (current HEAD)**:
    - Raised WASB `minPeak` consistently (`0.56` far / `0.62` near) in `tracknet.worker.ts`, `eval-annotations.mjs`, `train-rally-classifier.mjs`, and `auto-annotate-video.mjs`.
    - Fixed Bug A (`this.lastBounceAt = now` on `racketHit` in `onDeviceJudge.ts` to stop `100ms` phantom own-side bounces).
    - Fixed Bug B (`dtSincePrevBounce >= 1300` in `pointEngine.ts` `OWN_SIDE` branch so occluded cross-court returns don't kill rallies as `own_side`), plus stationary baseline `double_bounce` guard (`(v <= 4 || v >= 96) && dt < 1300 && distM <= 1.4`) and marginal-OUT recovery (`lastMarginalOutAtMs < 2600`).
    - Fixed Bug C (in-rally grazing-line tolerance `signedDistFt <= 2.3` ft / `~0.70m` for `!isServe` only, clamping `court_xy` inside court so `PointEngine` never contradicts `IN`).
    - **56-rally eval**: **`26/56 (46%)`** outcome match (**all-time best**), `serve_fault: 12/16 (75%)`, `rally_out: 5/11` (early ends `3 → 1`), `rally_net: 3/11`, `winner: 5/15`, `double_bounce: 1/1`, `starts: 51/56`, `ends: 46/56`, `wrong_outcome: 16 → 11`, `false_early_end: 17 → 14` (`10` real non-fault + `4` true `serve_fault`s with long GT windows).
    - **Retrained 3-class in-rally ML model (`web/src/rallyOutcomeModel.ts`, `reg=1.00`, `synthW=0.00`)**: **`LOOCV: 22/38 (57.9%), macroRec=61.0%`** (**new all-time best**, up from `21/38 = 55.3%`; `rally_net` recall `82%`, `rally_out` recall `64%`, `winner` recall `38%`).
  - **4-Player Temporal Court-Awareness World Model (`web/src/courtWorldModel.ts` + `scripts/train-court-world-model.mjs` + `scripts/synth-tennis-data.mjs`)**:
    - Benchmarked `yolov8n-pose`, `yolo11n-pose`, and `yolo11s-pose` on real frame `t=52s` — all COCO-Pose models missed 3/4 players (`1.0%` `>=2` players), whereas **`yolov8n_person.onnx` (`6.1 MB`) hit `100.0%` `>=2` players (`29.9 ms/f`, `0` NaNs)** across all `3,159` rally frames.
    - Added universal **relative-stature pose cues** (`overhead`, `bentOver`, `wristsBelowWaist`) + player velocity (`speedMps`) + `CourtAwarenessSnapshot` in `playerDepthTracker.ts` for **all 4 players (near & far)**.
    - Built 24-feature pure-TS causal world model (`24 → 16 ReLU → 3 Softmax`, `<0.1 ms/step`, 100% train/runtime parity) classifying `dead | pre_serve | in_play`.
    - **Zero-leakage synthetic 3D-physics pre-training ablation (`scripts/synth-tennis-data.mjs`)**:
      - `RallyOutcomeModel`: synthetic episodes dropped LOOCV (`39.5–52.6%`), so kept pure real data with `reg=1.00` (**`22/38 = 57.9%`**).
      - `CourtWorldModel`: `synthW=0.12` raised `ROC-AUC` (`0.7598 → 0.7762`) and `in_play` recall (`73.0% → 79.3%`), **but** lowered `dead` recall (`64.5% → 60.1%`), doubling dead-ball false starts (`5 → 10`); kept the cleaner real-only `2e73744` weights.
    - **5-fold chronological block CV (`N=3,543`, 56 rallies + 15 verified-dead 10s clips inside `0–1369.8s`)**: `3-class: 68.9%`, `IN_PLAY vs DEAD/PRE_SERVE: 70.6%`, **`ROC-AUC: 0.7598`** (`in_play` recall `73.0%`, `dead` `64.5%`, `pre_serve` `59.8%`).
    - **Dead-ball / pre-serve false-alarm check (`15 × 10s = 150s`)**: False starts **`12 → 5` (-58%)**, False FAULTs **`7 → 3` (-57%)**, False OUTs **`0`**.
    - **56-rally eval with world model**: `starts: 50/56` (`serve_started: 36 → 39`, `avg Δ: 2.17s → 1.87s`), `wrong_outcome: 11 → 8`, `outcome match: 25/56` (rules+ML).
    - **Unseen cross-match generalization (`scripts/eval-unseen-matches.mjs`, `240s` total)**:
      - `tennis_1798131074116` unseen 2nd half (`1440–2840s`, empty/post-match court, `calib=0.9301`, `>=2` players `13.8%`): **`0` false starts, `0` false bounces, `0` false nets, `0` false OUTs, `0` false FAULTs**.
      - `tennis_1798141149062` unseen evening match (`1920×1086`, `80–1000s`, `calib=0.9375`, `excludeBoxes=2`, `>=2` players **`100.0%`**, WASB hit rate **`73.4%`**): `useWM=true` kept **`6/6` real `serve_started`**, cut spurious `rally_confirmed` **`4 → 2`** (`starts: 10 → 8`), cut false faults **`3 → 1` (-67%)**, `bounces: 35` (`far=17, near=18`), `nets: 2`, `outs: 0`.
  - **Clean Match Commentary, Draggable Floating Window, Timeline Pins & Fresh Overhead Serve Reset (`c463fa7`)**:
    - Removed noisy `RACKET`, `IDLE`, mid-rally `bounce_in`, and `Racket hit` rows from the play-by-play log; rewrote `syncTurnTransitionAndLog` as natural sports commentary (`SERVE`, `RALLY`, `FAULT`, `DBL FAULT`, `LET`, `OUT`, `NET`, `2× BOUNCE`, `WINNER`, `POINT END`) with fixed point numbers (`endedPtNum = pointNumber - 1`).
    - Added a draggable glassmorphic **💬 Commentary** floating window in `TennisVideoStudio.tsx` (`+` toggle in both HUD and normal header) and clickable color-coded timeline pins on BOTH the video scrubber (`live-scrub-pin`) and waveform bar (`studio-wave-pin`).
    - Enabled fresh overhead serve starts even after quiet/stale serves (`>=1.6s`) or quiet rallies (`>=2.2s`), and suppressed baseline pre-serve dribble bounces (`<=2.6m` from stationary baseline player).
    - Verified: `serve_started: 39 → 41`, `false_early_end: 15 → 14`, dead-ball false FAULTs **`3 → 2`**, false starts **`5`**, false OUTs **`0`**, `physics-point-engine.test.mjs` **27/27 PASS**.
- **Overhead-serve filter & 3-class ML outcome classifier (`web/src/rallyOutcomeModel.ts` + `scripts/train-rally-classifier.mjs`)**:
  - Full 23-min continuous (`0..1393s`, 56 GT rallies, TrackNetV2 baseline): overhead serve FPs **`19 → 5` (-74%)**, total FPs **`24 → 10` (-58%)**, emitted segments **`95 → 72`**, continuous recall **`47/56`**.
  - Wired into `MatchTurnTracker` to refine **only** uncertain `rally_timeout` endings (`confidence >= 0.42`).
- **Verified checks**: `make test` (**26/26** Python + `tsc && vite build` + secret scan), `physics-point-engine.test.mjs` (**25/25**), `verify_neighbor_filter.mjs` (**8/8**, score `0.8502`).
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
