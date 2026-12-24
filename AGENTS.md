# AGENTS.md — LineJudge Architecture, Context & Engineering Guide

> **Complete project handoff & workspace guide for starting new sessions directly in `/Users/vijay.parthasarathy/Documents/workspace/linejudge`.**
>
> **OpenCode / resuming sessions:** Read [`HANDOFF.md`](./HANDOFF.md) for the latest live session state, deployed versions, recent commits, scratch verification assets, and open debugging leads (`:50`–`:58` rally trace).

**LineJudge** is a standalone, 100% local-AI-first SwingVision-style tennis line judge, live court scoreboard, and AI match coach extracted from SanaHome (`../home_automation`). All vision & coaching inference runs locally on **`vijay@spark`** (NVIDIA DGX Spark) with **zero cloud AI APIs** and **zero inbound router ports**.

---

## 1. Repository Structure

```
linejudge/
├── AGENTS.md                       # This file (auto-loaded by OpenCode — architecture, invariants, rules)
├── HANDOFF.md                      # Live session handoff (deployments, recent commits, scratch paths, open leads)
├── README.md                       # Quick-start & user operations guide
├── Makefile                        # Unified test, E2E, regression, caltennis benchmark, iOS build & deploy targets
├── firebase.json                   # Firebase Hosting (no-cache on / & /index.html) + Emulators + Firestore
├── firestore.rules                 # Strict Google OAuth allowlist for tennis_requests, sessions, chat, push
├── firestore.indexes.json          # Composite indexes for tennis_requests, tennis_live_commands, chat_messages
├── worker/                         # linejudge-worker (Docker on spark, 127.0.0.1:8096)
│   ├── app.py                      # Async HTTP API (/tennis/line-call, /analyze-session, /chat, Telegram Watch)
│   ├── tennis_coach.py             # CV bounce-frame picker, zoomed crop, Spark VLM prompts, history store
│   ├── video_stream.py             # WebM->MP4 normalizer, 10fps 3-frame-diff bounce burst, HLS archiver
│   ├── stream_resolver.py          # Public court stream / IPCamLive resolver + SSRF guard
│   ├── imaging.py                  # DetectionBox, extract_json_object, Pillow bbox & thumbnail helpers
│   ├── tests/                      # Standalone Python unit tests:
│   │                               #   test_tennis_coach.py, test_video_stream.py, test_stream_resolver.py
│   └── Dockerfile / docker-compose.yml / requirements.txt / .env.example
├── bridge/                         # linejudge-bridge (outbound Firestore <-> worker + Direct APNs HTTP/2)
│   ├── bridge.py                   # Firestore snapshot listeners, worker relay, heartbeat, ephemeral cleanup
│   ├── apns.py                     # Direct outbound APNs HTTP/2 ES256 client (sandbox & production)
│   ├── tests/test_apns.py          # APNs client unit tests
│   └── Dockerfile / docker-compose.yml / requirements.txt / .env.example
├── web/                            # Mobile-first React + TypeScript + Vite PWA
│   ├── tests/
│   │   └── physics-point-engine.test.mjs  # 25 physics, point-engine & live-wiring unit tests
│   ├── src/
│   │   ├── App.tsx                 # 4-tab shell: Court | Matches | Coach | Settings (keeps recorder mounted!)
│   │   ├── TennisCoach.tsx         # Live Court recording, Split Watch, Giant IN/OUT board, Qwen4 clips
│   │   ├── TennisVideoStudio.tsx   # Camera-aligned 2D Court Map (CourtMap2D) & studio shell
│   │   ├── LiveVideoBallOverlay.tsx # 60fps canvas overlay, 9-line court quad & draggable corner editor
│   │   ├── MatchHub.tsx            # SwingVision-style hub (replaces removed ReplayLibrary.tsx)
│   │   ├── OutCallStream.tsx       # Fault & Out key-frame evidence review feed
│   │   ├── onDeviceJudge.ts        # 9-line single-court homography, excludeBoxes, 3-way impact detector
│   │   ├── physics.ts              # v3 metric 3D fit (gravity + drag + Magnus) & image-space trajectory fit
│   │   ├── pointEngine.ts          # Point/game segmentation, dead-ball hysteresis, serve box & rally recovery
│   │   ├── liveTrajectory.ts       # Per-frame (~15 Hz) live trajectory wiring into PointEngine
│   │   ├── matchTurnTracker.ts     # Legacy-API adapter over PointEngine
│   │   ├── tracknet.worker.ts      # TrackNet FP16 ONNX WebGPU/WASM worker + 3D ROI & excludeBoxes gate
│   │   ├── tracknetClient.ts       # Zero-copy ArrayBuffer worker client
│   │   ├── person.worker.ts        # On-device person detection worker
│   │   ├── personDetectorClient.ts # Person detector worker client
│   │   ├── playerDepthTracker.ts   # Player court-depth & position tracking
│   │   ├── umpireAudio.ts          # Loud OUT / FAULT / NET audio callouts (silent on IN)
│   │   ├── videoStore.ts           # Local video storage helper
│   │   ├── tennisScore.ts          # Full tennis scoring engine (formats, Ad/No-Ad, tiebreaks, serve/point stats)
│   │   ├── ChallengeReplay.tsx     # Slow-mo (0.25x/0.5x/1x) frame-by-frame scrubber over last 10 frames
│   │   ├── CourtHeatmap.tsx        # Interactive SVG top-down shot placement & bounce map with filters
│   │   ├── CoachChat.tsx           # Dedicated Tennis AI Coach chat (synced with Watch/Telegram)
│   │   ├── SettingsView.tsx        # Centralized configuration (lens, format, scoring, callouts, push, account)
│   │   ├── settingsStore.ts        # Persistent localStorage preferences
│   │   ├── nativeBridge.ts         # WKWebView <-> Swift native bridge (Haptics, WakeLock, AVSpeech, Photos, APNs)
│   │   └── firebase.ts             # Firebase Auth/Firestore init + dev-only Emulator wiring
│   └── public/sw.js & manifest.webmanifest & models/ & ort/
├── ios/                            # Native SwiftUI iPhone App (com.linejudge.app)
│   ├── project.yml                 # XcodeGen project spec (pure Apple frameworks — zero third-party pods)
│   ├── LocalConfig.xcconfig.example
│   └── LineJudge/                  # LineJudgeApp.swift, LineJudgeWebView.swift, ContentView.swift,
│                                   # GoogleOAuthManager.swift (ASWebAuthenticationSession PKCE),
│                                   # NativeCapabilities.swift (Haptics, WakeLock, AVSpeech, Photos, Local Push),
│                                   # LineJudge.entitlements, Assets.xcassets/
└── scripts/
    ├── run-tests.sh                # Runs Python unit tests + TypeScript/Vite build + secret-leak scan
    ├── regression-video-tracker.mjs # Real-video Playwright Chrome + WebGPU + Spark regression suite
    ├── validate-caltennis.py       # Live Spark VLM benchmark on Hugging Face demalenk/caltennis (5/5 = 100%)
    ├── e2e-web-test.mjs            # Playwright + Google Chrome E2E test piping real caltennis.y4m webcam video
    ├── e2e-bridge-relay.py         # Local Firestore Emulator <-> live DGX Spark SSH-tunneled relay for E2E
    ├── deploy-worker.sh            # Syncs & builds linejudge-worker on vijay@spark
    └── deploy-bridge.sh            # Syncs & builds linejudge-bridge on vijay@spark (protects apns_key.p8)
```

---

## Physics & point segmentation (do not regress)

- `web/src/physics.ts` v3: metric 3D fit (gravity + drag k=0.021/m + fitted constant Magnus), bounce/net prediction with uncertainty, court-geometry bounce classification (serve = diagonal box only). Court metres: origin net centre, +y near baseline, +x near player's right.
- `web/src/pointEngine.ts`: point/game segmentation with dead-ball hysteresis. Between points, bounces and OUT/FAULT verdicts are ignored; points start on serve-pattern launches or confirmed rally recovery (`candidateCrossings >= 1 && candidateBounceIn`). When no live scoreboard is attached (`!this.score`), `serveBox` inference uses a center deadzone (`Math.abs(u - 50) >= 8`) so near-center serves don't flip `'deuce'` ↔ `'ad'`. Supports `PointEngine.setCourtMode()` (singles/doubles) and `onRacketHit()`. First/second serve, fault/let/double-fault, double bounce, no-return winner. `matchTurnTracker.ts` is a legacy-API adapter over it.
- Qwen4 is confirmatory; physics is the primary realtime caller. Close calls (margin within uncertainty) defer to Qwen4/replay.
- `web/src/liveTrajectory.ts`: realtime wiring — per-frame samples (court uv + calibrated `heightM` from `OnDeviceLineJudge`, only when calibration locked) are buffered every frame via `MatchTurnTracker.onBallSample` and fitted at most every 66 ms (~15 Hz) while a point is in play; predicted bounce/uncertainty/net clearance arm `PointEngine.onPrediction` for close-call deferral, net warning, and decisive-only missed-bounce recovery. Between points nothing is fitted/armed (dead balls cannot produce prediction-driven calls); no height = no metric prediction. Diagnostics: `window.__lineJudgePerf.prediction{,Stats}`.
- Tests: `node --test web/tests/physics-point-engine.test.mjs`, wired into `scripts/run-tests.sh`.

## 2. Implemented Features & Product Decisions (Do NOT Regress)

1. **Direct Painted-Line Bounce Judging (NO Slow Court Auto-Mapping)**:
   - Early experiments with VLM court-line auto-mapping took 20–40s and weren't needed because the painted white lines are already visible in every frame.
   - Instead, `tennis_coach.py` uses a **~75ms Pillow CV bounce-frame picker (`select_bounce_frame_and_crop`)** that finds the yellow ball motion apex, generates a **480px zoomed close-up crop**, and sends 2 images (full bounce frame + zoomed crop) to local Spark VLM with `reasoning_effort: "minimal"`.
   - Validated **5/5 (100%)** against real fence-mounted 1080p match footage from Hugging Face [`demalenk/caltennis`](https://huggingface.co/datasets/demalenk/caltennis) (3 `IN`, 1 `OUT` past baseline, 1 `UNCLEAR` between points).
2. **Front-Camera Giant Always-On `IN` / `OUT` Court Display**:
   - Hang iPhone on the fence facing the player using Front Camera for a giant readable **IN / OUT** verdict + live score + audible `AVSpeechSynthesizer` callouts (configured with `.playback` audio session so callouts play loudly even when the iPhone hardware silent switch is ON).
   - Back Camera mode supports wide video recording + Apple Watch line calls.
3. **Full SwingVision Feature Set**:
   - **Live Scoreboard** (`tennisScore.ts`): Singles/Doubles, `Best of 3`, `Single Set`, `Pro Set (8)`, `10-pt Tiebreak`, `Practice`, Standard Ad vs No-Ad, Aces, 1st/2nd Serve Faults, Winners, Unforced Errors, Undo stack, Reset Game / Reset Set / Redo Match, Swap Ends, Server toggle, pulsing red REC indicator across tabs.
   - **Challenge Replay** (`ChallengeReplay.tsx`): Slow-mo (`0.25x` / `0.5x` / `1x`) scrubber over the last 10 rolling frames.
   - **Recorded Match Offline Analysis (`📊 Matches`)**: Strictly grounded in matches you actually recorded (separate arbitrary video upload was intentionally removed). Includes recorded `<video>` replay with `0.25x`/`0.5x`/`1x`/`1.5x` slow-mo, Auto-Cut **Highlight Reel**, Save to iPhone Photos (`PHPhotoLibrary`), Shot Speeds & Breakdown, Serve Stats, interactive SVG **Court Placement Heatmap** (`CourtHeatmap.tsx`), tap-to-jump Highlight/Lowlight thumbnails, Multi-Session Progress Trends, and Drills.
4. **Native iOS Bottom Tab Bar & Centralized Settings**:
   - Keep the **native iOS 4-tab bottom bar** (`🎾 Court | 📊 Matches | 💬 Coach | ⚙️ Settings`). The user explicitly rejected a right-side floating menu rail — never re-introduce a side menu.
   - All configuration (Camera Lens, Court Mode, Match Format, Deuce Scoring, Auto Line Calling, Voice Callouts, Player Names, Notifications, Spark Status, Sign Out) lives cleanly in **Settings** (`SettingsView.tsx` + `settingsStore.ts`), with a compact summary chip + `⚙️ Configure` jump button on the idle Court screen.
5. **Keep Recorder Mounted Across Tab Switches**:
   - `App.tsx` keeps `<TennisCoach>` mounted with `display: none` whenever `tennisRec.active` is true so switching to `Coach` or `Settings` mid-match NEVER drops the camera `MediaStream` or `MediaRecorder`.
6. **9-Line Court Overlay ON, Ball Trajectory/Shot Arrows OFF by Default**:
   - Keep the 9-line single-court homography overlay drawn on video (`detectCourtQuadFromRgba`, `LiveVideoBallOverlay.tsx`) — the user explicitly approved court lines on video.
   - Keep ball trajectory / shot arrows **OFF by default** (`ballTrailEnabled` default `false`, `showShotArrow={false}`).
7. **Neighboring-Court Rejection (`excludeBoxes` + 2-Tier Active-Court Volume)**:
   - Both `isPointInActiveCourtVolume` (`web/src/onDeviceJudge.ts`) and `isInActiveCourtVolume` (`web/src/tracknet.worker.ts`) mirror the same `excludeBoxes` + Tier-1 airspace drops (`[0.03, 0.07, 0.11, 0.15]`, `ny01 >= farTopY - 0.18`).
   - Do **NOT** clip `excludeBoxes` with `ownEdgeLimit` in `detectCourtQuadFromRgba` (uncovers adjacent courts) and do **NOT** add an `allowLowOwnAir` override inside `excludeBoxes` (causes neighbor-court regressions).
8. **Always Plot Non-Duplicate Bounces on the 2D Court Map**:
   - Dead-ball gating suppresses **audio shouts and scoring only** — it must NOT hide bounces on the 2D map. Keep unified numbered `mergedBounces` with `IN` / `OUT` / `FAULT` / `NET` pills and live header breakdown counts.
9. **3-Way Impact Separation (Ground Bounce vs Racket Hit vs Net Hit)**:
   - Never call a net hit `OUT`. Route net events via `ev.is_net` (NOT `ev.line_name === 'net'`) in `TennisCoach.tsx` so `OWN_SIDE` serve faults aren't misrouted to `onNetContact`.
   - Preserve tightened racket-hit detection (`allInsideDepth` for `isDepthReversal`, plus `isVecReversalAccel`) and dual `isFarApex` check (`p2.v < 52 || p2Ground.v < 52`) in `onDeviceJudge.ts`.
10. **Video Archiving Policy & `MatchHub.tsx`**:
    - Archive **live camera** and **shared court stream links** only — do **NOT** archive uploaded local video files.
    - Keep HD replay quality (`36 MB` cap, `1280px` CRF 19/20/22 without forced `-r 24`; live recording `1080p` / `4 Mbps`), JPEG poster thumbnails, delete/replay/analyze, rally-trimmed playback (`mode="rallies"`), and `MatchHub.tsx` (old `ReplayLibrary.tsx` was intentionally removed).

---

## 3. Host Environment & Port Map (`vijay@spark`, `10.0.0.6`)

**CRITICAL — `vijay@spark` (NVIDIA DGX Spark, `aarch64` / GB10, 121 GiB unified RAM) also runs SanaHome and other services. NEVER collide with occupied ports:**

| Port | Owner | Notes |
|---|---|---|
| `8000` (TCP) | `qwen` (local SGLang VLM) | Shared local multimodal VLM (`nvidia/Qwen4-35B-A3B-NVFP4` active) |
| `4000` (TCP) | LiteLLM | Existing LLM proxy — do not disturb |
| `8888`, `8889` (TCP) | `trading_agent` (`uvicorn`) | **NEVER bind TCP 8888 or 8889!** |
| `8123` (TCP) | `homeassistant` | SanaHome Home Assistant |
| `5080`, `1984`, `8554` (TCP) | `wyze-bridge-v2` | SanaHome Wyze camera bridge |
| `8095` (TCP, `127.0.0.1`) | `wyze-vision-worker` | SanaHome security worker |
| **`8096` (TCP, `127.0.0.1`)** | **`linejudge-worker`** | **Dedicated LineJudge local API & Spark VLM worker** |

**Protected user recordings on `vijay@spark` (`/app/data/recordings/` inside `linejudge-worker`):**
- **DO NOT DELETE OR MODIFY** these 3 real match recordings:
  - `20261224_164722_tennis_1798130841553.mp4`
  - `20261224_165114_tennis_1798131074116.mp4` (source of `:50`–`:58` rally trace clip)
  - `20261224_193909_tennis_1798141149062.mp4`

---

## 4. Security, AI & Toolchain Invariants

1. **Zero Inbound Router Ports**: All cloud traffic (`linejudge-bridge` ↔ Firestore, Direct APNs HTTP/2 to `api.push.apple.com`, optional Telegram Watch bot) is strictly **outbound-only** from `spark`.
2. **Never Commit Secrets**: `.env`, `secrets/`, `*.p8`, `service-account.json`, `.firebaserc`, `ios/LocalConfig.xcconfig`, `ios/LineJudge/GoogleService-Info.plist` are gitignored and enforced by `make check-secrets`.
3. **Local Spark VLM Constraints (`Inkling-2-Mini`)**:
   - Keep `SPARK_VLM_MAX_TOKENS >= 4096` (reasoning tokens count against `max_tokens`) and preserve retry if `content` is empty.
   - `_parse_court_xy` must preserve `0..1` float auto-scaling (`<= 1.0` → `* 100`) because `Inkling-2-Mini` occasionally outputs unit floats instead of `0..100`.
4. **Firestore Payload Hygiene**:
   - Preserve `sanitizeFramesForFirestore()` in `TennisCoach.tsx` — strips `undefined` fields (Firestore `addDoc` throws `Unsupported field value: undefined`) and caps frame payloads at `760 KB` (well under Firestore's 1 MiB document limit).
5. **No Stale Web Caching on iOS WKWebView**:
   - Preserve `Cache-Control: no-cache, no-store, must-revalidate` on BOTH `/` and `/index.html` in `firebase.json`, `cache: 'no-store'` on navigations in `web/public/sw.js`, and `.reloadIgnoringLocalCacheData` in `LineJudgeWebView.swift`.
6. **Local Mac Development Environment**:
   - **Node**: `v18.18.2` (`npm 10.2.5`) — keep `playwright-core` pinned to `1.49.1` (last Node 18 LTS release; `1.50+` requires Node 20+). Note that `make test` skips native TS type-stripping on Node < 22, so run the 25 physics/point-engine tests manually via `esbuild`:
     ```bash
     node -e "const esbuild = require('./web/node_modules/esbuild'); esbuild.buildSync({ entryPoints: ['./web/tests/physics-point-engine.test.mjs'], bundle: true, format: 'esm', platform: 'node', outfile: '/tmp/physics_test_bundle.mjs', external: ['node:*'], logLevel: 'silent' });" && node --test /tmp/physics_test_bundle.mjs
     ```
   - **Java**: Default `java` is JDK 15, while OpenJDK 21 & 23 are installed — Firebase Emulators require JDK 21 (`JAVA_HOME=$(/usr/libexec/java_home -v 21)`, handled automatically in `scripts/e2e-web-test.mjs`).
   - **Browser & Video**: `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome` + `/usr/local/bin/ffmpeg` are installed; `make test-e2e` pipes a 20s `demalenk/caltennis` clip (`caltennis.y4m`) into Chrome's webcam and runs against Firebase Auth/Firestore Emulators + SSH-tunneled live Spark VLM.
   - **Python**: Mac host `python3` does NOT have `PIL`, `httpx`, `PyJWT`, or `cryptography` installed (only Docker containers on `spark` do). Keep unit tests runnable on Mac host Python without optional deps. Avoid backslashes inside f-strings when writing ad-hoc SSH one-liners to `vijay@spark`.
   - **Git / SSH**: Global git config has `commit.gpgsign = true`; use `git commit --no-gpg-sign` when GPG signing agent is unavailable. The `/bin/bash: /usr/local/bin/sft: No such file or directory` warning during SSH / `git push` is benign.
7. **iOS Signing & Push Notifications (`ios/`)**:
   - Xcode 27.2 + `/usr/local/bin/xcodegen` installed.
   - Local signing identity: `"Apple Development: vijay2win@me.com (BCXH2M6SUP)"`, Team ID: **`7W8H9626ZT`**.
   - **Important**: `7W8H9626ZT` is currently a **free Personal Team**, which Apple blocks from provisioning the `aps-environment` Push Notifications capability. Therefore `CODE_SIGN_ENTITLEMENTS` in `ios/project.yml` is driven by `$(LINEJUDGE_ENTITLEMENTS)` in gitignored `ios/LocalConfig.xcconfig` (unset by default so physical iPhone builds succeed immediately with in-app local notifications; uncomment `LINEJUDGE_ENTITLEMENTS = LineJudge/LineJudge.entitlements` once enrolled in the paid $99/yr Apple Developer Program + add `bridge/secrets/apns_key.p8`).

---

## 5. Current Status & Live Deployment

**Live production state (see [`HANDOFF.md`](./HANDOFF.md) for commit-by-commit context & open debugging leads):**
- **Firebase project**: `vijay-linejudge`
- **Live Web PWA**: `https://lj-tennis.web.app` and `https://vijay-linejudge.web.app` (deployed at **`3462822`**)
- **`linejudge-worker` (`vijay@spark`, `127.0.0.1:8096`)**: deployed at **`c2a2963`** (`nvidia/Qwen4-35B-A3B-NVFP4` healthy)
- **`linejudge-bridge` (`vijay@spark`)**: deployed at **`ba02865`**
- **Verified checks at `3462822`**:
  - `make test`: **26/26** Python unit tests + `tsc && vite build` + secret scan **PASS**
  - `physics-point-engine.test.mjs` (bundled via `esbuild` + `node --test`): **25/25 PASS**
  - `verify_neighbor_filter.mjs` (on `uploaded_media_1798148018530.jpg`): **8/8 PASS** (`ALL_PASS: true`, score `0.8502`)
- **Open work**: See [`HANDOFF.md`](./HANDOFF.md) for the active `:50`–`:58` rally trace debugging leads on `20261224_165114_tennis_1798131074116.mp4` (`10 fps` HLS).

**Remaining optional setup (paid Apple push / simulator):**
- `7W8H9626ZT` is a free Personal Team; once enrolled in the paid Apple Developer Program, add `bridge/secrets/apns_key.p8` and uncomment `LINEJUDGE_ENTITLEMENTS = LineJudge/LineJudge.entitlements` in gitignored `ios/LocalConfig.xcconfig`.
- Run `make ios-open` and hit ▶ Run to install `LineJudge` onto a physical iPhone.
