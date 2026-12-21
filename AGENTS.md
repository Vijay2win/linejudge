# AGENTS.md — LineJudge Architecture, Context & Engineering Guide

> **Complete project handoff & workspace guide for starting new sessions directly in `/Users/vijay.parthasarathy/Documents/workspace/linejudge`.**

**LineJudge** is a standalone, 100% local-AI-first SwingVision-style tennis line judge, live court scoreboard, and AI match coach extracted from SanaHome (`../home_automation`). All vision & coaching inference runs locally on **`vijay@spark`** (NVIDIA DGX Spark) with **zero cloud AI APIs** and **zero inbound router ports**.

---

## 1. Repository Structure

```
linejudge/
├── AGENTS.md                       # This file (complete context, architecture, invariants, setup)
├── README.md                       # Quick-start & user operations guide
├── Makefile                        # Unified test, E2E, caltennis benchmark, iOS build & deploy targets
├── firebase.json                   # Firebase Hosting (no-cache on / & /index.html) + Emulators + Firestore
├── firestore.rules                 # Strict Google OAuth allowlist for tennis_requests, sessions, chat, push
├── firestore.indexes.json          # Composite indexes for tennis_requests, tennis_live_commands, chat_messages
├── worker/                         # linejudge-worker (Docker on spark, 127.0.0.1:8096)
│   ├── app.py                      # Async HTTP API (/tennis/line-call, /analyze-session, /chat, Telegram Watch)
│   ├── tennis_coach.py             # CV bounce-frame picker, zoomed crop, Spark VLM prompts, history store
│   ├── imaging.py                  # DetectionBox, extract_json_object, Pillow bbox & thumbnail helpers
│   ├── tests/test_tennis_coach.py  # Standalone Python unit tests
│   ├── Dockerfile / docker-compose.yml / requirements.txt / .env.example
├── bridge/                         # linejudge-bridge (outbound Firestore <-> worker + Direct APNs HTTP/2)
│   ├── bridge.py                   # Firestore snapshot listeners, worker relay, heartbeat, ephemeral cleanup
│   ├── apns.py                     # Direct outbound APNs HTTP/2 ES256 client (sandbox & production)
│   ├── tests/test_apns.py          # APNs client unit tests
│   ├── Dockerfile / docker-compose.yml / requirements.txt / .env.example
├── web/                            # Mobile-first React + TypeScript + Vite PWA
│   ├── src/App.tsx                 # 4-tab shell: Court | Matches | Coach | Settings (keeps recorder mounted!)
│   ├── src/TennisCoach.tsx         # Live Court recording, Giant IN/OUT board, scoreboard, Offline Analysis
│   ├── src/tennisScore.ts          # Full tennis scoring engine (formats, Ad/No-Ad, tiebreaks, serve/point stats)
│   ├── src/ChallengeReplay.tsx     # Slow-mo (0.25x/0.5x/1x) frame-by-frame scrubber over last 10 frames
│   ├── src/CourtHeatmap.tsx        # Interactive SVG top-down shot placement & bounce map with filters
│   ├── src/CoachChat.tsx           # Dedicated Tennis AI Coach chat (synced with Watch/Telegram)
│   ├── src/SettingsView.tsx        # Centralized configuration (lens, format, scoring, callouts, push, account)
│   ├── src/settingsStore.ts        # Persistent localStorage preferences
│   ├── src/nativeBridge.ts         # WKWebView <-> Swift native bridge (Haptics, WakeLock, AVSpeech, Photos, APNs)
│   ├── src/firebase.ts             # Firebase Auth/Firestore init + dev-only Emulator wiring
│   └── public/sw.js & manifest.webmanifest
├── ios/                            # Native SwiftUI iPhone App (com.linejudge.app)
│   ├── project.yml                 # XcodeGen project spec (pure Apple frameworks — zero third-party pods)
│   ├── LocalConfig.xcconfig.example
│   └── LineJudge/                  # LineJudgeApp.swift, LineJudgeWebView.swift, ContentView.swift,
│                                   # GoogleOAuthManager.swift (ASWebAuthenticationSession PKCE),
│                                   # NativeCapabilities.swift (Haptics, WakeLock, AVSpeech, Photos, Local Push),
│                                   # LineJudge.entitlements, Assets.xcassets/
└── scripts/
    ├── run-tests.sh                # Runs Python unit tests + TypeScript/Vite build + secret-leak scan
    ├── validate-caltennis.py       # Live Spark VLM benchmark on Hugging Face demalenk/caltennis (5/5 = 100%)
    ├── e2e-web-test.mjs            # Playwright + Google Chrome E2E test piping real caltennis.y4m webcam video
    ├── e2e-bridge-relay.py         # Local Firestore Emulator <-> live DGX Spark SSH-tunneled relay for E2E
    ├── deploy-worker.sh            # Syncs & builds linejudge-worker on vijay@spark
    └── deploy-bridge.sh            # Syncs & builds linejudge-bridge on vijay@spark (protects apns_key.p8)
```

---

## Physics & point segmentation (do not regress)

- `web/src/physics.ts` v3: metric 3D fit (gravity + drag k=0.021/m + fitted constant Magnus), bounce/net prediction with uncertainty, court-geometry bounce classification (serve = diagonal box only). Court metres: origin net centre, +y near baseline, +x near player's right.
- `web/src/pointEngine.ts`: point/game segmentation with dead-ball hysteresis. Between points, bounces and OUT/FAULT verdicts are ignored; points start on serve-pattern launches or confirmed two-crossing rally recovery. First/second serve, fault/let/double-fault, double bounce, no-return winner. `matchTurnTracker.ts` is a legacy-API adapter over it.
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

---

## 3. Host Environment & Port Map (`vijay@spark`, `10.0.0.6`)

**CRITICAL — `vijay@spark` (NVIDIA DGX Spark, `aarch64` / GB10, 121 GiB unified RAM) also runs SanaHome and other services. NEVER collide with occupied ports:**

| Port | Owner | Notes |
|---|---|---|
| `8000` (TCP) | `qwen` (`lmsysorg/sglang:inkling-2-mini`) | Shared local multimodal VLM (`thinkingmachines/Inkling-2-Mini`, `--reasoning-parser inkling --enable-multimodal`) |
| `4000` (TCP) | LiteLLM | Existing LLM proxy — do not disturb |
| `8888`, `8889` (TCP) | `trading_agent` (`uvicorn`) | **NEVER bind TCP 8888 or 8889!** |
| `8123` (TCP) | `homeassistant` | SanaHome Home Assistant |
| `5080`, `1984`, `8554` (TCP) | `wyze-bridge-v2` | SanaHome Wyze camera bridge |
| `8095` (TCP, `127.0.0.1`) | `wyze-vision-worker` | SanaHome security worker |
| **`8096` (TCP, `127.0.0.1`)** | **`linejudge-worker`** | **Dedicated LineJudge local API & Spark VLM worker** |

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
   - **Node**: `v18.18.2` (`npm 10.2.5`) — keep `playwright-core` pinned to `1.49.1` (last Node 18 LTS release; `1.50+` requires Node 20+).
   - **Java**: Default `java` is JDK 15, while OpenJDK 21 & 23 are installed — Firebase Emulators require JDK 21 (`JAVA_HOME=$(/usr/libexec/java_home -v 21)`, handled automatically in `scripts/e2e-web-test.mjs`).
   - **Browser & Video**: `/Applications/Google Chrome.app/Contents/MacOS/Google Chrome` + `/usr/local/bin/ffmpeg` are installed; `make test-e2e` pipes a 20s `demalenk/caltennis` clip (`caltennis.y4m`) into Chrome's webcam and runs against Firebase Auth/Firestore Emulators + SSH-tunneled live Spark VLM.
   - **Python**: Mac host `python3` does NOT have `PIL`, `httpx`, `PyJWT`, or `cryptography` installed (only Docker containers on `spark` do). Keep unit tests runnable on Mac host Python without optional deps. Avoid backslashes inside f-strings when writing ad-hoc SSH one-liners to `vijay@spark`.
   - **Git**: Global git config has `commit.gpgsign = true`; use `git commit --no-gpg-sign` when GPG signing agent is unavailable.
7. **iOS Signing & Push Notifications (`ios/`)**:
   - Xcode 27.2 + `/usr/local/bin/xcodegen` installed.
   - Local signing identity: `"Apple Development: vijay2win@me.com (BCXH2M6SUP)"`, Team ID: **`7W8H9626ZT`**.
   - **Important**: `7W8H9626ZT` is currently a **free Personal Team**, which Apple blocks from provisioning the `aps-environment` Push Notifications capability. Therefore `CODE_SIGN_ENTITLEMENTS` in `ios/project.yml` is driven by `$(LINEJUDGE_ENTITLEMENTS)` in gitignored `ios/LocalConfig.xcconfig` (unset by default so physical iPhone builds succeed immediately with in-app local notifications; uncomment `LINEJUDGE_ENTITLEMENTS = LineJudge/LineJudge.entitlements` once enrolled in the paid $99/yr Apple Developer Program + add `bridge/secrets/apns_key.p8`).

---

## 5. Current Status & Next Steps to Go Live

**Completed & verified in this repo (`a85dd39`):**
- `make test`: **13/13** Python unit tests + TypeScript/Vite build + secret scan PASS.
- `make ios-build`: `LineJudge.xcodeproj` (`com.linejudge.app`) Simulator build PASS.
- Standalone worker (`8096`), bridge, Firestore rules/indexes, web PWA, native iPhone app, `caltennis` benchmark, and piped-video Chrome E2E suite are all in place and committed locally.

**Remaining setup when ready to connect your own Firebase project & deploy live:**
1. **Create a new Firebase project** (e.g., `linejudge-app`) in [Firebase Console](https://console.firebase.google.com):
   - Enable **Authentication → Google**, **Cloud Firestore**, and **Firebase Hosting**.
   - Register a **Web App** (copy config into gitignored `web/.env` from `web/.env.example`).
   - Register an **iOS App** (`com.linejudge.app`), download `GoogleService-Info.plist` into `ios/LineJudge/`, and update `ios/LocalConfig.xcconfig` (`DEVELOPMENT_TEAM = 7W8H9626ZT`, `LINEJUDGE_APP_URL`, `GOOGLE_IOS_CLIENT_ID`, `GOOGLE_REVERSED_CLIENT_ID`).
   - Download a **Service Account JSON** into `bridge/secrets/service-account.json` (`chmod 600`).
   - Run `firebase use --add` inside this directory to bind `.firebaserc`.
2. **Deploy Spark services**:
   - Copy `worker/.env.example` → `worker/.env` (optionally add a dedicated Telegram bot token for Apple Watch).
   - Copy `bridge/.env.example` → `bridge/.env`.
   - Run `make deploy-worker && make deploy-bridge`.
3. **Deploy Web & Rules, then verify**:
   - Run `make deploy-web`
   - Run `make validate-caltennis` (verifies 5/5 on live `linejudge-worker` port `8096`)
   - Run `make test-e2e` (verifies full Chrome piped-video E2E flow)
   - Run `make ios-open` and hit ▶ Run to install `LineJudge` onto your iPhone.
4. **Create GitHub remote (optional)**:
   - `git remote add origin git@github.com:Vijay2win/LineJudge.git && git push -u origin main`
