# LineJudge — Local-AI Tennis Line Judge, Real-Time Ball Tracker & AI Match Coach

> **100% local-AI tennis line judge, real-time WebGPU ball tracker, camera-aligned 2D court bounce map, and match coach — powered by on-device TrackNet + NVIDIA DGX Spark (`Qwen4-35B-A3B-NVFP4`) with zero cloud AI APIs and zero inbound router ports.**

Live Web PWA: **[https://lj-tennis.web.app](https://lj-tennis.web.app)**

---

## Highlights

- **On-Device Neural Ball Tracking (TrackNet FP16 ONNX on WebGPU / WASM)**:
  - Runs a 10.7M-parameter 3-frame `BallTrackerNet` CNN (`web/public/models/tracknet_384x224_fp16.onnx`) inside a dedicated Web Worker with 60 FPS GPU canvas overlays (`LiveVideoBallOverlay.tsx`) and zero main-thread stalls (`RTF ~0.82×`).
  - **Active-Court 3D ROI & Motion Gating**: Pushes the calibrated court quad & 3×3 homography into the TrackNet worker and verifies local frame-to-frame motion to strictly ignore balls on adjacent courts and shimmering fence lights.
- **Exact 4-Corner 3×3 Planar Homography & Interactive Corner Lock**:
  - Automatically segments the inner playing court surface (chromaticity-invariant even through dark net mesh), extracts the 4 outer doubles corners (`FL`, `FR`, `NR`, `NL`), repairs single-side net-post occlusion, and locks against player occlusion.
  - Includes a 1-tap **`Corners`** editor directly over the video to drag `FL / FR / NR / NL` handles onto the painted white lines for sub-foot calibration on any camera angle.
- **Camera-Aligned 2D Court Bounce Map (`CourtMap2D`)**:
  - Pure 2D top-down court automatically oriented to match the camera vantage point (`▲ CAM (LEFT)` / `▲ CAM` / `▲ CAM (RIGHT)` / `Cam: Side`) with 1-tap 90° manual rotation, Singles vs. Doubles alley clarity, and 2D ray-ray intersection bounce detection across **both near and far halves**.
- **Continuous Local Qwen4 Native Video Understanding**:
  - Streams overlapping 5s `768×432` VP8 clips to local **NVIDIA DGX Spark** (`linejudge-worker` → `nvidia/Qwen4-35B-A3B-NVFP4`), paired with a 10fps 3-frame-differenced high-speed bounce burst so Qwen4 never misses a 66ms ground contact.
  - **Synced Umpire Calls**: Stamps exact bounce timestamps (`clipStartSec + bounce_sec`), deduplicates overlapping lanes, stays **silent on `IN`**, calls **`OUT` (both sides)**, **`FAULT` (serve faults & net hits — never calls net hits `OUT`)**, and **`NET`/`LET`** loudly with 1-tap `↺ Tap to replay`.
  - Validated **5/5 (100%)** against real fence-mounted match footage from [`demalenk/caltennis`](https://huggingface.co/datasets/demalenk/caltennis).
- **Live Point, Turn, Rally & Serve State Machine (`MatchTurnTracker`)**:
  - Tracks `Ready to Serve` → `Serving` (Near vs. Far server, 1st vs. 2nd serve, Deuce vs. Ad box) → `In Rally` (shot counter & net crossings) → `Point Over` (`OUT`, `Double Fault`, `Net Fault`, `Double Bounce`, or rally inactivity) with a live status strip and `S1`/`S2` baseline indicator on the 2D map.
- **Three Video Input Modes**:
  - **iPhone / Web Camera**: Fence-mounted live judging & full-court recording.
  - **Court Stream Link**: Direct HLS / IPCamLive court streams (with optional login resolution).
  - **Local Video Upload (`Split Watch`)**: Instant local playback (`URL.createObjectURL`, zero upload wait) with side-by-side live ball tracking, 2D bounce map, `-10s/+10s`, scrubber, `0.25×–1.5×` speed, and `Trail / Box / Corners / Audio` toggles.
- **Full Match Suite & Native iPhone App (`ios/LineJudge/`)**:
  - Live Scoreboard (Singles/Doubles, Best of 3, Single Set, Pro Set, 10-pt Tiebreak, Ad/No-Ad, Undo/Reset), Fault & Out Key-Frame Review Feed, Slow-Mo Challenge Replay, Recorded Match Offline Analysis (Highlights, Lowlights, Placement Heatmap, Drills), Dedicated AI Coach Chat + Apple Watch Telegram, and a zero-dependency SwiftUI iOS wrapper (Wake Lock, Haptics, `AVSpeechSynthesizer` `.playback` callouts, Photos save, Direct APNs push).

---

## Architecture

```mermaid
flowchart LR
    subgraph Device["iPhone / Browser PWA (lj-tennis.web.app)"]
        V["Camera / Stream Link / Local Video"]
        TN["TrackNet FP16 ONNX<br/>(WebGPU / WASM Worker)"]
        H["4-Corner 3x3 Homography<br/>+ MatchTurnTracker"]
        UI["60 FPS Video Overlay<br/>+ 2D Camera-Aligned Court Map"]
        V --> TN --> H --> UI
    end

    subgraph Cloud["Firebase (Auth + Firestore + Hosting)"]
        FS["Cloud Firestore<br/>(Strict Google OAuth Allowlist)"]
    end

    subgraph Spark["NVIDIA DGX Spark (Zero Inbound Ports)"]
        BR["linejudge-bridge<br/>(Outbound Listener + Direct APNs)"]
        WK["linejudge-worker (:8096)<br/>(FFmpeg 10fps Burst + CV + API)"]
        QW["Local Qwen4 VLM (:8000)<br/>(Native Video Understanding)"]
        BR <--> WK <--> QW
    end

    Device <-- "Overlapping 5s Clips & Synced Verdicts" --> FS
    FS <-- "Outbound-Only Relay" --> BR
```

---

## Repository Structure

```text
linejudge/
├── web/                        # React + TypeScript + Vite mobile-first PWA
│   ├── public/models/          # TrackNet FP16 ONNX model (WebGPU-native scoremap)
│   ├── public/ort/             # Self-hosted onnxruntime-web WASM/JSEP runtime
│   └── src/
│       ├── TennisCoach.tsx     # Live Court judging, Split Watch, overlapping Qwen4 clips
│       ├── TennisVideoStudio.tsx # Camera-aligned 2D Court Map (CourtMap2D) & studio shell
│       ├── LiveVideoBallOverlay.tsx # 60fps canvas trail, reticle, court quad & corner editor
│       ├── onDeviceJudge.ts    # 4-corner quad extractor, 3x3 homography, ray bounce detector
│       ├── matchTurnTracker.ts # Point, turn, rally & serve state machine
│       ├── tracknet.worker.ts  # TrackNet WebGPU/WASM worker with 3D court ROI & motion gate
│       ├── tracknetClient.ts   # Zero-copy ArrayBuffer worker client
│       ├── OutCallStream.tsx   # Fault & Out key-frame evidence review feed
│       ├── ChallengeReplay.tsx # Slow-motion frame-by-frame challenge scrubber
│       ├── CourtHeatmap.tsx    # Interactive post-match shot placement heatmap
│       ├── tennisScore.ts      # Full tennis scoring engine
│       └── umpireAudio.ts      # Loud OUT / FAULT / NET callouts (silent on IN)
├── worker/                     # Local DGX Spark worker (Docker, 127.0.0.1:8096)
│   ├── app.py                  # Async HTTP API (/tennis/line-call, /analyze-session, /chat)
│   ├── tennis_coach.py         # Qwen4 native video & bounce prompts, history store
│   ├── video_stream.py         # WebM->MP4 normalizer, 10fps 3-frame-diff bounce burst, HLS
│   ├── stream_resolver.py      # Public court stream / IPCamLive resolver + SSRF guard
│   └── tests/                  # Python unit tests
├── bridge/                     # Outbound Firestore <-> worker relay + Direct APNs HTTP/2
├── ios/                        # Native SwiftUI iPhone app (XcodeGen, zero third-party pods)
├── scripts/
│   ├── run-tests.sh            # Unit tests + TypeScript/Vite build + secret-leak scan
│   ├── regression-video-tracker.mjs # Real-video Playwright Chrome + WebGPU + Spark regression
│   ├── validate-caltennis.py   # Live Spark benchmark on demalenk/caltennis (5/5)
│   ├── e2e-web-test.mjs        # Piped-video Chrome E2E suite
│   └── deploy-worker.sh / deploy-bridge.sh
├── Makefile                    # Unified build, test, benchmark & deploy targets
├── firebase.json               # Firebase Hosting (immutable /models & /ort, no-cache /)
└── firestore.rules             # Strict Google OAuth allowlist rules
```

---

## Quick Start

### 1. Local Setup & Unit Tests

```bash
cd web && npm install && cd ..
cp web/.env.example web/.env          # Add your Firebase Web App config
make test                             # 18 Python unit tests + TS/Vite build + secret scan
```

### 2. Real-Video Ball Tracker & Qwen4 Regression Suite

```bash
make test-regression                  # Headless Chrome + WebGPU TrackNet regression
WITH_SPARK=1 make test-regression     # Full regression including live DGX Spark Qwen4 calls
make watch-regression                 # Visible Chrome window to watch live ball tracking
make validate-caltennis               # 5/5 benchmark on Hugging Face demalenk/caltennis
```

### 3. Deploy to DGX Spark & Firebase Hosting

```bash
cp worker/.env.example worker/.env
cp bridge/.env.example bridge/.env
# Place Firebase Admin key at bridge/secrets/service-account.json (chmod 600)

make deploy-worker                    # Builds & starts linejudge-worker on Spark :8096
make deploy-bridge                    # Builds & starts outbound linejudge-bridge on Spark
make deploy-web                       # Deploys Web PWA + Firestore rules/indexes
```

### 4. Build Native iPhone App

```bash
cp ios/LocalConfig.xcconfig.example ios/LocalConfig.xcconfig
# Place GoogleService-Info.plist in ios/LineJudge/
make ios-open                         # Generates & opens LineJudge.xcodeproj in Xcode
```

---

## Security & Privacy

- **100% Local AI**: All video understanding and coaching inference runs locally on DGX Spark; all real-time ball tracking runs directly on-device via WebGPU/WASM.
- **Zero Inbound Ports**: `linejudge-bridge` initiates outbound-only connections to Cloud Firestore and Apple APNs.
- **Zero Tracked Secrets**: `.env`, `secrets/`, `*.p8`, `service-account.json`, `.firebaserc`, and Xcode signing configs are gitignored and verified on every `make test`.
