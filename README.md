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
- **Metric Physics + Point Segmentation (`physics.ts` v3 + `pointEngine.ts`)**:
  - 3D trajectory fitting in court metres with gravity, aerodynamic drag (k≈0.021/m; a vacuum parabola over-predicts a fast serve's bounce by metres) and a fitted constant Magnus term (topspin dip / slice lift / sidespin), Gauss-Newton with Huber weights + outlier rejection so one bad TrackNet frame cannot bend the arc.
  - Bounce prediction with 1-sigma uncertainty ellipse + confidence, net-crossing height/clearance vs the sagging net cord, and post-bounce state (restitution 0.75, tangential retention 0.82).
  - Bounce classification against real geometry: singles/doubles sidelines, baselines, and for serves ONLY the diagonal service box (wrong box / alley / long / own side = fault), signed margin in metres, close-call flag inside measurement uncertainty (defer those to Qwen4/replay instead of calling OUT loudly).
  - Point engine hysteresis: between points, passed/rolled/carried balls and their bounces are dead balls and never produce OUT calls; a point starts only on a serve-pattern launch (baseline, fast, high) or a confirmed two-crossing rally recovery. First/second serve, fault, let (cord + in box replays; cord + out is a fault), double fault, double bounce, winner/no-return all segment points, and points feed the existing scoring engine for games/sets. Physics is the primary realtime caller; Qwen4 verdicts are confirmatory and dead-ball gated.
  - Live wiring (`liveTrajectory.ts`): per-frame tracked samples (court uv + calibrated height in metres, only when court calibration is locked) are buffered every frame and fitted at most every 66 ms (~15 Hz) while a point is in play, so predicted bounce, uncertainty and net clearance are computed during the shot and arm the point engine for close-call deferral, early net warning, and missed-bounce recovery (decisive predictions only — margin far beyond uncertainty; close calls never recover). Between points nothing is fitted or armed, so passed-around dead balls cannot produce prediction-driven OUT calls, and samples without a calibrated height are never fitted with an invented z.
  - Limits: height (z) comes from the tracker estimate, so fit quality depends on it (RMS-gated: only good fits may drive recovery); Magnus is a constant-accel approximation over one shot; wind is not modelled; prediction accuracy on real footage is not yet benchmarked. Tests: `node --test web/tests/physics-point-engine.test.mjs` (synthetic trajectories, full point/game scenarios, and live-path wiring through `MatchTurnTracker`).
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

## Court mapping rules (read these before trusting any court model)

### The numbers

A tennis court is a fixed set of constants. Everything in the court model, the bounce
verdicts and the 2D shot map derives from them:

| Dimension | Singles | Doubles |
|---|---|---|
| Length, baseline to baseline | 23.77 m (78 ft) | 23.77 m |
| Width, inside the sidelines | 8.23 m (27 ft) | 10.97 m (36 ft) |
| Width including the doubles alleys | — | 10.97 m (36 ft) |
| Alleys (tramlines) | not in play | 1.37 m (4 ft 6 in) each side |
| Service line to net | 6.40 m (21 ft) | 6.40 m |
| Service box width (outer edge = doubles sideline) | 4.115 m | 5.486 m |
| Net height at centre / at posts | 0.914 m / 1.006 m | same |
| Net depth at posts | 0.914 m outside doubles sideline | same |

### What "in" means

**The line belongs to the receiver.** A ball landing on any line of the court you are
receiving on is IN; only a ball landing entirely outside it is OUT. LineJudge does not
approximate this with a "line is 7.5 cm wide, so measure from the middle" rule — it
treats the court constant as the *outer edge* of the far side's lines, so contact
exactly on the outer edge reads IN.

- A serve that lands outside the **service box** is a fault.
- A serve touching the **service line** is good.
- A serve landing beyond the service line but inside the court is **not** a fault — the
  service box only applies to the serve.
- A serve that lands on the **net cord and goes over** into the correct box is a let,
  not a fault.

### Rally vs serve (the alleys)

The singles and doubles sidelines are two different rules that look identical on screen.

- **Rally**: the ball must stay inside the **singles** sidelines *and* baselines.
  Anything in the alley is OUT.
- **Serve**: the ball must land inside the correct **service box**, whose outer edge on
  the far side is the **doubles** sideline. During the serve, **the alley is in play**.

This is the single most common way a court model gets doubles wrong: it applies the
singles sideline to a serve, or the service box's *inner* edge instead of the doubles
sideline. If you are mapping a doubles court and OUT calls on serves look wrong, check
which sideline the model used before you check anything else.

### Bounce placement

LineJudge places a bounce where the **ball actually contacted the court**, not where it
landed after rebounding. That is why the picker looks for the low point of the ball's
flight and the frame where it reverses direction, rather than the first frame after a
gap in detection.

## Verifying a call yourself

Every IN/OUT verdict carries a reason string naming the geometry that decided it. To
replay it:

1. Note the timestamp — e.g. "not detected near 21:22" means t ≈ 1282 s.
2. Pull the frames around it at 30 fps:
   `/usr/local/bin/ffmpeg -ss 1281.5 -t 2.5 -i video.MOV -vf fps=30 -q:v 2 f%03d.jpg`
3. Compare the detected contact point against the court constant that produced the call.
   If the verdict disagrees with the geometry above, the bug is in the court model or
   the bounce picker, not in the video.

## Known limits

- A single fence-mounted camera gives one viewpoint. Bounces far from the camera are the
  least accurate; do not treat a verdict on a deep far-court bounce as more reliable than
  one at the near baseline.
- Motion blur at 1080p30 can smear a fast ball into a non-compact blob and defeat colour
  detection. Widen the yellow threshold or fall back to frame differencing before
  concluding the ball is absent.
- Static yellow objects on court (markings, a player's shirt) will be picked up by colour
  detection. Subtract them before trusting a trajectory.

## Far-side bounce/OUT accuracy (Dec 2026)

Trajectory prediction now fits in **image space**: the calibrated court
quad recovers a pinhole camera (square pixels, centred principal point),
and the drag+Magnus trajectory is fitted to ball pixels directly
(`fitTrajectoryImage` in `web/src/physics.ts`). The old path fitted
ground-plane homography uv + a heuristic height, which is inconsistent
for an airborne ball and failed worst at the far end: on a simulated
fence camera (24 m back, 6 m up, 720p) bounce prediction error was
5–17 m with far OUTs called IN. Image-space fitting measures median
bounce error ~0.85 m far / ~0.44 m near at 1.5 px sample noise
(40-trial simulation), with uncertainty inflated ~3.5x so far close
calls defer to review/Qwen4 instead of a loud wrong call; decisive
calls require margin > max(0.5 m, 3 sigma).

Why far is hard: at the far baseline the ball is ~1.3 px, vertical image
motion at the bounce is ~2 norm units/frame (near: ~35), and 2 px of
vertical error is ~0.61 m longitudinal (near: ~0.08 m). Bounce-detector
V thresholds and cusp boosts are depth-scaled accordingly, and the
surface-colour cue can now only break ties on close calls (it previously
flipped essentially every OUT on coloured surround to IN).

Limits: accuracy depends on quad calibration quality (corner error is
amplified ~8x at the far baseline) and TrackNet sample noise/gaps;
validation so far is simulation + caltennis footage inspection, not a
labelled real-match benchmark. Spark/Qwen4 review remains the arbiter
for deferred close calls.
