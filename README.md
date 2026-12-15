# 🎾 LineJudge — Local DGX Spark Tennis Line Judge & AI Match Coach

**LineJudge** turns any fence-mounted iPhone into a SwingVision-style live line judge, giant court scoreboard, and AI tennis coach — powered **100% locally on NVIDIA DGX Spark** (`thinkingmachines/Inkling-2-Mini`) with zero cloud AI fees and zero inbound router ports.

## Features
- **Direct Painted-Line IN/OUT Judge**: Fast CV bounce-frame picker + zoomed bounce close-up crop sent to local DGX Spark VLM — validated **5/5 (100%)** against real fence-mounted match footage from [`demalenk/caltennis`](https://huggingface.co/datasets/demalenk/caltennis).
- **Front-Cam Giant IN/OUT Court Display**: Hang your iPhone on the fence facing you for a huge readable always-on **IN / OUT** verdict + live score + audible `AVSpeechSynthesizer` voice callouts (plays even if silent switch is ON).
- **Live Scoreboard & SwingVision Stats**: Singles/Doubles, Best of 3 / Single Set / Pro Set (8) / 10-pt Tiebreak / Practice, Standard Ad or No-Ad, Aces, 1st/2nd Serve Faults, Winners, Unforced Errors, Undo & Reset/Redo Match.
- **Instant Challenge Replay**: Slow-motion (`0.25x` / `0.5x` / `1x`) frame-by-frame scrubber over the last 10 bounce frames.
- **Recorded Match Offline Analysis**: Recorded `<video>` replay with slow-mo speed controls, Auto-Cut **Highlight Reel**, Shot Speeds & Breakdown, Interactive **Court Placement Heatmap**, Highlights & Lowlights tap-to-jump, Multi-Session Progress Trends, and Drills.
- **Dedicated Tennis AI Coach Chat + Apple Watch**: Ask `"Was that in or out?"`, `"Mark highlight"`, or `"What should I fix from my last match?"` via in-app Coach Chat or Telegram on Apple Watch.
- **Native iPhone App (`ios/LineJudge/`)**: `ASWebAuthenticationSession` PKCE Google Sign-In, `isIdleTimerDisabled` Wake Lock, Haptics, Save to Photos (`PHPhotoLibrary`), Home Screen Quick Actions, and Direct APNs push support.

## Quick Start (Local Development & New Firebase Project)
1. **Create a new Firebase project** in [Firebase Console](https://console.firebase.google.com):
   - Enable **Google Sign-In** (Authentication), **Cloud Firestore**, and **Firebase Hosting**.
   - Run `firebase use --add` inside this repo to bind `.firebaserc`.
   - Copy `web/.env.example` → `web/.env` with your Firebase Web App config.
   - Download a Firebase Admin Service Account key to `bridge/secrets/service-account.json` (`chmod 600`).
2. **Run local tests & piped-video Chrome E2E**:
   ```bash
   cd web && npm install && cd ..
   make test          # Python unit tests + TypeScript/Vite build + secret scan
   make test-e2e      # Full Chrome E2E test with piped demalenk/caltennis video + Spark VLM
   ```
3. **Deploy to DGX Spark & Firebase Hosting**:
   ```bash
   cp worker/.env.example worker/.env
   cp bridge/.env.example bridge/.env
   make deploy-worker # Starts linejudge-worker on 127.0.0.1:8096
   make deploy-bridge # Starts linejudge-bridge (outbound Firestore + APNs)
   make deploy-web    # Deploys Web PWA + firestore.rules
   ```
4. **Build Native iPhone App**:
   - Copy `ios/LocalConfig.xcconfig.example` → `ios/LocalConfig.xcconfig` and download `GoogleService-Info.plist` into `ios/LineJudge/`.
   - Run `make ios-open` and hit ▶ Run on your iPhone.
