# AGENTS.md — LineJudge Workspace Guide

**LineJudge** is a standalone, local-AI-first SwingVision-style tennis line judge, live court scoreboard, and AI match coach running inference 100% locally on **`vijay@spark`** (NVIDIA DGX Spark, `thinkingmachines/Inkling-2-Mini` on port `8000`) with a React/Vite PWA (`web/`) and native SwiftUI iPhone app (`ios/LineJudge/`, bundle ID `com.linejudge.app`).

## Repository Structure

```
linejudge/
├── Makefile                   # Unified test, E2E, caltennis benchmark, iOS build & deploy targets
├── firebase.json              # Firebase Hosting + Firestore rules/indexes + local emulators
├── firestore.rules            # Allowlisted Google OAuth security rules for LineJudge collections
├── firestore.indexes.json     # Composite indexes for tennis_requests, live commands, coach chat
├── worker/                    # linejudge-worker (127.0.0.1:8096 on spark — zero SanaHome port conflict)
├── bridge/                    # linejudge-bridge (outbound Firestore <-> worker + Direct APNs HTTP/2)
├── web/                       # Mobile-first React/Vite PWA (Court, Matches, Coach Chat, Settings)
├── ios/                       # Native SwiftUI iPhone app (com.linejudge.app, PKCE Google Auth, AVSpeech, Photos)
└── scripts/                   # run-tests.sh, validate-caltennis.py, e2e-web-test.mjs, deploy-*.sh
```

## Host Port Invariants (`vijay@spark`)
- **NEVER** collide with SanaHome (`8095`, `8123`, `5080`, `1984`, `8554`), Spark VLM (`8000`), LiteLLM (`4000`), or `trading_agent` (`8888`, `8889`).
- `linejudge-worker` binds strictly to **`127.0.0.1:8096`**.
- **Zero inbound router ports**: all cloud connections (`linejudge-bridge` ↔ Firestore, Telegram Watch Bot, Direct APNs HTTP/2) are outbound-only.
- **Local AI only**: all line calls, bounce analysis, match coaching reports, and chat call `http://127.0.0.1:8000` (`SPARK_VLM_MAX_TOKENS >= 4096`, `reasoning_effort: "minimal"` for fast direct-line bounce judging).
- **Never commit secrets**: `.env`, `secrets/`, `*.p8`, `GoogleService-Info.plist`, `LocalConfig.xcconfig`, `.firebaserc` are gitignored and enforced by `make check-secrets`.
