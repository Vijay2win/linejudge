.PHONY: help test test-python test-web test-e2e test-regression watch-regression check-secrets validate-caltennis annotate auto-annotate eval-annotations ios-build ios-open deploy-web deploy-worker deploy-bridge

help:
	@echo "LineJudge — Available Targets:"
	@echo "  make test                Run all Python unit tests, web build, and secret-leak check"
	@echo "  make test-e2e            Run full Chrome E2E test with piped caltennis video + live Spark VLM"
	@echo "  make test-regression     Run automated uploaded-video ball-tracker & RTF regression test"
	@echo "  make watch-regression    Open Chrome live watch mode to view game + real-time ball tracker"
	@echo "  make validate-caltennis  Run live Spark line-call accuracy benchmark on demalenk/caltennis"
	@echo "  make annotate            Launch local rally & fault annotation tool (http://127.0.0.1:8765)"
	@echo "  make auto-annotate       Auto-annotate full match video into eval/annotations.json drafts"
	@echo "  make eval-annotations    Evaluate TrackNet + judge pipeline against eval/annotations.json"
	@echo "  make ios-build           Generate & compile the native LineJudge iPhone app (ios/LineJudge.xcodeproj)"
	@echo "  make ios-open            Open LineJudge.xcodeproj in Xcode to run/install on your iPhone"
	@echo "  make deploy-web          Build and deploy Firebase Hosting + Firestore rules"
	@echo "  make deploy-worker       Sync & rebuild linejudge-worker (port 8096) on vijay@spark"
	@echo "  make deploy-bridge       Sync & rebuild linejudge-bridge on vijay@spark"

test:
	./scripts/run-tests.sh

test-python:
	./scripts/run-tests.sh --python-only

test-web:
	cd web && npm run build

test-e2e:
	node scripts/e2e-web-test.mjs

test-regression:
	node scripts/regression-video-tracker.mjs

watch-regression:
	HEADED=1 node scripts/regression-video-tracker.mjs

check-secrets:
	./scripts/run-tests.sh --secrets-only

validate-caltennis:
	ssh "$${SPARK_HOST:-vijay@spark}" 'SANAHOME_WORKER_URL=http://127.0.0.1:8096 python3 -' < scripts/validate-caltennis.py

annotate:
	node scripts/annotate-server.mjs

auto-annotate:
	node scripts/auto-annotate-video.mjs

eval-annotations:
	node scripts/eval-annotations.mjs

ios-build:
	cd ios && xcodegen generate && xcodebuild -project LineJudge.xcodeproj -scheme LineJudge -configuration Debug -sdk iphonesimulator -destination 'generic/platform=iOS Simulator' -derivedDataPath build CODE_SIGNING_ALLOWED=NO build

ios-open:
	cd ios && xcodegen generate && open LineJudge.xcodeproj

deploy-web:
	cd web && npm run build
	firebase deploy

deploy-worker:
	./scripts/deploy-worker.sh

deploy-bridge:
	./scripts/deploy-bridge.sh
