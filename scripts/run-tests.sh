#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-all}"

run_python_tests() {
  echo "=== Running LineJudge Python unit tests ==="
  python3 - <<PYEOF
import importlib
import sys
from pathlib import Path

root = Path("$ROOT_DIR")
suites = [
    (root / "worker", root / "worker" / "tests"),
    (root / "bridge", root / "bridge" / "tests"),
]

passed = 0
for src_dir, test_dir in suites:
    sys.path.insert(0, str(src_dir))
    sys.path.insert(0, str(test_dir))
    for test_file in sorted(test_dir.glob("test_*.py")):
        mod_name = test_file.stem
        mod = importlib.import_module(mod_name)
        for attr in sorted(dir(mod)):
            if attr.startswith("test_"):
                getattr(mod, attr)()
                print(f"  PASS: {mod_name}.{attr}")
                passed += 1
    sys.path.remove(str(src_dir))
    sys.path.remove(str(test_dir))

print(f"All {passed} Python unit tests passed.")
PYEOF
}

run_web_unit_tests() {
  echo "=== Running web physics / point-engine unit tests ==="
  if node --experimental-strip-types -e "1" >/dev/null 2>&1; then
    node --test "$ROOT_DIR/web/tests/physics-point-engine.test.mjs"
  else
    echo "  SKIP: node type-stripping unavailable (need Node >= 22)"
  fi
}

run_web_build() {
  echo "=== Running TypeScript check + Vite web build ==="
  (cd "$ROOT_DIR/web" && npm run build)
}

run_secret_scan() {
  echo "=== Checking for accidentally tracked secret files or credentials ==="
  if [[ -d "$ROOT_DIR/.git" ]]; then
    LEAKED=$(git -C "$ROOT_DIR" ls-files | grep -E '(^|/)\.env$|service-account\.json|secrets/|\.firebaserc$|\.p8$' || true)
    if [[ -n "$LEAKED" ]]; then
      echo "ERROR: Secret/local files are tracked by git:" >&2
      echo "$LEAKED" >&2
      exit 1
    fi
    if git -C "$ROOT_DIR" grep -nE 'BEGIN PRIVATE KEY|[0-9]{8,10}:AA[A-Za-z0-9_-]{30,}|eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9\.' -- . ':!*.example' ':!scripts/run-tests.sh' >/dev/null 2>&1; then
      echo "ERROR: Potential credential pattern found in tracked git files!" >&2
      exit 1
    fi
  fi
  echo "  PASS: Zero secret files or credential patterns detected."
}

case "$MODE" in
  --python-only)
    run_python_tests
    ;;
  --secrets-only)
    run_secret_scan
    ;;
  all)
    run_python_tests
    run_web_unit_tests
    run_web_build
    run_secret_scan
    ;;
  *)
    echo "Usage: $0 [all|--python-only|--secrets-only]" >&2
    exit 1
    ;;
esac
