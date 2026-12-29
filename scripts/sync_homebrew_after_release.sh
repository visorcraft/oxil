#!/usr/bin/env bash
# Waits for GitHub Actions `Release` (macos-26) to finish building & uploading the
# authoritative macos-arm64 tarball for a tag, then syncs `zach0028/homebrew-oxil`
# and runs `verify_homebrew_release.sh` (prevents SHA-256 mismatch incidents #42/#57/#92).
set -euo pipefail

VERSION="${1:-}"
if [ -z "$VERSION" ]; then
  echo "Usage: $0 <version>   (e.g. $0 0.3.8)" >&2
  exit 2
fi
VERSION="${VERSION#v}"
TAG="v${VERSION}"
REPO="zach0028/oxil"
TAP_REPO="zach0028/homebrew-oxil"
ASSET="oxil-${TAG}-macos-arm64.tar.gz"
URL="https://github.com/${REPO}/releases/download/${TAG}/${ASSET}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo "==> Looking up GitHub Actions Release run for ${TAG}..."
RUN_ID=""
for _ in $(seq 1 20); do
  RUN_ID="$(gh run list --repo "$REPO" --workflow release.yml --limit 20 \
    --json databaseId,headBranch,displayTitle \
    --jq ".[] | select(.headBranch == \"${TAG}\" or .displayTitle == \"${TAG}\") | .databaseId" \
    | head -n 1 || true)"
  if [ -n "$RUN_ID" ]; then
    break
  fi
  sleep 3
done

if [ -z "$RUN_ID" ]; then
  echo "FAIL: No Release workflow run found for ${TAG}. Push tag ${TAG} first." >&2
  exit 1
fi

STATUS="$(gh run view "$RUN_ID" --repo "$REPO" --json status,conclusion --jq '.status')"
echo "    Found Release run #${RUN_ID} (status: ${STATUS})"
if [ "$STATUS" != "completed" ]; then
  echo "==> Waiting for Release run #${RUN_ID} to finish (macos-26 build + --clobber upload)..."
  gh run watch "$RUN_ID" --repo "$REPO" --exit-status
fi

CONCLUSION="$(gh run view "$RUN_ID" --repo "$REPO" --json conclusion --jq '.conclusion')"
if [ "$CONCLUSION" != "success" ]; then
  echo "FAIL: Release run #${RUN_ID} finished with conclusion=${CONCLUSION}; aborting Homebrew sync." >&2
  exit 1
fi

TMP_DIR="$(mktemp -d "/tmp/oxil-sync-brew-${VERSION}-XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "==> Downloading authoritative CI release tarball: ${URL}"
curl -fL --retry 3 --retry-delay 2 -o "${TMP_DIR}/${ASSET}" "$URL"
ACTUAL_SHA="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print $1}')"
echo "    Authoritative CI SHA-256: ${ACTUAL_SHA}"

if curl -fsSL -o "${TMP_DIR}/${ASSET}.sha256" "${URL}.sha256"; then
  EXPECTED_SHA="$(awk '{print $1}' "${TMP_DIR}/${ASSET}.sha256")"
  if [ "$ACTUAL_SHA" != "$EXPECTED_SHA" ]; then
    echo "FAIL: Downloaded tarball SHA (${ACTUAL_SHA}) != .sha256 asset (${EXPECTED_SHA})" >&2
    exit 1
  fi
  echo "    Verified against ${ASSET}.sha256"
fi

echo "==> Updating ${TAP_REPO}/Formula/oxil.rb..."
gh repo clone "$TAP_REPO" "${TMP_DIR}/tap" -- --depth 1 >/dev/null
FORMULA="${TMP_DIR}/tap/Formula/oxil.rb"
python3 - "$FORMULA" "$URL" "$ACTUAL_SHA" <<'PY'
import re, sys
path, url, sha = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(path, "r", encoding="utf-8").read()
src2, n1 = re.subn(r'url\s+"[^"]+"', f'url "{url}"', src, count=1)
src3, n2 = re.subn(r'sha256\s+"[^"]+"', f'sha256 "{sha}"', src2, count=1)
if n1 != 1 or n2 != 1:
    sys.exit(f"Failed to patch Formula/oxil.rb (url={n1}, sha256={n2})")
open(path, "w", encoding="utf-8").write(src3)
PY

if (cd "${TMP_DIR}/tap" && git diff --quiet Formula/oxil.rb); then
  echo "    Formula/oxil.rb already matches ${TAG} (${ACTUAL_SHA})."
else
  (
    cd "${TMP_DIR}/tap"
    git add Formula/oxil.rb
    git commit -m "chore(formula): bump oxil to ${TAG} (CI macos-26 sha256)"
    git push origin main
  )
fi

echo "==> Running end-to-end Homebrew verification..."
"${SCRIPT_DIR}/verify_homebrew_release.sh" "${VERSION}"
