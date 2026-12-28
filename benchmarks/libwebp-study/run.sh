#!/usr/bin/env bash
set -euo pipefail

# Reproducible comparative study: zenwebp vs upstream C libwebp (CMake Release,
# full SSE2/SSE4.1/AVX2/NEON runtime dispatch, single-threaded thread_level=0).
#
# Usage:
#   ./benchmarks/libwebp-study/run.sh                  # Full 75-image study (all 5 parts)
#   PART=quality ./benchmarks/libwebp-study/run.sh     # Part 1 (lossy BD-rate) only
#   PART=speed ./benchmarks/libwebp-study/run.sh       # Parts 2-5 (speed & lossless) only
#   PART=lossless ./benchmarks/libwebp-study/run.sh    # Parts 4-5 (lossless encode & decode) only
#   LIMIT=2 ./benchmarks/libwebp-study/run.sh          # Quick smoke test (2 images/category)
#
# Optional env vars:
#   LIBWEBP_COMMIT    Pinned upstream libwebp ref/commit (default: v1.6.0; use 7dbad401 for main)
#   LIBWEBP_STUDY_DIR Directory to clone & build libwebp (default: /tmp/libwebp-study)
#   CODEC_CORPUS_DIR  Existing imazen/codec-corpus checkout (auto-fetched via codec-corpus if unset)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIBWEBP_COMMIT="${LIBWEBP_COMMIT:-v1.6.0}"
LIBWEBP_STUDY_DIR="${LIBWEBP_STUDY_DIR:-/tmp/libwebp-study}"
export LIBWEBP_STUDY_DIR

if [[ ! -d "$LIBWEBP_STUDY_DIR/.git" ]]; then
    echo "Cloning upstream libwebp into $LIBWEBP_STUDY_DIR ..." >&2
    git clone --quiet https://chromium.googlesource.com/webm/libwebp "$LIBWEBP_STUDY_DIR"
fi

WANT_REV="$(git -C "$LIBWEBP_STUDY_DIR" rev-parse --verify "${LIBWEBP_COMMIT}^{commit}" 2>/dev/null || true)"
CURRENT_REV="$(git -C "$LIBWEBP_STUDY_DIR" rev-parse HEAD 2>/dev/null || true)"
if [[ -z "$WANT_REV" || "$CURRENT_REV" != "$WANT_REV" ]]; then
    git -C "$LIBWEBP_STUDY_DIR" fetch --quiet --tags origin
    git -C "$LIBWEBP_STUDY_DIR" checkout --quiet "$LIBWEBP_COMMIT"
    rm -rf "$LIBWEBP_STUDY_DIR/build"
fi

if [[ ! -f "$LIBWEBP_STUDY_DIR/build/libwebp.a" ]]; then
    echo "Building libwebp ($LIBWEBP_COMMIT) with CMake Release (full runtime SIMD) ..." >&2
    cmake -S "$LIBWEBP_STUDY_DIR" -B "$LIBWEBP_STUDY_DIR/build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DWEBP_BUILD_ANIM_UTILS=OFF \
        -DWEBP_BUILD_CWEBP=OFF \
        -DWEBP_BUILD_DWEBP=OFF \
        -DWEBP_BUILD_GIF2WEBP=OFF \
        -DWEBP_BUILD_IMG2WEBP=OFF \
        -DWEBP_BUILD_VWEBP=OFF \
        -DWEBP_BUILD_WEBPINFO=OFF \
        -DWEBP_BUILD_WEBPMUX=OFF \
        -DWEBP_BUILD_EXTRAS=OFF \
        -DBUILD_SHARED_LIBS=OFF >/dev/null
    cmake --build "$LIBWEBP_STUDY_DIR/build" --target webp sharpyuv -j >/dev/null
fi

echo "=== Study Environment ==="
echo "zenwebp commit: $(git -C "$SCRIPT_DIR/../.." rev-parse --short HEAD)"
echo "libwebp commit: $(git -C "$LIBWEBP_STUDY_DIR" rev-parse --short HEAD)"
echo "rustc:          $(rustc --version)"
echo "cc:             $(cc --version | head -n1)"
echo "arch:           $(uname -srm)"
echo ""

# Intentionally build without -C target-cpu=native to measure shipped runtime SIMD dispatch.
cd "$SCRIPT_DIR"
cargo run --release --manifest-path "$SCRIPT_DIR/Cargo.toml"
