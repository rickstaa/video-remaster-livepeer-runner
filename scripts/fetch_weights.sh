#!/usr/bin/env bash
# Fetch model weights into weights/. Run at image build time so a cold start
# never downloads anything.
set -euo pipefail

DEST="${1:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/weights}"
mkdir -p "$DEST"

RELEASES=https://github.com/xinntao/Real-ESRGAN/releases/download

fetch() {
  local url="$1" out="$2"
  if [ -s "$out" ]; then
    echo "have $(basename "$out")"
    return
  fi
  echo "fetching $(basename "$out")"
  curl -fsSL --retry 3 -o "$out" "$url"
}

# Upscalers. general-x4v3 is the fast tier, x2plus the quality tier; the rest
# are kept because phase 0 benchmarked them and swapping tiers is a config flip.
fetch "$RELEASES/v0.2.5.0/realesr-general-x4v3.pth" "$DEST/realesr-general-x4v3.pth"
fetch "$RELEASES/v0.2.1/RealESRGAN_x2plus.pth"      "$DEST/RealESRGAN_x2plus.pth"

# RIFE v4.26, official release: ships flownet.pkl plus the IFNet architecture,
# so no third-party reimplementation is vendored.
if [ ! -s "$DEST/rife426/RIFEv4.26_0921/flownet.pkl" ]; then
  echo "fetching RIFEv4.26"
  tmp="$(mktemp -d)"
  curl -fsSL --retry 3 -o "$tmp/rife.zip" \
    "https://huggingface.co/hzwer/RIFE/resolve/main/RIFEv4.26_0921.zip"
  mkdir -p "$DEST/rife426"
  unzip -oq "$tmp/rife.zip" -d "$DEST/rife426"
  rm -rf "$tmp" "$DEST/rife426/__MACOSX"
else
  echo "have RIFEv4.26"
fi

echo "weights ready in $DEST"
