#!/bin/bash
# Build the static site assets: WASM engine → web/engine/, chosen model → web/models/alphafour.onnx,
# optional opening book → web/book/book.af4b.
# Usage: scripts/build_web.sh [model.pt] [book.af4b]
set -euo pipefail
cd "$(dirname "$0")/.."
(cd rust && cargo build --release --target wasm32-unknown-unknown -p alphafour-wasm)
wasm-bindgen --target web --no-typescript --out-dir web/engine rust/target/wasm32-unknown-unknown/release/alphafour_wasm.wasm
if [ "${1:-}" != "" ]; then
  python -m alphafour.export "$1" --onnx web/models/alphafour.onnx
  python - "$1" << 'PY'
import json, sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
meta = {k: v for k, v in ck.get("meta", {}).items() if isinstance(v, (int, float, str, dict, list))}
meta["version"] = ck.get("version")
json.dump(meta, open("web/models/model.json", "w"), indent=1)
PY
fi
if [ "${2:-}" != "" ]; then cp "$2" web/book/book.af4b; fi
ls -la web/engine web/models web/book
