#!/bin/sh
# Assemble the depth 5 Hugging Face model repo and Space. The card on both is DEPTH5.md.
# usage: scripts/make_hf_depth5.sh   (run from reasoning_harness/) -> build/hf-depth5-model, build/hf-depth5-space
set -e
D=deploy/huggingface-depth5
card() {  # Hub metadata + DEPTH5.md
  cat "$1" DEPTH5.md
}
copy_code() {
  mkdir -p "$1/artifacts" "$1/evidence"
  cp -r chess_nnue "$1/chess_nnue"
  cp -r artifacts/chess_nnue "$1/artifacts/chess_nnue"
  cp -r evidence/chess_nnue "$1/evidence/chess_nnue"  # bench reports + charts on the card
  rm -f "$1"/evidence/chess_nnue/games_ts* "$1"/evidence/chess_nnue/port_*  # TS/WASM port results ship with that port
  find "$1/chess_nnue" -name __pycache__ -prune -exec rm -rf {} +
}

m=build/hf-depth5-model
rm -rf "$m"
copy_code "$m"
mkdir -p "$m/tests" "$m/benchmarks/arena"
cp tests/test_chess_nnue.py "$m/tests/"
cp -r benchmarks/arena/chess "$m/benchmarks/arena/chess"
cp pyproject.toml "$m/"
card "$D/MODEL_META.md" > "$m/README.md"
# The Hub counts a download each time config.json is fetched, so the repo carries a small index under that name.
python - "$m" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
man = json.loads((root / "artifacts/chess_nnue/manifest.json").read_text())
cfg = {"name": "depth-5", "framework": "numpy", "code": "chess_nnue/", "weights": "artifacts/chess_nnue/chess.nnue",
       "architecture": man["architecture"], "parameters": man["parameters"], "bytes": man["bytes"],
       "space": "https://huggingface.co/spaces/Kedhareswer/depth-5"}
(root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
PY
printf '*.nnue filter=lfs diff=lfs merge=lfs -text\n' > "$m/.gitattributes"

s=build/hf-depth5-space
rm -rf "$s"
copy_code "$s"
cp "$D/app.py" "$D/requirements.txt" "$s/"
card "$D/SPACE_META.md" > "$s/README.md"
printf '*.nnue filter=lfs diff=lfs merge=lfs -text\n' > "$s/.gitattributes"
du -sh "$m" "$s"
