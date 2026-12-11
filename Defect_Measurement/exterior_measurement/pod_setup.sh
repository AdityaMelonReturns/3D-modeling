#!/usr/bin/env bash
# One-time setup on a RunPod GPU pod for segment_sam3.py.
# Run from /workspace/ext after the code + data have been copied there.
set -euo pipefail
cd "$(dirname "$0")"
pip install -q --upgrade "transformers>=5.0" accelerate pillow numpy
python segment_sam3.py --check
if ! hf auth whoami >/dev/null 2>&1; then
  echo "NOT LOGGED IN to Hugging Face - run:  hf auth login   (paste your own token; facebook/sam3 is gated)"
  exit 1
fi
python segment_sam3.py --limit 2
echo "smoke test ok - full run:  nohup python segment_sam3.py > sam3.log 2>&1 &"
