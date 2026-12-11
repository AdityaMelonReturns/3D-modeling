#!/usr/bin/env bash
# Pull the reconstruction back from the pod and run the local post-processing.
#
#   bash runpod/pull_results.sh <HOST> <PORT>
#
# HOST and PORT come from the pod's "Direct TCP" connect string; they change
# every time a pod is started, so there is no sensible default.
#
# Brings down only what is needed: the text-format sparse model, the dense
# cloud and mesh if they exist, and the logs. Then runs s21_from_colmap.py,
# which georegisters the model, fits planes, and writes the variation table.
set -uo pipefail

HOST=${1:?usage: pull_results.sh <HOST> <PORT>}
PORT=${2:?usage: pull_results.sh <HOST> <PORT>}
KEY=${KEY:-$HOME/.ssh/id_ed25519}
SSH="ssh -o StrictHostKeyChecking=no -o ConnectTimeout=20 root@${HOST} -p ${PORT} -i ${KEY}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/models/House1/colmap"

mkdir -p "$DEST"
echo "=== pulling from ${HOST}:${PORT} ==="

# the sparse model in text form is the essential part -- small, and everything
# downstream reads it
$SSH 'cd /workspace/output/House1_S1 && tar czf - sparse logs 2>/dev/null' \
  | tar xzf - -C "$DEST" --no-same-owner 2>/dev/null \
  && echo "  sparse model + logs: ok" || echo "  !! sparse pull failed"

# dense outputs are optional and large; only fetch if they exist
if $SSH 'test -f /workspace/output/House1_S1/dense/fused.ply' 2>/dev/null; then
  echo "  dense cloud found, pulling..."
  $SSH 'cd /workspace/output/House1_S1 && tar czf - dense/fused.ply dense/meshed.ply 2>/dev/null' \
    | tar xzf - -C "$DEST" --no-same-owner 2>/dev/null && echo "  dense: ok"
else
  echo "  dense: not produced (CUDA build was unavailable) -- sparse is enough"
fi

# find the text model COLMAP wrote and normalise its location
TXT=$(find "$DEST/sparse" -name "images.txt" -printf '%h\n' 2>/dev/null | head -1)
if [ -n "$TXT" ]; then
  mkdir -p "$DEST/sparse_txt"
  cp "$TXT"/*.txt "$DEST/sparse_txt/" 2>/dev/null
  echo "  text model -> models/House1/colmap/sparse_txt"
else
  echo "  !! no images.txt found -- did the mapper register a model?"
  exit 1
fi

echo
echo "=== post-processing ==="
cd "$ROOT/src" && python s21_from_colmap.py "House 1"
