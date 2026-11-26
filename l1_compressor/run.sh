#!/usr/bin/env bash
# Usage: bash run.sh pairs | h | quality | weights | train | labels | features | probes | v1 | test [options]
# GPUS picks the cards, for example GPUS=2,3,6,7. Run `source env.sh` at the repository root first.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${L1C_PYTHON:-$(command -v python3)}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$HERE:$HERE/train:$HERE/fast_slow:$HERE/acceptance${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${GPUS:-0}"
IFS=, read -r -a cards <<< "$CUDA_VISIBLE_DEVICES"
count="${#cards[@]}"
# One process per card for the scripts that split their work into parts.
per_card() {
    local script="$1"; shift
    local i=0
    for card in "${cards[@]}"; do
        CUDA_VISIBLE_DEVICES="$card" "$PYTHON" "$script" "$@" --part "$i" --parts "$count" --device cuda:0 &
        i=$((i + 1))
    done
    wait
}
stage="${1:-}"
[[ $# -gt 0 ]] && shift
cd "$HERE"
case "$stage" in
    pairs) exec "$PYTHON" data/build_pairs.py "$@" ;;
    h) per_card data/extract_h.py "$@" ;;
    quality) exec "$PYTHON" fast_slow/quality.py "$@" ;;
    weights) exec "$PYTHON" fast_slow/weights.py --device cuda:0 "$@" ;;
    train) exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$count" train/train_l1c.py "$@" ;;
    labels) exec "$PYTHON" acceptance/labels.py "$@" ;;
    features)
        i=0
        for card in "${cards[@]}"; do
            CUDA_VISIBLE_DEVICES="$card" "$PYTHON" acceptance/features.py "$@" --shard "$i" --shards "$count" --device cuda:0 &
            i=$((i + 1))
        done
        wait
        CUDA_VISIBLE_DEVICES="${cards[0]}" exec "$PYTHON" acceptance/features.py "$@" --shards "$count" --merge ;;
    probes) exec "$PYTHON" acceptance/probes.py --device cuda:0 "$@" ;;
    v1)
        "$PYTHON" fast_slow/v1/numerics_check.py
        "$PYTHON" fast_slow/v1/fast_slow.py --device cuda:0 "$@"
        "$PYTHON" fast_slow/v1/numerics_check.py
        exec "$PYTHON" fast_slow/v1/top_waveforms.py ;;
    test) exec "$PYTHON" -m unittest discover -s "$HERE/tests" -p 'test_*.py' ;;
    *) printf 'Usage: bash run.sh pairs|h|quality|weights|train|labels|features|probes|v1|test [options]\n' >&2; exit 2 ;;
esac
