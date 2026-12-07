#!/usr/bin/env bash
set -euo pipefail
if (( $# < 2 )); then
    echo "Usage: $0 SCENE_DIR OUTPUT_DIR [--skip-masks] [training options...]" >&2
    exit 2
fi
scene=$(realpath "$1")
out=$(realpath -m "$2")
shift 2
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [[ ${1:-} == --skip-masks ]]; then
    shift
    # An old prepared scene may have only the original SAM candidates.
    candidate_override=false
    for arg in "$@"; do
        case "$arg" in
            --candidates|--candidates=*|--candidate-suffix|--candidate-suffix=*) candidate_override=true ;;
        esac
    done
    if ! "$candidate_override" && [[ -d "$scene/sam" ]] &&
        [[ -z $(find "$scene/sam" -name '*_sam3.npz' -print -quit) ]] &&
        [[ -n $(find "$scene/sam" -name '*_nms.npz' -print -quit) ]]; then
        echo "Using previously prepared SAM candidates (*_nms.npz)." >&2
        set -- --candidate-suffix _nms "$@"
    fi
else
    : "${SAM3_CHECKPOINT:?Set SAM3_CHECKPOINT to sam3.pt or reuse precomputed masks with --skip-masks}"
    : "${CROPFORMER_ROOT:?Set CROPFORMER_ROOT to the CropFormer source directory}"
    : "${CROPFORMER_CHECKPOINT:?Set CROPFORMER_CHECKPOINT to the local weights}"
    "${CROPFORMER_PYTHON:-python}" "$root/generate_entity_masks.py" "$scene" \
        --cropformer "$CROPFORMER_ROOT" --checkpoint "$CROPFORMER_CHECKPOINT" \
        --config "${CROPFORMER_CONFIG:-$CROPFORMER_ROOT/configs/entityv2/entity_segmentation/cropformer_hornet_3x.yaml}"
    PYTHONPATH="${SAM3_ROOT:+$SAM3_ROOT:}${PYTHONPATH:-}" "${SAM3_PYTHON:-python}" "$root/generate_sam3_masks.py" "$scene" "$scene/sam" --checkpoint "$SAM3_CHECKPOINT"
fi
exec "${PANGAUSSIAN_PYTHON:-python}" "$root/train_pangaussian.py" -s "$scene" -m "$out" --reciprocal --resolution 1.5 --squared-anchor --steps 2000 --stride 4 --view-storage recompute --fused-adam "$@"
