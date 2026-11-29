#!/usr/bin/env bash
# Run both GPU services in the supervisor process group.
set -eu
: "${ALOHAMINI_VLN_OPENVO:?path to the OpenVO checkout with Metric3D weights}"
: "${ALOHAMINI_VLN_LIGHTNAV_MODEL:?path to the LightNav-0 checkpoint}"
: "${ALOHAMINI_VLN_GPU_ENV:?path to the CUDA environment}"
: "${ALOHAMINI_VLN_LOG_DIR:?path to the run logs}"
mkdir -p "$ALOHAMINI_VLN_LOG_DIR"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
gpu="$ALOHAMINI_VLN_GPU_ENV/bin"
"$gpu/python" -u -m alohamini.navigation.metric_depth --calibration "$ALOHAMINI_VLN_CALIBRATION" --config "$ALOHAMINI_VLN_CONFIG" --openvo "$ALOHAMINI_VLN_OPENVO" --width "${ALOHAMINI_VLN_DEPTH_WIDTH:-384}" >"$ALOHAMINI_VLN_LOG_DIR/depth.log" 2>&1 &
depth=$!
brain=""
cleanup() {
    if [[ -n "$brain" ]]; then kill "$brain" 2>/dev/null || true; fi
    kill "$depth" 2>/dev/null || true
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
"$gpu/python" -u -c 'import torch,runpy,sys;torch.cuda.set_per_process_memory_fraction(.39);sys.argv=sys.argv[1:];runpy.run_path(sys.argv[0],run_name="__main__")' "$gpu/lightnav-serve" --task vln --backend hf --num_history_frames 8 --model_path "$ALOHAMINI_VLN_LIGHTNAV_MODEL" --host 127.0.0.1 --port 18643 >"$ALOHAMINI_VLN_LOG_DIR/lightnav.log" 2>&1 &
brain=$!
wait -n "$depth" "$brain"
