#!/usr/bin/env bash
source "$(dirname "$0")/environment.sh"
if [[ $# -ne 5 ]]; then
    echo "Usage: $0 gptq|awq MODEL_ID BF16_DIR|GPTQ_CONFIG DEST AUDIT_DIR" >&2
    exit 2
fi
quant=$1
model=$2
source_path=$3
dest=$4
audit=$5
case "$quant" in
    awq)
        exec "$RAPS_PYTHON" -m raps.quantization.awq "$model" --gptq-config "$source_path" --dest "$dest" --audit-dir "$audit"
        ;;
    gptq)
        if [[ -e "$dest" ]]; then
            echo "Refusing to overwrite $dest" >&2
            exit 1
        fi
        case "$model" in
            qwen35_35b_a3b|glm47_flash)
                exec "$RAPS_PYTHON" -m raps.quantization.gptq_moe --source "$source_path" --dest "$dest" --audit-dir "$audit"
                ;;
            qwen35_27b) devices=1 ;;
            ministral3_14b) devices=2 ;;
            *) echo "Unknown model" >&2; exit 2 ;;
        esac
        exec "$RAPS_PYTHON" "$hif4/HiFloat4/main.py" \
            --model "$source_path" --dtype bfloat16 --trust-remote-code true \
            --hif4w true --hif4_weight_format mxfp4 --gptq true --save_only \
            --gptq_save_path "$dest" --log_dir "$audit" --gptq_percdamp 0.01 \
            --gptq_cal_dataset wikitext2 --gptq_cal_nsamples 512 \
            --gptq_cal_seqlen 1024 --gptq_calib_batch_size 8 \
            --block_size_linear 32 --gptq_parallel_devices "$devices"
        ;;
    *) echo "Unknown quantizer" >&2; exit 2 ;;
esac
