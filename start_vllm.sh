#!/bin/bash
# 启动多个 vLLM 实例，每张卡一个，修改下方 CONFIG 后执行

# --------------------------------------------------------------------------- #
# CONFIG
# --------------------------------------------------------------------------- #

# MODEL_PATH="/home/work/models/Qwen3-8B"
MODEL_PATH="/home/work/mllm_datas/yugan/models/Qwen3-8B"
SERVED_MODEL_NAME="Qwen/Qwen3-8B"

# 使用哪些 GPU（每个 GPU 启动一个实例）
GPU_IDS=(0 1 2 3 4 5 6 7)

# 起始端口，依次递增：8000, 8001, 8002, ...
BASE_PORT=8000

# 每个实例的最大并发数
MAX_NUM_SEQS=256

# --------------------------------------------------------------------------- #

LOG_DIR="$(dirname "$0")/vllm_logs"
mkdir -p "$LOG_DIR"

echo "Starting ${#GPU_IDS[@]} vLLM instance(s)..."
echo "Model: $MODEL_PATH"
echo "Logs : $LOG_DIR"
echo ""

for i in "${!GPU_IDS[@]}"; do
    GPU=${GPU_IDS[$i]}
    PORT=$((BASE_PORT + i))
    LOG="$LOG_DIR/vllm_gpu${GPU}_port${PORT}.log"

    echo "  [GPU $GPU] port $PORT -> $LOG"

    CUDA_VISIBLE_DEVICES=$GPU vllm serve "$MODEL_PATH" \
        --port $PORT \
        --served-model-name "$SERVED_MODEL_NAME" \
        --max-num-seqs $MAX_NUM_SEQS \
        --enable-prefix-caching \
        --dtype bfloat16 \
        > "$LOG" 2>&1 &

    echo $! >> "$LOG_DIR/pids.txt"
done

echo ""
echo "All instances launched. Waiting for ready..."

# 等待所有端口就绪
ALL_READY=0
for i in "${!GPU_IDS[@]}"; do
    PORT=$((BASE_PORT + i))
    for attempt in $(seq 1 60); do
        if curl -s "http://localhost:$PORT/health" > /dev/null 2>&1; then
            echo "  [OK] port $PORT ready"
            break
        fi
        if [ $attempt -eq 60 ]; then
            echo "  [TIMEOUT] port $PORT not ready after 60s, check log: $LOG_DIR/vllm_gpu${GPU_IDS[$i]}_port${PORT}.log"
            ALL_READY=1
        fi
        sleep 5
    done
done

if [ $ALL_READY -eq 0 ]; then
    echo ""
    echo "All vLLM instances ready!"
    echo "Ports: $(for i in "${!GPU_IDS[@]}"; do echo -n "$((BASE_PORT+i)) "; done)"
fi

echo ""
echo "To stop all: kill \$(cat $LOG_DIR/pids.txt)"
