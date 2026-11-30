#!/bin/bash
# Qwen3.5-0.8B Ascend NPU 微调启动脚本
# 对齐 MindSpeed-MM 官方 examples/qwen2.5vl/finetune_qwen2_5_vl_7b.sh 风格
#
# 用法:
#   1. 先用 mm-convert 转换权重（见下方注释命令）
#   2. 修改 LOAD_PATH / 数据路径后 bash 本脚本启动
#
# 注意: 本脚本为单机 8 卡示范，实际卡数请按 NPU 资源调整 NPUS_PER_NODE。

source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 该变量只用于规避 megatron 对齐校验，对 NPU 无效
export CUDA_DEVICE_MAX_CONNECTIONS=1
export ASCEND_SLOG_PRINT_TO_STDOUT=0
export ASCEND_GLOBAL_LOG_LEVEL=3
export TASK_QUEUE_ENABLE=2
export COMBINED_ENABLE=1
export CPU_AFFINITY_CONF=1
export HCCL_CONNECT_TIMEOUT=1200
export NPU_ASD_ENABLE=0
export ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"

NPUS_PER_NODE=8
MASTER_ADDR=localhost
MASTER_PORT=6000
NNODES=1
NODE_RANK=0
WORLD_SIZE=$(($NPUS_PER_NODE*$NNODES))

# === 路径配置（按实际修改）===
MM_DATA="./examples/qwen3_5/data_0.8b.json"
MM_MODEL="./examples/qwen3_5/model_0.8b.json"
MM_TOOL="./mindspeed_mm/tools/tools.json"
LOAD_PATH="ckpt/mm_path/Qwen3.5-0.8B"           # mm-convert 转换后权重
SAVE_PATH="save_dir"

# === 并行/训练配置 ===
TP=1
PP=1
CP=1
MBS=4
GRAD_ACC_STEP=8
DP=$(($WORLD_SIZE/$TP/$PP/$CP))
GBS=$(($MBS*$GRAD_ACC_STEP*$DP))

DISTRIBUTED_ARGS="
    --nproc_per_node $NPUS_PER_NODE \
    --nnodes $NNODES \
    --node_rank $NODE_RANK \
    --master_addr $MASTER_ADDR \
    --master_port $MASTER_PORT
"

# GPT_ARGS: 模型相关参数在 model_0.8b.json 中，训练相关参数在此
GPT_ARGS="
    --use-mcore-models \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --context-parallel-size ${CP} \
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --tokenizer-type NullTokenizer \
    --vocab-size 248320 \
    --seq-length 2048 \
    --make-vocab-size-divisible-by 1 \
    --normalization RMSNorm \
    --use-fused-rmsnorm \
    --swiglu \
    --use-fused-swiglu \
    --lr 1.0e-5 \
    --lr-decay-style cosine \
    --weight-decay 0 \
    --train-iters 10000 \
    --lr-warmup-fraction 0.1 \
    --clip-grad 0.0 \
    --adam-beta1 0.9 \
    --adam-beta2 0.999 \
    --seed 42 \
    --bf16 \
    --load $LOAD_PATH \
    --use-flash-attn \
    --variable-seq-lengths \
    --use-distributed-optimizer \
    --no-load-optim \
    --no-load-rng \
    --no-save-optim \
    --no-save-rng \
    --num-workers 8 \
"

MM_ARGS="
    --mm-data $MM_DATA \
    --mm-model $MM_MODEL \
    --mm-tool $MM_TOOL
"

OUTPUT_ARGS="
    --log-interval 1 \
    --save-interval 500 \
    --eval-interval 500 \
    --eval-iters 100 \
    --save $SAVE_PATH \
    --ckpt-format torch \
"

# 权重转换（首次运行前执行一次）:
# mm-convert Qwen3_5Converter hf_to_mm \
#     --cfg.mm_dir "ckpt/mm_path/Qwen3.5-0.8B" \
#     --cfg.hf_config.hf_dir "ckpt/hf_path/Qwen3.5-0.8B" \
#     --cfg.parallel_config.llm_pp_layers [[24]] \
#     --cfg.parallel_config.vit_pp_layers [[12]] \
#     --cfg.parallel_config.tp_size 1

logfile=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs
torchrun $DISTRIBUTED_ARGS pretrain_vlm.py \
    $GPT_ARGS \
    $MM_ARGS \
    $OUTPUT_ARGS \
    --distributed-backend nccl \
    2>&1 | tee logs/train_${logfile}.log

chmod 440 logs/train_${logfile}.log
find $SAVE_PATH -type d -exec chmod 750 {} \; 2>/dev/null
find $SAVE_PATH -type f -exec chmod 640 {} \; 2>/dev/null

# 性能统计（对齐官版脚本）
STEP_TIME=`grep "elapsed time per iteration" logs/train_${logfile}.log | awk -F ':' '{print $5}' | awk -F '|' '{print $1}' | head -n 150 | tail -n 100 | awk '{sum+=$1} END {if (NR != 0) printf("%.1f",sum/NR)}'`
SAMPLES_PER_SECOND=`awk 'BEGIN{printf "%.3f\n", '${GBS}'*1000/'${STEP_TIME}'}'`
echo "Elapsed Time Per iteration: $STEP_TIME"
echo "Average Samples per Second: $SAMPLES_PER_SECOND"
