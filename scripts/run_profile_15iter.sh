#!/bin/bash
cd /workspace/qwen3_5_0.8B_ascend
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export CUDA_DEVICE_MAX_CONNECTIONS=1 ASCEND_SLOG_PRINT_TO_STDOUT=0 ASCEND_GLOBAL_LOG_LEVEL=3
export TASK_QUEUE_ENABLE=2 COMBINED_ENABLE=1 CPU_AFFINITY_CONF=1
export HCCL_CONNECT_TIMEOUT=1200 NPU_ASD_ENABLE=0 ASCEND_LAUNCH_BLOCKING=0
export ACLNN_CACHE_LIMIT=100000 PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export OMP_NUM_THREADS=1
exec torchrun --nproc_per_node 2 --master_port 6343 mindspeed_mm/fsdp/train/trainer.py examples/qwen3_5/qwen3_5_0.8B_profile_config.yaml
