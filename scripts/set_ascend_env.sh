#!/bin/bash
# Ascend NPU 系统级性能优化环境变量
# 来源: ascend-optimization skill + verify-agent-plus 验证

# ===== 流水优化 =====
export TASK_QUEUE_ENABLE=2
export PER_STREAM_QUEUE=1
export MULTI_STREAM_MEMORY_REUSE=1

# ===== CPU 绑核优化 =====
export CPU_AFFINITY_CONF=1

# ===== 内存优化 =====
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512

# ===== 编译优化 =====
export COMBINED_ENABLE=1
export ACLNN_CACHE_LIMIT=100000

# ===== 图编译优化 (vLLM-Ascend) =====
export VLLM_USE_MODELSCOPE=True

# ===== 调试/性能追踪 =====
# export ASCEND_SLOG_PRINT_TO_STDOUT=0
# export ASCEND_GLOBAL_LOG_LEVEL=3

echo "Ascend NPU 环境优化已启用:"
echo "  TASK_QUEUE_ENABLE=$TASK_QUEUE_ENABLE"
echo "  PER_STREAM_QUEUE=$PER_STREAM_QUEUE"
echo "  CPU_AFFINITY_CONF=$CPU_AFFINITY_CONF"
echo "  PYTORCH_NPU_ALLOC_CONF=$PYTORCH_NPU_ALLOC_CONF"
