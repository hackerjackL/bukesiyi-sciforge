#!/bin/bash
# Qwen3.5-0.8B NPU 推理服务后台启动（本仓 server 入口的薄封装）
cd "$(dirname "$0")/.."
exec python3 server.py --port "${PORT:-8100}" --host 127.0.0.1
