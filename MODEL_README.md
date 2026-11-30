---
# 模型元数据 (HuggingFace 风格)
# 由 AtomCode Agent 自动生成

tags:
  - qwen
  - qwen3.5
  - qwen3.5-0.8b
  - ascend
  - npu
  - huawei
  - cann
  - torch-npu
  - mindspeed
  - text-generation
  - multimodal
  - vision-language
  - linear-attention
  - delta-rule
  - fsdp
  - bf16
  - chinese
  - model-agent-tagged

# 许可证
license: apache-2.0

# 模型信息
model-index:
  - name: Qwen3.5-0.8B-Ascend
    results: []

# 数据集信息
datasets:
  - COCO2017
  - VisDrone
  - HERB

# 语言
language:
  - zh
  - en

# 任务类型
task:
  - text-generation
  - image-to-text
  - visual-question-answering

# 推理类型
inference:
  - text-generation
  - chat
  - vision

# 硬件要求
hardware:
  - ascend-910
  - ascend-910b
  - ascend-910c

# 框架
framework:
  - pytorch
  - torch-npu
  - mindspeed

# 模型大小
size:
  parameters: 0.8B
  parameters_full: 771212288

# 模型描述
model_description: |
  Qwen3.5-0.8B Ascend NPU 适配版本，基于 MindSpeed 框架实现，
  支持 FSDP 分布式训练、BF16 混合精度、昇腾亲和算子优化。

# 模型特点
features:
  - Linear Attention (Delta Rule)
  - Full Attention 交替
  - RoPE 位置编码 (θ=10M)
  - SwiGLU 激活函数
  - RMSNorm 归一化
  - 多模态视觉理解

# 性能指标
performance:
  precision: bf16
  distributed: FSDP
  optimization: fused-ops

# 相关链接
links:
  - name: Qwen Official
    url: https://github.com/QwenLM
  - name: MindSpeed
    url: https://gitee.com/ascend/MindSpeed
  - name: torch-npu
    url: https://gitee.com/ascend/pytorch

# 维护信息
maintainers:
  - name: GewisLab
    email: contact@example.com

# 版本信息
version: 1.0.0
last_updated: 2025-01-15

---

# Qwen3.5-0.8B Ascend NPU 模型仓库

这是 **Qwen3.5-0.8B** 模型在 **华为昇腾 NPU (Ascend 910)** 上的适配版本模型仓库。

## 模型信息

| 属性 | 值 |
|------|-----|
| 模型名称 | Qwen3.5-0.8B-Ascend |
| 基础模型 | Qwen/Qwen3.5-0.8B |
| 参数量 | 0.8B (771,212,288) |
| 架构 | Dense Transformer with Linear Attention |
| 隐藏层维度 | 1024 |
| 中间层维度 | 3584 |
| 层数 | 24 |
| 注意力头数 | 8 |
| KV 头数 | 2 |
| 头维度 | 256 |
| 最大位置编码 | 262,144 |
| 词表大小 | 248,320 |
| 注意力模式 | Linear + Full Attention 交替 |
| 激活函数 | SwiGLU |
| 归一化 | RMSNorm |
| 位置编码 | RoPE (θ=10M) |

## 适配特性

### 昇腾 NPU 优化

- **融合算子**: RMSNorm、RoPE、Flash Attention、SwiGLU
- **CANN 原生算子**: C++ 级自定义算子实现
- **FSDP 分布式训练**: 支持多卡/多机训练
- **BF16 混合精度**: 自动混合精度训练
- **内存优化**: 梯度检查点、KV Cache 优化

### 多模态能力

- 视觉理解 (图像描述、视觉问答)
- 无人机航拍分析
- 中药材识别
- 工业视觉质检

## 文件说明

```
├── config.json              # 模型配置
├── pytorch_model.bin        # PyTorch 权重 (Git LFS)
├── model.safetensors        # SafeTensors 权重 (Git LFS)
├── tokenizer.json           # 分词器
├── tokenizer_config.json    # 分词器配置
├── vocab.json               # 词表
├── merges.txt               # BPE 合并规则
├── special_tokens_map.json  # 特殊 token 映射
├── README.md                # 本文档
└── .gitattributes           # Git LFS 配置
```

## 使用方法

### 安装依赖

```bash
pip install torch torch-npu transformers
```

### 加载模型

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "GewisLab/qwen3_5_0.8B_ascend",
    trust_remote_code=True,
    device_map="npu:0"
)
tokenizer = AutoTokenizer.from_pretrained(
    "GewisLab/qwen3_5_0.8B_ascend",
    trust_remote_code=True
)

# 推理
inputs = tokenizer("你好，请介绍一下自己。", return_tensors="pt").to("npu:0")
outputs = model.generate(**inputs, max_new_tokens=512)
print(tokenizer.decode(outputs[0]))
```

## 代码仓库

完整的训练、推理、优化代码请访问：

**<https://gitcode.com/GewisLab/bukesiyi-sciforge>**（获奖作品开源仓，显示名 `不可思议sciforge`）

模型权重不随代码仓库分发，请从 HuggingFace `Qwen/Qwen3.5-0.8B` 获取后放到
`models/Qwen3.5-0.8B/`。

## 许可证

Apache License 2.0

## 致谢

- [Qwen Team](https://github.com/QwenLM) 提供原始模型
- [MindSpeed](https://gitee.com/ascend/MindSpeed) 昇腾分布式训练框架
- [torch-npu](https://gitee.com/ascend/pytorch) 昇腾 PyTorch 后端
