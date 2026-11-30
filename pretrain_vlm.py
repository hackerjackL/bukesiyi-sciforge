#!/usr/bin/env python3
"""
Qwen3.5-0.8B Ascend NPU 训练入口（MindSpeed-MM 官方 pretrain_vlm.py 风格）

对齐 MindSpeed-MM 官方 pretrain_vlm.py 的入口结构:
  - model_provider:               构建 VLMModel（image_encoder + text_decoder）
  - train_valid_test_datasets_provider: build_mm_dataset + build_mm_dataloader
  - forward_step:                 前向计算（VLMModel 输出 + CrossEntropyLoss）
  - pretrain:                     调用 mindspeed_mm.training.pretrain 启动训练

用法（examples/qwen3_5/finetune_qwen3_5_0.8b.sh）:
    torchrun --nproc_per_node=8 pretrain_vlm.py \
        --mm-data examples/qwen3_5/data_0.8b.json \
        --mm-model examples/qwen3_5/model_0.8b.json \
        --mm-tool mindspeed_mm/tools/tools.json \
        --use-mcore-models --use-fused-rmsnorm --swiglu --use-fused-swiglu \
        --use-flash-attn --bf16 --distributed-backend nccl

注意: 本入口为对齐 MM 框架结构的占位实现,实际训练需安装完整的 mindspeed-mm + megatron-lm,
本文件不重新实现分布式训练逻辑,仅委托给 mindspeed_mm.training.pretrain。
"""
import sys
from pathlib import Path
from copy import deepcopy
from functools import partial
from typing import Dict, Any

# 确保本仓库下的 mindspeed_mm 可被 import
sys.path.insert(0, str(Path(__file__).parent))

# 昇腾 NPU 后端注册（副作用 import，必须在最前）
import torch_npu  # noqa: F401
from torch_npu.contrib import transfer_to_npu  # noqa: F401

# MM 框架核心依赖（缺失时给出清晰错误，不静默降级）
try:
    import mindspeed.megatron_adaptor  # noqa: F401  触发 patch_features
    from mindspeed.megatron_adaptor import get_mindspeed_args
    from megatron.core import mpu
    from megatron.core.enums import ModelType
    from megatron.training import get_args, print_rank_0
    from megatron.training.utils import average_losses_across_data_parallel_group
except ImportError as e:
    raise ImportError(
        f"MindSpeed-MM 训练入口依赖缺失: {e}. "
        f"请安装 mindspeed + megatron-lm（参考 MM 官方 README），"
        f"或退回使用 scripts/train.py 作为单机 fallback。"
    )

from mindspeed_mm.configs.config import mm_extra_args_provider
from mindspeed_mm.data import build_mm_dataloader, build_mm_dataset
from mindspeed_mm.data.data_utils.utils import build_iterations
from mindspeed_mm.models.vlm_model import VLMModel
from mindspeed_mm.patchs import dummy_optimizer_patch  # noqa: F401  注册占位 patch
from mindspeed_mm.training import pretrain
from mindspeed_mm.utils.transformer_model_config import get_model_config
from mindspeed_mm.utils.hetero_parallel import change_parallel_state, apply_hetero_parallel_hooks  # noqa: F401


def _configure_modules(vlm_config, modules):
    """按官版 pretrain_vlm.py 配置各 module（image_encoder/audio_encoder/text_decoder）。"""
    module_configs = {
        'image_encoder': _configure_image_encoder,
        'text_decoder': _configure_text_decoder,
    }
    for module_name, config_func in module_configs.items():
        if module_name in modules and hasattr(vlm_config, module_name):
            config_func(vlm_config)
        else:
            setattr(vlm_config, module_name, None)


def _configure_image_encoder(vlm_config):
    vlm_config.image_encoder.vision_encoder = get_model_config(vlm_config.image_encoder.vision_encoder)
    vlm_config.image_encoder.vision_projector = get_model_config(vlm_config.image_encoder.vision_projector)


def _configure_text_decoder(vlm_config):
    vlm_config.text_decoder = get_model_config(vlm_config.text_decoder)


def _apply_freezing(model, vlm_config):
    """冻结 vision encoder（Qwen3.5-0.8B 默认 freeze ViT）。"""
    has_image = hasattr(vlm_config, 'image_encoder') and vlm_config.image_encoder is not None
    freeze_image = has_image and getattr(vlm_config.image_encoder.vision_encoder, 'freeze', True)
    if freeze_image:
        for p in model.image_encoder.parameters():
            p.requires_grad = False


def model_provider(pre_process=True, post_process=True, modules=None):
    """构建 Qwen3.5-0.8B VLMModel（对齐官版 pretrain_vlm.py: model_provider）。"""
    if modules is None:
        modules = ['image_encoder', 'text_decoder']

    args = get_args()
    print_rank_0("building Qwen3.5-0.8B VLMModel ...")
    vlm_config = deepcopy(args.mm.model)
    vlm_config.pre_process = pre_process
    vlm_config.post_process = post_process
    _configure_modules(vlm_config, modules)

    model = VLMModel(vlm_config)

    if getattr(args, 'hetero_parallel', False):
        print_rank_0("apply hetero parallel ...")
        apply_hetero_parallel_hooks(model)

    _apply_freezing(model, vlm_config)
    return model


def train_valid_test_datasets_provider(train_val_test_num_samples):
    """构建 train/valid/test 数据集与 dataloader（对齐官版签名）。"""
    args = get_args()
    data_config = args.mm.data

    datasets = build_mm_dataset(data_config.dataset_param)
    build_dataloader = lambda ds: build_mm_dataloader(
        ds,
        data_config.dataloader_param,
        process_group=mpu.get_data_parallel_group(),
        dataset_param=data_config.dataset_param,
        consumed_samples=args.consumed_train_samples,
    )

    if isinstance(datasets, tuple) and len(datasets) == 2:
        train_dataset, valid_dataset = datasets
        train_dataloader = build_dataloader(train_dataset)
        valid_dataloader = build_dataloader(valid_dataset)
        train_dataloader, valid_dataloader, test_dataloader = build_iterations(
            train_dataloader, valid_dataloader
        )
    else:
        train_dataset = datasets
        train_dataloader = build_dataloader(train_dataset)
        train_dataloader, valid_dataloader, test_dataloader = build_iterations(train_dataloader)

    return train_dataloader, valid_dataloader, test_dataloader


def forward_step(data_iterator, model):
    """前向计算一步（对齐官版 forward_step: 返回 (output, loss_reducer)）。"""
    batch = next(data_iterator)
    output = model(batch)
    # VLMModel 内部已计算 loss；此处做跨数据并行组平均
    loss = output.loss if hasattr(output, 'loss') else output[1]
    loss_reducer = average_losses_across_data_parallel_group([loss])
    return output, loss_reducer


if __name__ == "__main__":
    train_valid_test_datasets_provider.is_distributed = True
    pretrain(
        train_valid_test_datasets_provider,
        model_provider,
        ModelType.encoder_or_decoder,
        forward_step,
        extra_args_provider=mm_extra_args_provider,
        args_defaults={"dataloader_type": "external"},
    )
