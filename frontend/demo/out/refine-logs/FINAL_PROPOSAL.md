# FINAL_PROPOSAL — Qwen3.5-0.8B generated proposals

**Problem anchor:** What shared retrieval bottleneck appears across these four local papers, and which minimal ablation separates memory limits from attention limits?

> Model-written proposals. Each is grounded in two verbatim spans; no experiment was run.

## 1. In-context retrieval performance comparison

The proposed model aims to improve on prior work by scaling linearly in sequence length, yet it fails to outperform transformers on in-context retrieval tasks. Therefore, the minimal experiment must demonstrate whether the model achieves superior performance in in-context retrieval compared to existing transformers.

**Verbatim evidence:**

- limitation [P3] “However, these models still underperform transformers especially on tasks that require in-context retrieval.” — URL https://arxiv.org/abs/2406.06484
- mechanism [P1] “We propose a new class of selective state space models, that improves on prior work on several axes to achieve the modeling power of Transformers while scaling linearly in sequence length.” — URL https://arxiv.org/abs/2312.00752

## 2. Lightweight SSMs for inference speed

We propose a neural network architecture where SSMs act as the core compute unit, yet the prediction must remain minimally computationally expensive by leveraging a lightweight, non-attention-based module that bypasses the KV-cache. The model's efficiency is therefore predicted to improve significantly by integrating the selective SSMs directly into the minimal backbone, thereby avoiding the bottleneck caused by aggressive memory consumption during inference. This minimal experiment confirms whether the proposed architecture can maintain inference speed without attention mechanisms.

**Verbatim evidence:**

- limitation [P2] “However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption.” — URL https://arxiv.org/abs/2402.18668
- mechanism [P1] “We integrate these selective SSMs into a simplified end-to-end neural network architecture without attention or even MLP blocks (Mamba).” — URL https://arxiv.org/abs/2312.00752

## 3. Householder Matrix Efficiency in Linear Transformers

The proposed hardware-efficient delta rule algorithm for linear transformers should avoid focusing on inputs that are specifically unimportant to the model's training, as a key limitation of prior models. This prediction is falsifiable if the algorithm demonstrates that a subset of inputs is irrelevant for training, which would contradict the ability to select data based on input relevance. A minimal experiment should test whether the algorithm's memory-efficient representation for computing Householder matrix products helps reduce the computational cost of irrelevant inputs in a linear transformer setting.

**Verbatim evidence:**

- limitation [P1] “First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs).” — URL https://arxiv.org/abs/2312.00752
- mechanism [P3] “This work describes a hardware-efficient algorithm for training linear transformers with the delta rule, which exploits a memory-efficient representation for computing products of Householder matrices [11].” — URL https://arxiv.org/abs/2406.06484

> Human review is mandatory; novelty and feasibility are not verified.
