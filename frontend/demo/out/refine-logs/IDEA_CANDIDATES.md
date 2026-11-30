# IDEA_CANDIDATES — model proposals

## IDEA-001 — In-context retrieval performance comparison

The proposed model aims to improve on prior work by scaling linearly in sequence length, yet it fails to outperform transformers on in-context retrieval tasks. Therefore, the minimal experiment must demonstrate whether the model achieves superior performance in in-context retrieval compared to existing transformers.

## IDEA-002 — Lightweight SSMs for inference speed

We propose a neural network architecture where SSMs act as the core compute unit, yet the prediction must remain minimally computationally expensive by leveraging a lightweight, non-attention-based module that bypasses the KV-cache. The model's efficiency is therefore predicted to improve significantly by integrating the selective SSMs directly into the minimal backbone, thereby avoiding the bottleneck caused by aggressive memory consumption during inference. This minimal experiment confirms whether the proposed architecture can maintain inference speed without attention mechanisms.

## IDEA-003 — Householder Matrix Efficiency in Linear Transformers

The proposed hardware-efficient delta rule algorithm for linear transformers should avoid focusing on inputs that are specifically unimportant to the model's training, as a key limitation of prior models. This prediction is falsifiable if the algorithm demonstrates that a subset of inputs is irrelevant for training, which would contradict the ability to select data based on input relevance. A minimal experiment should test whether the algorithm's memory-efficient representation for computing Householder matrix products helps reduce the computational cost of irrelevant inputs in a linear transformer setting.

