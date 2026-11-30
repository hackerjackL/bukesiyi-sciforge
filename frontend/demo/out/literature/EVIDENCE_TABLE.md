# EVIDENCE_TABLE — verbatim spans from the supplied abstracts

> All quotes are extracted by sentence rules from `verified_papers.json`. No model generated these spans.

| Paper | Method | Limitations | Mechanisms | Metrics | Settings |
|-------|--------|-------------|------------|---------|----------|
| P1 | Mamba | 3 | 4 | perplexity, throughput, memory | 0 |
| P2 | BASED | 5 | 3 | perplexity, recall, accuracy, throughput, memory | 0 |
| P3 | Ld2 | 5 | 3 | perplexity, retrieval, recall, memory | 0 |
| P4 | GATED DELTA NETWORKS | 3 | 5 | retrieval, memory | 0 |

## P1 — Mamba: Linear-Time Sequence Modeling with Selective State Spaces

- Limitation spans:
  - “First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs).”
  - “We overcome this with a hardware-aware algorithm that computes the model recurrently with a scan instead of convolution, but does not materialize the expanded state in order to avoid IO access between different levels of the GPU memory hierarchy.”
  - “(ii) Fast training and inference: computation and memory scales linearly in sequence length during training, and unrolling the model autoregressively during inference requires only constant time per step since it does not require a cache of previous elements.”
- Mechanism spans:
  - “Second, even though this change prevents the use of efficient convolutions, we design a hardware-aware parallel algorithm in recurrent mode.”
  - “We integrate these selective SSMs into a simplified end-to-end neural network architecture without attention or even MLP blocks (Mamba).”
  - “We propose a new class of selective state space models, that improves on prior work on several axes to achieve the modeling power of Transformers while scaling linearly in sequence length.”
  - “Building on intuition based on important synthetic tasks such as selective copy and induction heads, we design a simple selection mechanism by parameterizing the SSM parameters based on the input.”

## P2 — Simple linear attention language models balance the recall-throughput tradeoff

- Limitation spans:
  - “However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption.”
  - “Overall, BASED expands the Pareto frontier of the throughput-recall tradeoff space beyond prior architectures. *Equal contribution 1Stanford University 2University of Buffalo.”
  - “On the other hand, the throughput of attention-based models is bottle-necked during training by quadratic compute complexity and during inference by aggressive memory consumption.”
  - “1 Motivated by these observations, we explore the Pareto frontier of the tradeoff between high-recall and high-throughput models.”
  - “Since generation throughput is bottle-necked by memory consumption, we vary hyperparameters (e.g. model dimension) that affect the size of the recurrent state during generation and demonstrate a fundamental recall-memory tradeoff that holds across architecture classes (Figure 2).”
- Mechanism spans:
  - “We propose BASED a simple architecture combining linear and sliding window attention.”
  - “We combine these two techniques into a single architecture, which we call BASED (Figure 1, right).”
  - “To make BASED competitive with SoTA attention (Dao, 2023) and recurrent (Gu and Dao, 2023) models under wall-clock and throughput metrics, we introduce several IO-aware optimizations.”

## P3 — Parallelizing Linear Transformers with the Delta Rule over Sequence Length

- Limitation spans:
  - “However, these models still underperform transformers especially on tasks that require in-context retrieval.”
  - “While more expressive variants of linear transformers which replace the additive update in linear transformers with the delta rule [DeltaNet; 101] have been found to be more effective at associative recall, existing algorithms for training such models do not parallelize over sequence length and are thus inefficient to train on modern hardware.”
  - “However, the complexity of attention is quadratic in sequence length, and hence it is a fundamentally expensive primitive.”
  - “However, despite The parallel DeltaNet layer is made available as part of the FLASHLINEARATTENTION library [124, 123]: https://github.com/fla-org/flash-linear-attention 38th Conference on Neural Information Processing Systems (NeurIPS 2024). the competitive language modeling performance, these models have been shown to underperform transformers on recall-intensive tasks [6, 7], which is important for many practical downstream tasks of interest (e.g., in retrieval-augmented generation [53]).”
  - “The recurrent form requires fewer 2 FLOPs but cannot be parallelized across sequence length1 and the elementwise operations involved in recurrence moreover cannot make use of specialized matmul accelerators (e.g., tensor cores).”
- Mechanism spans:
  - “This work describes a hardware-efficient algorithm for training linear transformers with the delta rule, which exploits a memory-efficient representation for computing products of Householder matrices [11].”
  - “This work describes a hardware-efficient training algorithm for DeltaNets which parallelizes the forward/backward passes across sequence length.”
  - “Finally, we experiment with a hybrid approach where we combine DeltaNet layers with sliding attention layers or global attention layers, and find that these hybrid models can improve upon ordinary transformers, as well as the pure DeltaNet transformer.”

## P4 — GATED DELTA NETWORKS: IMPROVING MAMBA2 WITH DELTA RULE

- Limitation spans:
  - “Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited.”
  - “Mamba2 addresses this limitation by introducing a simple gated update rule, St = αtSt−1 + vtk⊺ t , which uniformly decays all key-value associations at each time step by a dynamic ratio, αt ∈(0, 1). ∗Equation contribution.”
  - “1 Published as a conference paper at ICLR 2025 However, this approach does not account for the varying importance of different key-value associations, potentially leading to inefficient memory utilization.”
- Mechanism spans:
  - “We observe that these mechanisms are complementary—gating enables rapid memory erasure while the delta rule facilitates targeted updates.”
  - “Building on this insight, we introduce the gated delta rule and develop a parallel training algorithm optimized for modern hardware.”
  - “Our proposed architecture, Gated DeltaNet, consistently surpasses existing models like Mamba2 and DeltaNet across multiple benchmarks, including language modeling, commonsense reasoning, in-context retrieval, length extrapolation, and long-context understanding.”
  - “We further enhance performance by developing hybrid architectures that combine Gated DeltaNet layers with sliding window attention or Mamba2 layers, achieving both improved training efficiency and superior task performance.”
  - “Recognizing the complementary advantages of the gated update rule and the delta rule in memory management, we propose the gated delta rule, a simple and intuitive mechanism that combines both approaches.”
