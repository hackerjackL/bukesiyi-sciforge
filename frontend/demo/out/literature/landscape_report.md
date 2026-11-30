# Landscape Report — What shared retrieval bottleneck appears across these four local papers, and which minimal ablation separates memory limits from attention limits?

> Broad-wave survey produced by the reduced SciForge idea-stage skill. The 0.8B model is a grounded formatter/extractor; human review is required. No novelty judgment is made here.

## Corpus and verification

- Papers: 4
- Source mode: `provided`
- Years: 2023–2024
- Recency ratio (last 2 years): 75%
- Verification: provided or local-metadata only; the 3-layer live arXiv/CrossRef/Semantic Scholar protocol is out of scope for this reduced skill.

## Sub-direction clusters

### Efficiency and systems

- (none in the supplied set)

### Modelling and architecture

- P1 — Mamba: Linear-Time Sequence Modeling with Selective State Spaces
- P2 — Simple linear attention language models balance the recall-throughput tradeoff
- P3 — Parallelizing Linear Transformers with the Delta Rule over Sequence Length
- P4 — GATED DELTA NETWORKS: IMPROVING MAMBA2 WITH DELTA RULE

### Evaluation and data

- (none in the supplied set)

### Applications and grounding

- (none in the supplied set)

## Methodology families

| Paper | Family (rule-based) | Basis |
|-------|---------------------|-------|
| P1 | empirical | benchmark/experiment cues |
| P2 | empirical | benchmark/experiment cues |
| P3 | empirical | benchmark/experiment cues |
| P4 | theoretical | derivation/proof cues |

## Timeline

| Year | Papers |
|------|--------|
| 2023 | P1 |
| 2024 | P2, P3, P4 |

## Per-paper notes

| ID | Title | Problem | Method | Finding | Limitation |
|----|-------|---------|--------|---------|------------|
| P1 | Mamba: Linear-Time Sequence Modeling with Selective State Spaces | This simple change poses a technical challenge for the computation of the model; in fact, all prior SSMs models must be time- and input-invariant in order to be computationally efficient. | Second, even though this change prevents the use of efficient convolutions, we design a hardware-aware parallel algorithm in recurrent mode. | We identify that a key weakness of such models is their inability to perform content-based reasoning, and make several improvements. | First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs). |
| P2 | Simple linear attention language models balance the recall-throughput tradeoff | The natural question is: can we improve the real-world speed and memory-use of language models without comprising on quality? | In this work, we explore whether we can improve language model efficiency (e.g. by reducing memory consumption) without compromising on recall. | Recent work has shown that attention-based language models excel at recall, the ability to ground generations in tokens previously seen in context. | However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption. |
| P3 | Parallelizing Linear Transformers with the Delta Rule over Sequence Length | Transformers with linear attention (i.e., linear transformers) and state-space models have recently been suggested as a viable linear-time alternative to transformers with softmax attention. | This work describes a hardware-efficient algorithm for training linear transformers with the delta rule, which exploits a memory-efficient representation for computing products of Householder matrices [11]. | 3B model for 100B tokens and find that it outperforms recent linear-time baselines such as Mamba [31] and GLA [124] in terms of perplexity and zero-shot performance on downstream tasks. | However, these models still underperform transformers especially on tasks that require in-context retrieval. |
| P4 | GATED DELTA NETWORKS: IMPROVING MAMBA2 WITH DELTA RULE | However, the self-attention component scales quadratically with sequence length, leading to substantial computational demands that pose challenges for both training and inference. | Building on this insight, we introduce the gated delta rule and develop a parallel training algorithm optimized for modern hardware. | We observe that these mechanisms are complementary—gating enables rapid memory erasure while the delta rule facilitates targeted updates. | Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited. |

## Gap identification

The machine-anchored list is `literature/GAP_REPORT.md`; the two must agree.

| gap-id | gap_type | statement | evidence | priority |
|--------|----------|-----------|----------|----------|
| GAP-01 | generalization_blank | P1 reports the limitation: First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs). No verified method in the supplied corpus is shown to remove this limitation. | @P1 | high |
| GAP-02 | method_blank | P2 reports the limitation: However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption. No verified method in the supplied corpus is shown to remove this limitation. | @P2 | high |
| GAP-03 | unsolved_node | P3 reports the limitation: However, these models still underperform transformers especially on tasks that require in-context retrieval. No verified method in the supplied corpus is shown to remove this limitation. | @P3 | medium |
| GAP-04 | method_blank | P4 reports the limitation: Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited. No verified method in the supplied corpus is shown to remove this limitation. | @P4 | high |
| GAP-05 | method_blank | The method family of @P3 (linear, transformers) has not been evaluated under the limitation reported by @P4: Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited. This is a candidate connection, not a validated gap. | @P3, @P4 | low |

## Coverage and caveats

- Gaps derived from `unstated_limitation` are evidence gaps, not claims that no limitation exists.
- `cross_paper_connection` gaps are low-confidence lexical candidates, not validated findings.
- No novelty, truth, or feasibility claim is made by this report.
- The 0.8B model must not be used as the sole source of a citation or a research claim.
