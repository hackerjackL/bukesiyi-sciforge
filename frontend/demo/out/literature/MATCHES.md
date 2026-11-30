# MATCHES — limitation × mechanism connections

> Deterministic lexical matches between verbatim spans. A match is a candidate connection, not a validated gap or a novelty claim.

| Match | Gap | Limitation paper | Mechanism paper | Overlap | Shared metric |
|-------|-----|------------------|-----------------|---------|---------------|
| M-GAP-01-1 | GAP-01 | P1 | P3 | — | memory |
| M-GAP-01-2 | GAP-01 | P1 | P4 | — | memory |
| M-GAP-02-1 | GAP-02 | P2 | P1 | — | memory |
| M-GAP-02-2 | GAP-02 | P2 | P4 | memory | memory |
| M-GAP-03-1 | GAP-03 | P3 | P1 | transformers | retrieval |
| M-GAP-03-2 | GAP-03 | P3 | P2 | — | retrieval |
| M-GAP-04-1 | GAP-04 | P4 | P2 | attention | retrieval |

## M-GAP-01-1 — GAP-01

- Limitation (P1, None): “First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs).”
- Mechanism (P3, None): “This work describes a hardware-efficient algorithm for training linear transformers with the delta rule, which exploits a memory-efficient representation for computing products of Householder matrices [11].”

## M-GAP-01-2 — GAP-01

- Limitation (P1, None): “First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs).”
- Mechanism (P4, None): “We observe that these mechanisms are complementary—gating enables rapid memory erasure while the delta rule facilitates targeted updates.”

## M-GAP-02-1 — GAP-02

- Limitation (P2, None): “However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption.”
- Mechanism (P1, None): “We integrate these selective SSMs into a simplified end-to-end neural network architecture without attention or even MLP blocks (Mamba).”
- Co-mentioned in: P4

## M-GAP-02-2 — GAP-02

- Limitation (P2, None): “However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption.”
- Mechanism (P4, None): “We observe that these mechanisms are complementary—gating enables rapid memory erasure while the delta rule facilitates targeted updates.”

## M-GAP-03-1 — GAP-03

- Limitation (P3, None): “However, these models still underperform transformers especially on tasks that require in-context retrieval.”
- Mechanism (P1, None): “We propose a new class of selective state space models, that improves on prior work on several axes to achieve the modeling power of Transformers while scaling linearly in sequence length.”
- Co-mentioned in: P4

## M-GAP-03-2 — GAP-03

- Limitation (P3, None): “However, these models still underperform transformers especially on tasks that require in-context retrieval.”
- Mechanism (P2, None): “To make BASED competitive with SoTA attention (Dao, 2023) and recurrent (Gu and Dao, 2023) models under wall-clock and throughput metrics, we introduce several IO-aware optimizations.”

## M-GAP-04-1 — GAP-04

- Limitation (P4, None): “Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited.”
- Mechanism (P2, None): “To make BASED competitive with SoTA attention (Dao, 2023) and recurrent (Gu and Dao, 2023) models under wall-clock and throughput metrics, we introduce several IO-aware optimizations.”
