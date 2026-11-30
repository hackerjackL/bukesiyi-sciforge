# GAP_REPORT — What shared retrieval bottleneck appears across these four local papers, and which minimal ablation separates memory limits from attention limits?

> Broad-wave gap list. Every gap carries at least one verified cite key from `literature/verified_papers.json`. The 0.8B model is a grounded formatter; human review is required before any gap is treated as established.

| gap-id | gap_type | statement | evidence (cite keys) | priority | confidence |
|--------|----------|-----------|----------------------|----------|------------|
| GAP-01 | generalization_blank | P1 reports the limitation: First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs). No verified method in the supplied corpus is shown to remove this limitation. | @P1 | high | stated |
| GAP-02 | method_blank | P2 reports the limitation: However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption. No verified method in the supplied corpus is shown to remove this limitation. | @P2 | high | stated |
| GAP-03 | unsolved_node | P3 reports the limitation: However, these models still underperform transformers especially on tasks that require in-context retrieval. No verified method in the supplied corpus is shown to remove this limitation. | @P3 | medium | stated |
| GAP-04 | method_blank | P4 reports the limitation: Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited. No verified method in the supplied corpus is shown to remove this limitation. | @P4 | high | stated |
| GAP-05 | method_blank | The method family of @P3 (linear, transformers) has not been evaluated under the limitation reported by @P4: Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited. This is a candidate connection, not a validated gap. | @P3, @P4 | low | low |

## Gap details

### GAP-01 — generalization_blank

- Statement: P1 reports the limitation: First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs). No verified method in the supplied corpus is shown to remove this limitation.
- Evidence: @P1
- Priority: high
- Confidence: stated (stated_limitation)
- Anchor question: Does the result in @P1 generalize beyond its reported setting?
- Suggested perspectives: computational, empirical, qualitative
- Status: open

### GAP-02 — method_blank

- Statement: P2 reports the limitation: However, the efficiency of attention-based models is bottle-necked during inference by the KV-cache’s aggressive memory consumption. No verified method in the supplied corpus is shown to remove this limitation.
- Evidence: @P2
- Priority: high
- Confidence: stated (stated_limitation)
- Anchor question: Can the method family evidenced by @P2 be extended to cover the stated setting?
- Suggested perspectives: theoretical, computational, empirical
- Status: open

### GAP-03 — unsolved_node

- Statement: P3 reports the limitation: However, these models still underperform transformers especially on tasks that require in-context retrieval. No verified method in the supplied corpus is shown to remove this limitation.
- Evidence: @P3
- Priority: medium
- Confidence: stated (stated_limitation)
- Anchor question: What mechanism or method can resolve the open problem evidenced by @P3?
- Suggested perspectives: theoretical, computational, qualitative, empirical
- Status: open

### GAP-04 — method_blank

- Statement: P4 reports the limitation: Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited. No verified method in the supplied corpus is shown to remove this limitation.
- Evidence: @P4
- Priority: high
- Confidence: stated (stated_limitation)
- Anchor question: Can the method family evidenced by @P4 be extended to cover the stated setting?
- Suggested perspectives: theoretical, computational, empirical
- Status: open

### GAP-05 — method_blank

- Statement: The method family of @P3 (linear, transformers) has not been evaluated under the limitation reported by @P4: Linear Transformers have gained attention as efficient alternatives to standard Transformers, but their performance in retrieval and long-context tasks has been limited. This is a candidate connection, not a validated gap.
- Evidence: @P3, @P4
- Priority: low
- Confidence: low (cross_paper_connection)
- Anchor question: Can the method family evidenced by @P3, @P4 be extended to cover the stated setting?
- Suggested perspectives: theoretical, computational, empirical
- Status: open

## Evidence discipline

- `contradiction`, `unsolved_node`, `method_blank`, `data_blank`, and `generalization_blank` follow the SciForge gap-type vocabulary.
- `unstated_limitation` is an evidence gap; it is not proof that no limitation exists.
- `cross_paper_connection` is a low-confidence lexical candidate, not a validated gap.
- No gap may rest on an unverified or absent paper; evidence keys must resolve to `verified_papers.json`.
