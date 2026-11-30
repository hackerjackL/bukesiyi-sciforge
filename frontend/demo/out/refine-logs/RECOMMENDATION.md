# Recommended proposal

**Problem anchor:** What shared retrieval bottleneck appears across these four local papers, and which minimal ablation separates memory limits from attention limits?

**Candidate:** IDEA-003 · Householder Matrix Efficiency in Linear Transformers

**Verifier overall:** 3.338 (rank 1) · mechanical rank 3

- Model proposal: The proposed hardware-efficient delta rule algorithm for linear transformers should avoid focusing on inputs that are specifically unimportant to the model's training, as a key limitation of prior models. This prediction is falsifiable if the algorithm demonstrates that a subset of inputs is irrelevant for training, which would contradict the ability to select data based on input relevance. A minimal experiment should test whether the algorithm's memory-efficient representation for computing Householder matrix products helps reduce the computational cost of irrelevant inputs in a linear transformer setting.

**Verbatim evidence:**

- limitation [P1] “First, we identify a key limitation of prior models: the ability to efficiently select data in an input-dependent manner (i.e. focus on or ignore particular inputs).”
- mechanism [P3] “This work describes a hardware-efficient algorithm for training linear transformers with the delta rule, which exploits a memory-efficient representation for computing products of Householder matrices [11].”

**Nearest prior art:** P1 · Mamba: Linear-Time Sequence Modeling with Selective State Spaces · similarity 0.184

> This recommendation is a learned-verifier ranking over the existing pool; it is not human gold and not a novelty proof.
