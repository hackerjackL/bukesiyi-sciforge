# Environment and paths

What the Skill needs on the machine, where it finds its code, and what it
deliberately does not ship.

## Hardware and OS

| Item | Value used for the verified run |
|---|---|
| NPU | Ascend 910, 64 GB HBM, single chip for everything this Skill does |
| `npu-smi` | 26.1.1 |
| OS | openEuler 24.03 (LTS-SP3), aarch64 |
| CANN | `/usr/local/Ascend/cann-9.1.0-beta.3` |

## Version pins that bite a fresh machine

| Package | Version | Why it matters |
|---|---|---|
| `torch` | 2.7.1 | must match the `torch_npu` wheel |
| `torch_npu` | 2.7.1.post10 | must match the installed CANN/driver |
| `transformers` | 5.13.1 | supplies the upstream Qwen3.5 implementation used as the alignment reference |
| `triton` | 3.2.0 (runtime) | provided by `triton-ascend`; **do not** install a separate `triton==` pin on top — it replaces the Ascend backend |
| `triton-ascend` | 3.2.1 | provides `triton/backends/ascend` |
| Python | 3.12 | — |

`pip list` reports `triton 3.9.0` on some images while the code that executes is
3.2.0: `triton-ascend` installs its own `triton/` tree over whatever pip
unpacked and does not rewrite the dist-info metadata. Trust
`triton.__version__` at runtime, not `pip list`.

## External dependencies the Skill does not vendor

`assets/repo/` is the **project** code closure — every project-local import
resolves inside it. These third-party / framework packages are installed on the
host instead:

| Dependency | Needed for | Notes |
|---|---|---|
| `torch`, `torch_npu` | everything | wheels must match CANN/driver |
| `transformers`, `safetensors`, `tokenizers` | checkpoint loading, HF reference | — |
| `triton-ascend` | the Triton GDN / conv1d kernels | see the pin warning above |
| `fastapi`, `uvicorn`, `pydantic` | `server.py` | — |
| `einops`, `scipy`, `numpy` | model code | — |
| `mindspeed` | `mindspeed_mm.fsdp.ops` | source install, e.g. `/opt/MindSpeed-26.1` |
| `megatron-core` | `mindspeed_mm/__init__.py` when `NON_MEGATRON` is unset | source install, e.g. `/opt/Megatron-LM` |
| `fla`, `fla_npu`, `causal_conv1d` | **optional** | not installed on the verified host; guarded imports, only needed for the `ascendc` / GPU-fla arms |

Install the host side with:

```bash
pip install -r <open-source-repo>/requirements.txt
# mindspeed + megatron-core are source installs; follow the MindSpeed-MM 26.1 steps
```

`requirements.txt` lives in the open-source repository, not in this Skill.

## Where the Skill finds its code

`scripts/_repo_root.py` resolves, in order:

1. `--repo-root` / `QWEN35_REPO_ROOT` (explicit wins);
2. **`assets/repo/`** — the copy vendored inside this Skill. It wins over an
   enclosing checkout on purpose, so the Skill always runs the code it shipped
   with and cannot drift when the surrounding repository moves;
3. the nearest ancestor holding both `server.py` and `mindspeed_mm/`;
4. an ancestor holding `server.py` alone.

If none match, the Skill prints the directories it searched and exits non-zero
rather than pointing `server.py` at the wrong path.

## What `assets/repo/` contains

The mechanical import closure of the three entry points the Skill runs
(`server.py`, `evaluation/final/align_hf_logits.py`,
`tests/test_npu_operators.py`), i.e. `server.py`, `cann_ops/`, the Qwen3.5 and
GDN parts of `mindspeed_mm/`, and the two scripts themselves — 190 `.py` files,
about 3 MB. Every project-local import resolves inside the tree; that is
checked mechanically, not by eye.

## Paths the Skill writes to

| path | default |
|---|---|
| report directory | `<repo-root>/reports/migration/run-<timestamp>` (override with `--out`) |
| deployment state | `<out>/DEPLOYMENT.json` |
| server log | `<out>/server.log` |

Nothing is written outside `--out` except the deployment state file.

## What is deliberately not shipped here

- **Model weights.** Not committed anywhere. Download a Qwen3.5-0.8B
  HuggingFace checkpoint and pass `--model-path`.
- **Datasets.** Not committed. See `references/dataset-precision.md` for the
  COCO subset used by the fine-tuning precision gate and how to fetch it.
- **The rest of the open-source repository** (training entry points, SciForge
  console, evaluation suites beyond the two the Skill runs). It is at
  <https://gitcode.com/GewisLab/bukesiyi-sciforge>.
