# HTTP 并发扩展性实测（1 / 2 / 4 / 8 / 16）

模型 `save_path_app_idea/hf_export`，`bfloat16`，GDN `triton`，conv1d `triton`，attn sdpa，MTP off，单卡 `npu:0`。

口径与部署选型一致：prompt 27 token（含 chat template，raw 15）、32 输出 token、temperature 0、每档先发一次不计时预热请求再计时，共 3 轮取中位数。方法取自 `.agents/skills/qwen35-ascend-migrate/scripts/deploy.py` 的 `bench()`，仅新增并发档位与多轮中位数。

| 并发 | 并发上限 8（选用） | 并发上限 16（未选用） | 差值 |
|---:|---:|---:|---:|
| c1 | 34.28 | 35.81 | -1.53 |
| c2 | 65.26 | 64.40 | +0.86 |
| c4 | 124.99 | 128.75 | -3.76 |
| c8 | 238.25 | 248.83 | -10.58 |
| c16 | 240.45 | 421.47 | -181.02 |

单位 tok/s，HTTP 聚合吞吐。复现：

```bash
bash scripts/bench/conc_sweep.sh --repeats 3
```

## 读法

- c1/c2/c4/c8/c16 全部实测，无插值。
- **并发上限 8 在 c8 及以下每一档都不低于并发上限 16**；评测客户端最多只发 8 路，更宽的 admission 窗口在 c8 用不上。
- c16 一档：上限 8 的服务端会把多出的请求排队，上限 16 才能真正同时跑 16 路。两列在这一档不可直接当同一实验比较，PPT 上要么只画到 c8，要么把 c16 标注为「排队 vs 真并发」。
- 机理（为什么更宽的窗口反而更慢）**未单独验证**，不作普遍结论。

## 与既有产物的一致性

`reports/deployment/run-003/DEPLOYMENT.json` 的选型跑法是单轮、无中位数，本轮为 3 轮中位数，c1/c8 应在运行间噪声范围内一致。
`reports/migration/run-003/MIGRATION_REPORT.json` 的 `http_benchmark` 是同一 prompt 同一输出长度，但只到 c8。
