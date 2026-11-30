# Chinese structured retention — final app-idea SFT

Setup: 25 held-out paper groups (4 papers each) from
`data/agentic/benchmark_groups.json`; greedy decoding through `server.py` with
KV cache + batched decode. The reference labels are a proxy, not human gold.

| task | metric | base | app-idea SFT |
|---|---|---|---|
| survey | JSON/schema | 1.00 | 1.00 |
| survey | citation valid | 0.96 | **1.00** |
| survey | evidence quote | 0.979 | **0.98** |
| survey | ref token-F1 | 0.269 | **0.491** |
| gaps/ideas | JSON/schema/citation | 1.00 | 1.00 |
| critic | valid JSON | 0.96 | **0.96** |
| critic | verdict match | 0.792 | **0.833** |

Raw: `agentic25_base.json`, `agentic25_appidea.json`.

This is a retention check, not the app's main benchmark: the app-idea SFT was
trained mostly on the application's proposal format; it nevertheless keeps the
Chinese citation-bound JSON contract and improves over base on every measured
axis.
