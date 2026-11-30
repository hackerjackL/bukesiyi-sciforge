#!/usr/bin/env python3
"""Fail fast if the repo's headline numbers or deliverables drift.

This is deliberately a *claims* checker, not a prose linter: it verifies that
the raw artifacts still contain the numbers the reports cite, that the frozen
evaluation slices match their manifest, and that known-stale sentences are gone.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def load(p: str):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def close(a, b, tol):
    return abs(float(a) - float(b)) <= tol


def main() -> int:
    # ---- required files ----
    required = [
        "README.md", "docs/SUBMISSION_README.md", "docs/ENVIRONMENT.md",
        "docs/REPRODUCE.md", "reports/PRECISION_REPORT.md",
        "reports/PERFORMANCE_REPORT.md", "reports/final/ARTIFACTS.md",
        "data/eval/MANIFEST.json", "data/eval/scitldr_test618.json",
        "data/eval/qasper_val661.json", "data/eval/proposals_190.json",
        "data/eval/openreview_95.json", "data/eval/coco_caption_refs200.json",
        "data/COCO/IMAGE_IDS.json",
        "data/COCO/build_caption_data.py", "scripts/fetch_assets.sh",
        "scripts/reproduce_quick.sh", "scripts/reproduce_npu.sh",
        "submission/README.pdf", "submission/precision_report.pdf",
        "submission/performance_report.pdf", "submission/proposal.pdf",
    ]
    for p in required:
        check((ROOT / p).exists(), f"required file {p}")

    # ---- frozen slices ----
    manifest = load("data/eval/MANIFEST.json")
    files = manifest.get("slices", manifest.get("files", manifest))
    for name, meta in files.items():
        if not isinstance(meta, dict) or "sha256" not in meta:
            continue
        p = ROOT / "data" / "eval" / name
        if not p.exists():
            continue
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        check(got == meta["sha256"], f"slice {name} sha256")
        if "count" in meta:
            rows = json.loads(p.read_text(encoding="utf-8"))
            check(len(rows) == meta["count"], f"slice {name} count={len(rows)}")

    # ---- operator artifacts ----
    gdn = load("reports/final/gdn_precision.json")
    check(gdn["rel_l2"] < 0.001 and gdn["passed"], "GDN rel_l2 < 1e-3")
    bench = load("reports/final/gdn_bench.json")["results"]
    check(bench["gdn_chunk"]["speedup_median"] >= 9.0, "GDN speedup >= 9x")
    check(bench["causal_conv1d"]["speedup_median"] < 1.0, "conv1d slower (honest)")
    opt = load("reports/final/fused_operator_tuning.json")["results"]
    for name, key in [("rms_norm", "fused_ms"), ("rope", "fused_ms"),
                      ("silu_mul", "fused_ms"), ("flash_attention", "fused_ms")]:
        check(opt[name]["cos"] >= 0.999, f"{name} cosine >= 0.999")

    # ---- precision ----
    prec = load("reports/final/precision_100iter_final.json")
    check(close(prec["loss_first"], 1.925482, 1e-5), "100-iter first loss")
    check(close(prec["loss_last"], 1.448867, 1e-5), "100-iter last loss")
    check(prec["nan_or_inf"] is False, "100-iter no NaN/Inf")
    hf = load("reports/final/hf_alignment.json")
    check(hf["cosine"] >= 0.999 and hf["passed"], "HF logits cosine >= 0.999")
    ce = load("reports/final/cache_equivalence.json")
    check(ce["passed"], "cache equivalence")
    # The bf16 row's numeric fields were off by one for a while (28/28 against
    # prose that said index 27).  Bind the checker to the re-measured values.
    b16 = ce["bfloat16_triton_no_cache_vs_cache"]
    check("bf16_triton_no_cache_vs_cache" not in ce,
          "stale off-by-one bf16 cache-equivalence key removed")
    check(b16["tokens_identical"] == 27 and b16["first_divergence_index"] == 27
          and b16["identical"] is False,
          f"bf16 cache equivalence is 27/32 then a divergence at index 27 "
          f"(got {b16['tokens_identical']}/{b16['tokens_requested']}, "
          f"index {b16['first_divergence_index']})")
    check(b16["no_cache_top1_top2_margin"] == 0.0,
          f"bf16 divergence sits on a top-2 logit margin of exactly 0.0 "
          f"(got {b16['no_cache_top1_top2_margin']})")
    check(ce["no_cache_vs_cache"]["identical"] is True
          and ce["no_cache_vs_cache"]["tokens"] == 32,
          "fp32 eager cache equivalence stays 32/32")
    # Docs must cite the corrected count, not the off-by-one one.
    for f in ("docs/SUBMISSION_README.md", "reports/BENCHMARK_MATRIX.md",
              "reports/PERFORMANCE_REPORT.md", "reports/final/EVIDENCE_INDEX.md"):
        t = (ROOT / f).read_text(encoding="utf-8")
        check("28/32" not in t and "token 28" not in t,
              f"{f}: no off-by-one 28/32 cache-equivalence claim")
    check(load("reports/final/mtp_equivalence.json")["passed"], "MTP equivalence")
    check(load("reports/final/niah.json")["pass_rate"] == 1.0, "NIAH pass rate 1.0")
    refs = load("data/eval/coco_caption_refs200.json")
    check(len(refs) == 200 and all(len(r["refs"]) == 5 for r in refs),
          "COCO 200 images x 5 refs")

    ab = load("reports/experiments/training_gdn_triton_vs_eager.json")["rows"]
    check(ab[-1].get("speedup_eager_over_triton", 0) >= 5.0, "end-to-end training 5x+")
    sft = load("reports/migration/run-003/hf_alignment.json")
    check(sft["cosine"] >= 0.999 and sft["passed"], "final-model HF alignment (triton)")
    check(sft.get("repo_gdn") == "triton", "final-model alignment runs the shipped triton path")
    check(sft["top5_overlap"] >= 1.0, "triton top-5 overlap == 1.0")
    # decode-time kernel: correctness + speedup over the eager reference
    fr = load("reports/final/fused_recurrent_bench.json")["results"]
    check(all(r["passed"] for r in fr), "fused-recurrent kernel numerical check")
    t1 = [r for r in fr if r["tokens_per_call"] == 1][0]
    check(t1["speedup"] >= 3.0, f"fused-recurrent decode speedup {t1['speedup']}x >= 3x")
    # ---- decision model / batch ----
    vm = load("reports/experiments/verifier_heldout_metrics.json")
    check(vm["pairwise_acc"] >= 0.80 and vm["top3_recall"] >= 0.90, "verifier held-out quality")
    check(vm["mechanical_baseline"]["pairwise_acc"] < vm["pairwise_acc"], "verifier beats mechanical")
    dep = load("reports/deployment/run-003/DEPLOYMENT.json")
    best = dep["best_config"]["max_batch_size"]
    # The single-session run-003 selection (cap 8 "beats" cap 16 by 5.1% at c8)
    # is NOT reproducible: conc_ab.py re-measured it with alternating session
    # order and the sign flipped.  So the checker must not assert a throughput
    # win here -- it asserts the property that DID hold up.
    ab = load("reports/experiments/conc_ab.json")
    check(ab["sessions"] >= 4 and ab["repeats"] >= 5,
          f"concurrency A/B has {ab['sessions']} alternating sessions x "
          f"{ab['repeats']} repeats")
    check(ab["start_order"] == [16, 8, 16, 8][:ab["sessions"]],
          f"concurrency A/B alternates start order {ab['start_order']}")
    p8, p16 = ab["pooled"]["8"], ab["pooled"]["16"]
    # c1/c2/c8: the config effect must be smaller than the session drift,
    # otherwise the "no measurable difference" claim is wrong.
    for c in ("1", "2", "8"):
        d = abs(p8[c]["median"] - p16[c]["median"])
        drift = max(p8[c]["stdev"], p16[c]["stdev"])
        check(d <= drift,
              f"c{c}: cap8/cap16 differ by {d:.2f} <= session stdev {drift:.2f} "
              f"(no measurable difference)")
    # c16: cap 8 queues, so cap 16 must win decisively -- this is the one real
    # differentiator and it has to survive the noise check.
    d16 = p16["16"]["median"] - p8["16"]["median"]
    check(d16 > 100 and p8["16"]["median"] < p8["8"]["median"] * 1.10,
          f"c16: cap16 ahead by {d16:.2f} tok/s while cap8 is queue-limited")
    check(p8["16"]["per_request_median"] < p8["8"]["per_request_median"] * 0.7,
          f"c16 cap8 per-request collapses "
          f"{p8['8']['per_request_median']} -> {p8['16']['per_request_median']} tok/s")
    # The retired numbers may survive ONLY inside an explicitly-retired passage
    # (provenance), never as a live claim.  So: if a file mentions one of them,
    # it must also carry a retirement marker; and the claim phrasing that made
    # it a conclusion is banned outright.
    retired_nums = ("12.19", "+5.1%", "249.22", "237.03")
    banned_phrases = ("beats the alternatives", "leads by", "cap 8 selected",
                      "选 8 并常驻", "优于 throughput", "balanced c8")
    for f in ("README.md", "docs/SUBMISSION_README.md",
              "reports/BENCHMARK_MATRIX.md", "reports/P11_DEPLOYMENT_METRICS.md",
              "reports/deployment/run-003/DEPLOYMENT.md",
              "reports/final/EVIDENCE_INDEX.md", "demo/PPT_OUTLINE.md",
              ".agents/skills/qwen35-ascend-migrate/SKILL.md",
              ".agents/skills/npu-model-server/SKILL.md",
              "reports/FINAL_REPORT_2026.md", "reports/PERFORMANCE_REPORT.md",
              "docs/ppt/slides.html", "docs/ppt/build_ppt.py"):
        # The award open-source repository ships code, Skill, docs and reports
        # but deliberately omits demo/ and other large assets, so a listed file
        # may legitimately be absent. Only audit what is actually present.
        path = ROOT / f
        if not path.is_file():
            continue
        t = path.read_text(encoding="utf-8")
        low = t.lower()
        has_retired = any(n in t for n in retired_nums)
        has_marker = any(m in low for m in
                         ("retired", "作废", "not reproducible", "不可复现"))
        check(not has_retired or has_marker,
              f"{f}: retired cap-selection numbers appear only with a "
              f"retirement marker")
        bad = [p for p in banned_phrases if p in t]
        check(not bad, f"{f}: no live cap-selection claim phrasing {bad}")

    # ---- app-idea A/B (shipped Triton path) ----
    # Both sides must come from the SAME artifact.  Comparing `base` from the
    # eager run against `new` from the Triton run mixes two sessions that did
    # not even retrieve the same papers.
    def ab(tag: str, side: str) -> dict:
        out = {}
        for r in load(f"reports/experiments/appidea_ab_seed44_{tag}.json")["rows"]:
            d = r.get(side) or {}
            out[r["i"]] = d
        ok = [d for d in out.values() if d.get("ok")]
        s = [d["summary"] for d in ok if "summary" in d]
        return {
            "ok": len(ok),
            "critic_pass": sum(1 for d in ok if d.get("critic") == "PASS"),
            "proposals": sum(x["final"] for x in s),
            "bad_spans": sum(n["bad_spans"] for d in ok
                             for n in d.get("nodes", [])),
            "spans": sum(n["spans"] for d in ok for n in d.get("nodes", [])),
            "unsourced": sum(len(n["unsourced_numbers"]) for d in ok
                             for n in d.get("nodes", [])),
            "empty_runs": sum(1 for x in s if x["final"] == 0),
        }

    tb, tn = ab("triton", "base"), ab("triton", "new")
    check(tb["critic_pass"] == 19 and tn["critic_pass"] == 19,
          f"triton-path A/B critic PASS 19/20 both sides "
          f"({tb['critic_pass']}/{tn['critic_pass']})")
    check(tb["proposals"] == 55 and tn["proposals"] == 58,
          f"triton-path A/B proposals 55 vs 58 "
          f"({tb['proposals']}/{tn['proposals']})")
    # The report's table used to say 0 vs 0 while its own prose described the
    # shared q14 non-verbatim span.  The artifact says 1 vs 1.
    check(tb["bad_spans"] == 1 and tn["bad_spans"] == 1,
          f"triton-path A/B bad spans 1 vs 1, the shared q14 failure "
          f"({tb['bad_spans']}/{tn['bad_spans']})")
    check(tb["empty_runs"] == 0 and tn["empty_runs"] == 0,
          "triton-path A/B empty runs 0 both sides")
    check(tb["unsourced"] == 0 and tn["unsourced"] == 0,
          "triton-path A/B unsourced numbers 0 both sides")
    v = load("reports/experiments/appidea_ab_seed44_verifier.json")
    check((v["new_wins"], v["base_wins"], v["ties"], v["not_comparable"])
          == (8, 7, 4, 1),
          f"local verifier 8-7-4 (+1 not comparable) "
          f"({v['new_wins']}-{v['base_wins']}-{v['ties']}, "
          f"nc={v['not_comparable']})")
    for f in ("reports/experiments/APP_IDEA_SFT.md", "README.md",
              "reports/BENCHMARK_MATRIX.md", "docs/SUBMISSION_README.md",
              "docs/REPRODUCE.md", "MODEL_CARD.md", "demo/README.md",
              "demo/VOICEOVER.md", "demo/PPT_OUTLINE.md",
              "demo/cards/outro.html", "docs/ppt/build_ppt.py"):
        # Same partial-checkout tolerance as above: demo/ is not shipped in the
        # award open-source repository, so audit only the files that exist.
        path = ROOT / f
        if not path.is_file():
            continue
        t = path.read_text(encoding="utf-8")
        check("0 vs 0 bad spans" not in t and "0 vs 0** bad spans" not in t
              and "坏引文 0 vs 0" not in t and "坏 span 0 vs 0" not in t
              and "zero bad" not in t.lower() and "zero non-verbatim" not in t,
              f"{f}: no stale 0-vs-0 bad-span claim")

    # ---- benchmark aggregates ----
    for name, report, n, rl, f1 in [
        ("scitldr", "scitldr_test618_appidea.json", 618, 0.2137, 0.2919),
        ("qasper", "qasper_val661_appidea.json", 661, 0.1311, 0.1557),
        ("proposals", "proposals_190_appidea.json", 190, 0.1408, 0.3516),
        ("openreview", "openreview_95_appidea.json", 95, 0.1507, 0.2510),
    ]:
        d = load(f"reports/final/{report}")
        rows = d["rows"]
        check(len(rows) == n, f"{name} n={len(rows)}")
        rl_mean = statistics.mean(r["rouge_l"] for r in rows if "rouge_l" in r)
        f1_mean = statistics.mean(r["token_f1"] for r in rows if "token_f1" in r)
        check(close(rl_mean, rl, 1e-4), f"{name} ROUGE-L")
        check(close(f1_mean, f1, 1e-4), f"{name} token-F1")

    for tag, file, f1, critic in [("base", "reports/final/agentic25_base.json", 0.269, 0.792),
                                  ("app", "reports/final/agentic25_appidea.json", 0.491, 0.833)]:
        d = load(file)["aggregate"]["tasks"]
        check(close(d["survey"]["ref_token_f1"], f1, 1e-4), f"agentic {tag} survey F1")
        check(close(d["critic"]["verdict_match_ref"], critic, 1e-4),
              f"agentic {tag} critic")

    coco = load("reports/final/coco_official_caption.json")["aggregate"]["scores"]
    check(close(coco["BLEU-4"], 0.2037, 1e-4), "COCO caption BLEU-4")
    check(close(coco["CIDEr"], 0.5724, 1e-4), "COCO caption CIDEr")

    # ---- migration / deployment: docs must cite the artifact's own numbers ----
    mig = load("reports/migration/run-003/MIGRATION_REPORT.json")
    steps = {s["name"]: s for s in mig["steps"]}
    load_s = steps["npu_server_start"]["duration_s"]
    smoke_s = steps["npu_inference_smoke"]["duration_s"]
    http = steps["http_benchmark"]["results"]
    c_by_n = {r["concurrency"]: r["aggregate_tok_s"] for r in http}
    check(close(load_s, 228.07, 0.05), f"migration cold load {load_s} s matches docs (228.07)")
    check(close(smoke_s, 0.11, 0.005), f"migration smoke {smoke_s} s matches docs (0.11)")
    for n, want in ((1, 33.89), (4, 124.29), (8, 241.32)):
        check(close(c_by_n[n], want, 0.01), f"migration HTTP c{n} {c_by_n[n]} tok/s")
    man = load("reports/migration/run-003/MIGRATION_MANIFEST.json")
    check(man["gdn_impl"] == "triton", "migration manifest records the triton GDN path")
    dep = load("reports/deployment/run-003/DEPLOYMENT.json")
    check(dep["status"] in ("stopped", "running"), "deployment status recorded")
    for r in dep["tuning"]:
        check(r["config"]["max_batch_size"] in (8, 16, 32),
              f"deployment candidate {r['config']['name']} uses a real max_batch_size")

    # ---- stale claims (must not appear in current docs) ----
    stale = {
        "README.md": ["10.59x", "38.1 tok/s", "MTP is only in the optional",
                      "3-page summary", "rel_l2 **1.23%**", "NPU load **34.02 s**",
                      "smoke **1.24 s**", "232.2 / 218.7"],
        "docs/REPRODUCE.md": ["rel_l2 **1.23%**"],
        "reports/FINAL_REPORT_2026.md": ["38.03 s", "1.13 s", "1.23%"],
        "reports/final/FINAL_REPORT.tex": ["10 组 held-out",
                                           "Final-model HF logits & cosine 0.999797，rel\\_l2 1.23\\%",
                                           "Final-model HF logits & cosine 0.999797，rel\\_l2 1.32\\%，top-1 96.8"],
        "reports/BENCHMARK_MATRIX.md": ["0.999813", "232.2"],
        "reports/PERFORMANCE_REPORT.md": ["232.2 tok/s", "16.602", "19.89",
                                          "0.155 ms", "0.177 ms",
                                          "long_context.json"],
        "reports/final/EVIDENCE_INDEX.md": ["vllm_*.json", "deploy/vllm_mtp",
                                        "server.py uses eager GDN",
                                        "No Triton GDN inference speedup"],
        "reports/P11_DEPLOYMENT_METRICS.md": ["MTP is not integrated",
                                              "does not use the Triton GDN kernel"],
        "docs/ENVIRONMENT.md": ["4/5 pass", "| triton | 3.5.0 |"],
        "demo/PPT_OUTLINE.md": ["38.03 s", "eager GDN", "232.2"],
        "docs/ppt/slides.html": ["70.83", "1.13", "232.2"],
        "MODEL_CARD.md": ["save_path_science_agent", "516ee3cb", "1564 iters",
                          "lr 7e-6"],
        "reports/final/SERVER_MTP.md": ["eager GDN, `sdpa` attention"],
        "reports/experiments/SERVING_BF16.md": ["eager GDN, bf16"],
        ".agents/skills/npu-model-server/SKILL.md": ["save_path_science_agent",
                                                     "16.2 / 60.5 / 116.4 tok/s aggregate |"],
        "data/COCO/README.md": ["save_path_mm_caption_sft"],
        "reports/deployment/run-003/DEPLOYMENT.md": ["status: **running**"],
        "docs/ppt/slides.html": ["70.83", "1.13", "232.2", "3:02"],
        "reports/FINAL_REPORT_2026.md": ["3:02", "verifier           npu:0"],
        "demo/PPT_OUTLINE.md": ["3:02", "38.03 s", "eager GDN", "232.2",
                                "score_run.py --device npu:0",
                                "18110"],
        "docs/SUBMISSION_README.md": ["3:02"],
        "demo/README.md": ["1:19"],
        "frontend/bukesiyi-sciforge/README.md": ["1:19", "25 passed",
                                            "save_path_science_agent"],
        "frontend/bukesiyi-sciforge/start.sh": ['SCIFORGE_VERIFIER_DEVICE="${SCIFORGE_VERIFIER_DEVICE:-npu:0}"'],
        "scenario/agentic/finetune_agentic.yaml": ["save_path_science_agent"],
        "docs/ENVIRONMENT.md": ["The Triton GDN kernels are bf16-only",
                                "the AI Core cube unit takes"],
        "server.py": ["The Triton GDN kernels are bf16-only",
                      "the AI Core cube unit takes"],
        "evaluation/final/align_hf_logits.py": ["the AI Core cube unit takes",
                                                "so fp32 A does not even compile"],
        "CHANGELOG.md": ["3 real\n  configs"],
    }
    for path, needles in stale.items():
        p = ROOT / path
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for n in needles:
            check(n not in text, f"stale '{n}' absent from {path}")

    print()
    if failures:
        print(f"{len(failures)} FAILURE(S)")
        sys.exit(1)
    print("ALL CLAIMS CONSISTENT")


if __name__ == "__main__":
    raise SystemExit(main())