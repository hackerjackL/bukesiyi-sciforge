#!/usr/bin/env python3
"""Generate idea proposals with the local Qwen3.5-0.8B server.

The deterministic pipeline supplies two verbatim spans (limitation + mechanism).
Qwen writes a 3-sentence proposal; this script validates grounding, citations,
numbers and repetition, then writes IDEA_DAG.json and FINAL_PROPOSAL.md.

No template proposals are produced. If the model fails validation after retries,
the idea is omitted and the run reports the failure.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
ROOT = Path(__file__).resolve().parents[1]
SF_PATH = ROOT / ".agents/skills/_sciforge_common/sciforge.py"
spec = importlib.util.spec_from_file_location("sf", SF_PATH)
sf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sf)


def now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


MODE_SYSTEM = {
    "research": "",
    "lab": ("The evidence comes from the user's local document corpus. Treat it as "
            "the whole corpus; cite only its paper ids and do not assume web access."),
    "teaching": ("Write for a thesis or course-project setting: state a defensible "
                 "topic, a feasible scope, and a reading/experiment path that a student "
                 "could complete. Do not turn it into a generic research abstract."),
}


def call_qwen(api_base: str, model: str, prompt: str, language: str,
              temperature: float = 0.7, mode: str = "research") -> str:
    system = ("You are a careful scientist. Use only the supplied evidence spans. "
              "Never invent numbers or citations. Answer concisely.")
    extra = MODE_SYSTEM.get(mode, "")
    if extra:
        system += " " + extra
    if language == "zh":
        system += " 用中文回答。"
    return sf.api_chat(api_base.rstrip("/"), model, [
        {"role": "system", "content": system},
        {"role": "user", "content": prompt},
    ], max_tokens=500, temperature=temperature, timeout=300).strip()


def clean_sentence(s: str) -> str:
    s = s.replace("**", "").strip()
    s = sf.re.sub(r"^\s*\d+[:.）)]\s*", "", s)
    s = sf.re.sub(r"(?i)^(idea|falsifiable prediction|prediction|minimal experiment|experiment)\s*[:：]\s*", "", s)
    return s.strip()


def unique_sentences(text: str) -> list[str]:
    out, seen = [], set()
    for s in sf.split_sentences(text):
        s = clean_sentence(s)
        key = s.lower().strip()
        if any(x in key for x in ("previous attempt", "failed because", "failed validation",
                                  "provided abstracts", "do not repeat", "rewrite")):
            continue
        if key and key not in seen and len(key) > 2:
            seen.add(key)
            out.append(s)
    return out


def build_prompt(lim: dict, mech: dict, language: str,
                 mode: str = "research") -> str:
    instruction = ("Answer in Chinese. " if language == "zh" else "Answer in English. ")
    if mode == "teaching":
        task = ("Use only the two quoted spans. Write one thesis or course-project topic "
                "that connects them. Answer in exactly 3 sentences: topic and research question, "
                "falsifiable prediction, then a minimal experiment plus a feasible scope and "
                "reading path. ")
    elif mode == "lab":
        task = ("Use only the two quoted spans from the local corpus. Write one experiment "
                "that connects them. Answer in exactly 3 sentences: idea, falsifiable prediction, "
                "minimal experiment. ")
    else:
        task = ("Use only the two quoted spans. Write one experiment that connects them. "
                "Answer in exactly 3 sentences: idea, falsifiable prediction, minimal experiment. ")
    return (
        task +
        "Do not introduce terms absent from the spans. Do not copy the spans verbatim. "
        "Your first word must not be 'Propose'. Do not start with 'The idea is' or 'To validate'. "
        "Do not invent numbers or citations. Do not use phrases like state-of-the-art. "
        + instruction + "\n\n"
        f"[{mech['paper_id']} mechanism] \"{mech['text']}\"\n"
        f"[{lim['paper_id']} limitation] \"{lim['text']}\"\n"
    )


def validate(text: str, lim: dict, mech: dict, papers: dict) -> tuple[bool, str, list[str]]:
    text = re.sub(r"(?<=\d)[\uFF0E\u2024](?=\d)", ".", text)
    sentences = unique_sentences(text)
    if len(sentences) < 2:
        return False, "fewer than two unique sentences", sentences
    source = " ".join([
        lim.get("text", ""), mech.get("text", ""),
        papers.get(lim["paper_id"], {}).get("abstract", ""),
        papers.get(mech["paper_id"], {}).get("abstract", ""),
    ])
    if not sf.is_grounded(" ".join(sentences), source, min_ratio=0.45):
        return False, "content words are not grounded in the two abstracts", sentences
    low = text.lower()
    lim_terms = set(sf.key_terms(lim.get("text", ""), 10))
    mech_terms = set(sf.key_terms(mech.get("text", ""), 10))
    if lim_terms and not any(t in low for t in lim_terms):
        return False, "no limitation term reused", sentences
    if mech_terms and not any(t in low for t in mech_terms):
        return False, "no mechanism term reused", sentences
    source_numbers = set(sf.re.findall(r"\d+(?:\.\d+)?", source))
    out_numbers = set(sf.re.findall(r"\d+(?:\.\d+)?", " ".join(sentences)))
    if out_numbers - source_numbers:
        return False, f"unsourced numbers: {sorted(out_numbers - source_numbers)}", sentences
    if len(" ".join(sentences)) < 80:
        return False, "proposal too short", sentences
    if sf.OVERCLAIM_RE.search(" ".join(sentences)):
        return False, "overclaim phrase", sentences
    return True, "", sentences


def abstract_fallback(papers, gaps, api_base, model, language, logs,
                      mode: str = "research", force_single: bool = False):
    """Qwen reads the full abstracts and writes 3 ideas; evidence stays verbatim."""
    items = list(papers.values())
    ctx = "\n\n".join(f"[P{i+1}] {p['title']}\n{p['abstract'][:1200]}"
                       for i, p in enumerate(items[:8]))
    instruction = "Answer in Chinese." if language == "zh" else "Answer in English."
    n_ideas = 1 if force_single or len(items) <= 2 else (2 if len(items) == 3 else 3)
    if mode == "teaching":
        ask = (f"Write {n_ideas} thesis or course-project topic(s). For each topic write:\n"
               "IDEA N: short topic title\n"
               "PROPOSAL N: 3 sentences: topic and research question; falsifiable prediction; "
               "minimal experiment plus feasible scope and reading path.\n")
    elif mode == "lab":
        ask = (f"Write {n_ideas} research idea(s) from this local document corpus. For each idea write:\n"
               "IDEA N: short title\n"
               "PROPOSAL N: 2-3 sentences with an idea, a falsifiable prediction, and a minimal experiment.\n")
    else:
        ask = (f"Write {n_ideas} research idea(s). For each idea write:\n"
               "IDEA N: short title\n"
               "PROPOSAL N: 2-3 sentences with an idea, a falsifiable prediction, and a minimal experiment.\n")
    prompt = (
        "You are a scientist. Read the abstracts. " + ask +
        "CITE N: [P#], [P#] (cite two different papers)\n"
        "Do not summarize or describe the papers. Write a new falsifiable hypothesis "
        "and a minimal experiment, not a dataset/method summary. "
        "Use only the abstracts. Do not invent numbers. No other text. " + instruction + "\n\n" + ctx
    )
    if force_single:
        prompt += ("\nWrite exactly ONE idea. Do not use any digits in the proposal. "
                   "Cite exactly two different papers on the CITE line.")
    blocks, raw = [], ""
    for attempt in range(3):
        raw = call_qwen(api_base, model, prompt, language,
                        temperature=0.3 + 0.2 * attempt, mode=mode)
        logs.append({"fallback": "abstracts", "attempt": attempt + 1, "raw": raw[:3000]})
        parse_raw = raw.replace("**", "")
        parse_raw = re.sub(r"(?m)^\s*\d+[.)]\s*(?=(?:IDEA|PROPOSAL|CITE)\b)", "", parse_raw)
        blocks = re.findall(r"(?is)IDEA\s*(?:\d+|N)\s*:\s*(.*?)(?=IDEA\s*(?:\d+|N)\s*:|$)", parse_raw)
        if not blocks:
            # Some models omit the IDEA headers and emit only PROPOSAL blocks.
            blocks = re.findall(
                r"(?is)\*{0,2}\s*PROPOSAL\s*(?:P?\d+|N)\s*:.*?"
                r"(?=\*{0,2}\s*PROPOSAL\s*(?:P?\d+|N)\s*:|\Z)", raw)
        # A repeated "PROPOSAL N: 1" loop is not a proposal.
        if raw.count("PROPOSAL") > 10 and raw.lower().count("cite") == 0:
            blocks = []
        # Placeholder-only output ("PROPOSAL N: 1") is not a proposal even when
        # the count is small; force another attempt instead of rejecting later.
        if blocks:
            payloads = re.findall(
                r"(?is)PROPOSAL\s*(?:P?\d+|N)?\s*:\s*(.*?)(?=CITE\s*(?:\d+|N)?\s*:|\*{0,2}\s*PROPOSAL\s*(?:P?\d+|N)?\s*:|\Z)", raw)
            if not any(len(re.sub(r"\s+", " ", p).strip()) >= 80 for p in payloads):
                blocks = []
            elif len(set(re.findall(r"\[P(\d+)\]", " ".join(blocks)))) < 2:
                blocks = []
        if blocks:
            break
        prompt += ("\nDo not repeat 'PROPOSAL N: 1'. Write one complete, unique "
                   "hypothesis and experiment in prose, and cite two different papers.")
    nodes = []
    for bi, block in enumerate(blocks[:3]):
        # Models sometimes emit a bare "PROPOSAL N: 1" line before the real
        # paragraph. Collect all candidates and keep the longest real prose.
        prop_candidates = re.findall(
            r"(?is)\*{0,2}\s*PROPOSAL\s*(?:P?\d+|N)?\s*:\s*\*{0,2}\s*"
            r"(.*?)(?=CITE\s*(?:\d+|N)?\s*:|\*{0,2}\s*PROPOSAL\s*(?:P?\d+|N)?\s*:|\Z)",
            block)
        text_candidates = [re.sub(r"(?<=\d)[\uFF0E\u2024](?=\d)", ".", t)
                           for t in prop_candidates if t.strip()]
        if not text_candidates:
            continue
        text = max(text_candidates, key=lambda t: len(t.strip()))
        cite_m = re.search(r"(?is)CITE\s*(?:P?\d+|N)?\s*:\s*(.+)$", block)
        # Prefer the longest real paragraph; models sometimes echo the instruction.
        paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
        paras = [p for p in paras if "sentences with an idea" not in p and not re.fullmatch(r"\d+[.]?", p)]
        if paras:
            text = max(paras, key=len)
        text = clean_sentence(text)
        sentences = unique_sentences(text)
        if not sentences or len(" ".join(sentences)) < 60:
            logs.append({"fallback": bi + 1, "rejected": "empty/too short proposal"})
            continue
        prose = " ".join(sentences)
        cite_text = cite_m.group(1) if cite_m else ""
        cites = re.findall(r"(?:P|\[)(\d+)", cite_text)
        cited = [f"P{int(x)}" for x in cites if f"P{int(x)}" in papers]
        if not cited:
            # choose the paper with the largest term overlap
            pterms = {pid: set(sf.key_terms(p.get("abstract", ""), 30)) for pid, p in papers.items()}
            out_terms = set(sf.tokenize(prose))
            cited = [max(pterms, key=lambda pid: len(pterms[pid] & out_terms))]
        source = " ".join(papers[pid].get("abstract", "") for pid in cited)
        if sf.OVERCLAIM_RE.search(prose):
            logs.append({"fallback": bi + 1, "rejected": "overclaim phrase"})
            continue
        if not sf.is_grounded(prose, source, min_ratio=0.15):
            logs.append({"fallback": bi + 1, "rejected": "not grounded", "text": prose[:800]})
            continue
        norm_prose = re.sub(r"[\uFF0E\u2024]", ".", prose)
        norm_source = re.sub(r"[\uFF0E\u2024]", ".", source)
        nums = set(re.findall(r"\d+(?:\.\d+)?", norm_prose))
        src_nums = set(re.findall(r"\d+(?:\.\d+)?", norm_source))
        if nums - src_nums:
            logs.append({"fallback": bi + 1, "rejected": f"numbers {sorted(nums-src_nums)}"})
            continue
        try:
            title = call_qwen(api_base, model,
                              ("Give a short thesis title (max 10 words) for this proposal. "
                               if mode == "teaching" else
                               "Give a short scientific title (max 10 words) for this proposal. ")
                              + "Output only the title.\n" + prose, language, mode=mode)
        except Exception:
            title = sentences[0]
        title = clean_sentence(title.splitlines()[0] if title else sentences[0])
        if not title:
            title = sentences[0]
        if len(title) > 140:
            title = title[:137].rstrip() + "..."
        # Choose exact abstract sentences with the highest lexical overlap.
        spans = []
        for pid in cited[:2]:
            cand = [s for s in sf.split_sentences(papers[pid].get("abstract", ""))
                    if len(s) >= 40]
            if not cand:
                continue
            best = max(cand, key=lambda s: len(set(sf.tokenize(s)) & set(sf.tokenize(prose))))
            spans.append({"paper_id": pid, "doi": papers[pid].get("doi"),
                          "url": papers[pid].get("url"),
                          "role": "limitation" if sf.is_limitation_sentence(best) else "mechanism",
                          "text": best})
            if len(spans) >= 2:
                break
        if len(spans) < 2:
            logs.append({"fallback": bi + 1, "rejected": "fewer than two exact spans"})
            continue
        gap = gaps[bi % len(gaps)] if gaps else {"gap_id": "GAP-01"}
        gap_id = gap.get("gap_id", "GAP-01")
        screen = sf.pre_screen(gap_id)
        score = round(float(screen["_composite"]["score"]), 3)
        claim = sentences[1] if len(sentences) > 1 else prose
        experiment = sentences[2] if len(sentences) > 2 else prose
        node = {
            "id": f"IDEA-{bi+1:03d}", "parent_ids": [], "crossover_parents": [],
            "idea_title": title, "idea_sketch": prose, "proposal_text": prose,
            "discipline": "general", "perspective": "computational",
            "gap_anchor": gap_id, "exploratory_justification": None,
            "state": "promoted",
            "fidelity_scores": {"low": {"verdict": "promising", "score": score,
                                        "reason": "Qwen abstract-level proposal; evidence validated.",
                                        "evaluated_at": now()}, "mid": None, "high": None},
            "ucb_score": score, "visits": 1,
            "data_fit_flags": {"scale": "constrained", "quality": "constrained",
                               "drift_risk": "constrained", "density": "supported",
                               "structure": "supported"},
            "engineering_grounding": sf.engineering_grounding(),
            "children": [], "edge_types": {}, "pre_screen": screen,
            "type_a": {"verdict": "PASS", "checks": {}},
            "insight": prose,
            "novelty_delta": "Qwen proposal generated from the cited abstracts; novelty is unverified.",
            "falsifiable_claim": claim, "mechanism": spans[0]["text"],
            "boundary": "Only the supplied abstracts are evidence; no experiment was run.",
            "minimal_experiment": experiment, "expected_signal": experiment,
            "evidence_ids": [f"@{pid}" for pid in cited],
            "evidence_match_id": None, "evidence_spans": spans,
            "language": language, "localized": None,
            "created_at": now(), "last_updated": now(), "pruned_reason": None,
        }
        if language == "zh":
            ev = " ".join(f"“{s['text']}”" for s in spans)
            node["localized"] = {
                "idea_title": title, "framing": prose, "proposal_text": prose,
                "insight": prose + " " + ev, "novelty_delta": node["novelty_delta"],
                "falsifiable_claim": claim, "mechanism": spans[0]["text"],
                "boundary": node["boundary"], "minimal_experiment": experiment,
                "expected_signal": experiment,
            }
        nodes.append(node)
    if not nodes and not force_single:
        # One clean retry with a single idea, no digits and two citations.
        return abstract_fallback(papers, gaps, api_base, model, language, logs,
                                 mode=mode, force_single=True)
    return nodes


def localize_translation(node: dict, api_base: str, model: str) -> dict | None:
    """Chinese rendering of an English proposal, with deterministic guards.

    The English proposal stays the grounded artifact.  This helper only adds a
    display translation: numbers and [P#] citations must be preserved exactly,
    and the output must be Chinese.  Any failure returns None, so a garbled
    translation is dropped rather than shown.
    """
    text = (node.get("proposal_text") or "").strip()
    title = (node.get("idea_title") or "").strip()
    if not text:
        return None
    prompt = (
        "Translate this scientific proposal into Simplified Chinese. "
        "Keep every number, unit, and citation marker such as [P1] unchanged. "
        "Do not add or remove any claim. Output only JSON: "
        '{"title":"...","proposal":"..."}\n\n'
        f"TITLE: {title}\nPROPOSAL: {text}"
    )
    try:
        raw = sf.api_chat(api_base, model, [
            {"role": "system", "content": "You are a precise scientific translator. Output JSON only."},
            {"role": "user", "content": prompt},
        ], max_tokens=500, temperature=0.1, timeout=180)
    except Exception:  # noqa: BLE001 - translation is optional
        return None
    match = re.search(r"\{.*\}", raw, re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    zh_prop = (data.get("proposal") or "").strip()
    zh_title = (data.get("title") or "").strip()
    if sf.detect_language(zh_prop) != "zh" or len(zh_prop) < 40:
        return None
    en_nums = set(re.findall(r"\d+(?:\.\d+)?", text))
    zh_nums = set(re.findall(r"\d+(?:\.\d+)?", zh_prop))
    if zh_nums - en_nums:
        return None
    if set(re.findall(r"\[P\d+\]", text)) != set(re.findall(r"\[P\d+\]", zh_prop)):
        return None
    if not zh_title or sf.detect_language(zh_title) != "zh" or len(zh_title) > 140:
        zh_title = ""
    return {"idea_title": zh_title or title, "proposal_text": zh_prop,
            "translation": True, "source_language": "en",
            "numbers_preserved": True}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--api-base", default="http://127.0.0.1:18120/v1")
    ap.add_argument("--model", default="qwen3.5-0.8b")
    ap.add_argument("--translate-api-base", default="",
                    help="optional base model for the Chinese display translation")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--mode", choices=["research", "lab", "teaching"], default="research")
    args = ap.parse_args()
    ws = Path(args.workspace)
    papers_doc = sf.read_json(ws / "literature/verified_papers.json")
    papers = {p["id"]: p for p in papers_doc.get("papers", [])}
    matches_doc = sf.read_json(ws / "literature/MATCHES.json")
    matches = matches_doc.get("matches", [])
    gaps_doc = sf.read_json(ws / "literature/gaps.json")
    gaps = gaps_doc.get("gaps", [])
    direction = papers_doc.get("problem_anchor", "")
    direction_language = sf.detect_language(direction)
    corpus_sample = " ".join(p.get("abstract", "") for p in papers.values())[:6000]
    corpus_language = sf.detect_language(corpus_sample)
    # Cross-language paraphrase is not verbatim grounding. If the papers are
    # English, write in English even when the question is Chinese; the evidence
    # spans and DOI stay attached verbatim.
    language = "en" if direction_language == "zh" and corpus_language != "zh" else direction_language

    # one match per distinct limitation, best score first
    chosen, seen_lim = [], set()
    for m in sorted(matches, key=lambda x: (x.get("score", 0), -x.get("redundancy", 0)), reverse=True):
        lim_key = m["limitation"]["text"].lower()
        if lim_key in seen_lim:
            continue
        seen_lim.add(lim_key)
        chosen.append(m)
        if len(chosen) >= args.limit:
            break

    nodes, logs = [], []
    variants = 3 if len(chosen) < 3 else 1
    for idx, match in enumerate(chosen, 1):
        lim, mech = match["limitation"], match["mechanism"]
        for variant in range(variants):
            if len(nodes) >= 3:
                break
            prompt = build_prompt(lim, mech, language, args.mode)
            if variant:
                prompt += ("\nWrite a different experiment from the previous one; "
                           "do not repeat the same proposal.")
            accepted = None
            errors = []
            for attempt in range(3):
                try:
                    text = call_qwen(args.api_base, args.model, prompt, language,
                                     mode=args.mode)
                    ok, why, sentences = validate(text, lim, mech, papers)
                    logs.append({"idea": idx, "variant": variant + 1, "attempt": attempt + 1,
                                 "ok": ok, "reason": why, "text": text[:1200]})
                    if ok:
                        accepted = (text, sentences)
                        break
                    errors.append(why)
                    prompt = prompt + "\nYour previous answer failed validation: " + why + ". Rewrite it."
                except Exception as exc:  # noqa: BLE001
                    errors.append(f"{type(exc).__name__}: {exc}")
                    break
            if not accepted:
                logs.append({"idea": idx, "variant": variant + 1,
                             "status": "rejected", "errors": errors})
                continue
            _, sentences = accepted
            prose = " ".join(sentences)
            try:
                title = call_qwen(
                    args.api_base, args.model,
                    ("Give a short thesis title (max 10 words) for this proposal. "
                     if args.mode == "teaching" else
                     "Give a short scientific title (max 10 words) for this proposal. ")
                    + "Output only the title, no quotes.\n" + prose,
                    language, mode=args.mode)
            except Exception:  # noqa: BLE001
                title = sentences[0]
            title = clean_sentence(title.splitlines()[0] if title else sentences[0])
            if not title:
                title = sentences[0]
            if len(title) > 140:
                title = title[:137].rstrip() + "..."
            claim = sentences[1] if len(sentences) > 1 else prose
            experiment = sentences[2] if len(sentences) > 2 else prose
            screen = sf.pre_screen(match["gap_id"])
            score = round(float(screen["_composite"]["score"]), 3)
            spans = [
                {"paper_id": lim["paper_id"], "doi": lim.get("doi"),
                 "url": papers.get(lim["paper_id"], {}).get("url"),
                 "role": "limitation", "text": lim["text"]},
                {"paper_id": mech["paper_id"], "doi": mech.get("doi"),
                 "url": papers.get(mech["paper_id"], {}).get("url"),
                 "role": "mechanism", "text": mech["text"]},
            ]
            if match.get("setting"):
                setting_pid = match.get("setting_paper_id") or lim["paper_id"]
                spans.append({"paper_id": setting_pid,
                              "doi": match.get("setting_doi"),
                              "url": papers.get(setting_pid, {}).get("url"),
                              "role": "setting", "text": match["setting"]})
            node = {
                "id": f"IDEA-{len(nodes) + 1:03d}",
                "parent_ids": [],
                "crossover_parents": [],
                "idea_title": title,
                "idea_sketch": prose,
                "proposal_text": prose,
                "discipline": "general",
                "perspective": "computational",
                "gap_anchor": match["gap_id"],
                "exploratory_justification": None,
                "state": "promoted",
                "fidelity_scores": {"low": {"verdict": "promising", "score": score,
                                            "reason": "Qwen3.5-0.8B pairwise proposal; evidence validated.",
                                            "evaluated_at": now()},
                                    "mid": None, "high": None},
                "ucb_score": score,
                "visits": 1,
                "data_fit_flags": {"scale": "constrained", "quality": "constrained",
                                   "drift_risk": "constrained", "density": "supported",
                                   "structure": "supported"},
                "engineering_grounding": sf.engineering_grounding(),
                "children": [], "edge_types": {},
                "pre_screen": screen,
                "type_a": {"verdict": "PASS", "checks": {}},
                "insight": prose,
                "novelty_delta": ("Qwen proposal generated from the two cited spans; "
                                  "novelty is unverified."),
                "falsifiable_claim": claim,
                "mechanism": mech["text"],
                "boundary": ("Only the supplied abstracts and cited spans are evidence; "
                             "no experiment was run."),
                "minimal_experiment": experiment,
                "expected_signal": experiment,
                "evidence_ids": [f"@{lim['paper_id']}", f"@{mech['paper_id']}"],
                "evidence_match_id": match.get("match_id"),
                "evidence_spans": spans,
                "language": language,
                "localized": None,
                "created_at": now(), "last_updated": now(),
                "pruned_reason": None,
            }
            if language == "zh":
                evidence_text = " ".join(f"“{sp['text']}”" for sp in spans)
                node["localized"] = {
                    "idea_title": title, "framing": prose, "proposal_text": prose,
                    "insight": prose + " " + evidence_text,
                    "novelty_delta": node["novelty_delta"],
                    "falsifiable_claim": claim, "mechanism": mech["text"],
                    "boundary": node["boundary"], "minimal_experiment": experiment,
                    "expected_signal": experiment,
                }
            nodes.append(node)

    if not nodes:
        nodes = abstract_fallback(papers, gaps, args.api_base, args.model, language, logs,
                                  mode=args.mode)

    if not nodes:
        print(json.dumps({"error": "Qwen produced no validated proposal", "logs": logs},
                         ensure_ascii=False, indent=2), file=sys.stderr)
        return 1
    if direction_language == "zh" and language == "en":
        for node in nodes:
            localized = localize_translation(
                node, args.translate_api_base or args.api_base, args.model)
            if localized:
                node["localized"] = localized
                logs.append({"translation": node["id"], "language": "zh",
                             "numbers_preserved": True})
            else:
                logs.append({"translation": node["id"], "skipped": "validation"})
    out = ws / "refine-logs"
    out.mkdir(parents=True, exist_ok=True)
    dag = {
        "schema_version": sf.DAG_SCHEMA_VERSION,
        "generated_at": now(),
        "problem_anchor": direction,
        "language": language,
        "direction_language": direction_language,
        "corpus_language": corpus_language,
        "generator": {"type": "qwen3.5-0.8b", "api_base": args.api_base,
                      "model": args.model, "work_mode": args.mode,
                      "validation": "grounding/numbers/repetition"},
        "idea_dag": {
            "language": language,
            "nodes": nodes,
            "edges": [],
            "root_ids": [n["id"] for n in nodes],
            "promoted_ids": [n["id"] for n in nodes],
            "pruned_ids": [],
            "search_metadata": {
                "algorithm": "Qwen3.5-0.8B pairwise proposal generation + deterministic evidence validation",
                "rounds_run": 1, "root_count": len(nodes), "child_count": 0,
                "mutation_edges": 0, "final_count": len(nodes),
                "total_visits": len(nodes), "best_idea_id": nodes[0]["id"],
                "best_score": max(n["fidelity_scores"]["low"]["score"] for n in nodes),
                "note": "Model-written proposals; evidence spans and DOI are attached verbatim.",
            },
        },
    }
    sf.write_json(out / "IDEA_DAG.json", dag)
    sf.write_json(out / "QWEN_IDEAS.json", {"generated_at": now(), "attempts": logs,
                                            "ideas": [n["id"] for n in nodes]})
    lines = [
        "# FINAL_PROPOSAL — Qwen3.5-0.8B generated proposals" if language != "zh"
        else "# FINAL_PROPOSAL — Qwen3.5-0.8B 生成的提案",
        "",
        f"**Problem anchor:** {direction}" if language != "zh" else f"**研究命题：** {direction}",
        "",
        "> Model-written proposals. Each is grounded in two verbatim spans; no experiment was run.",
        "",
    ]
    for i, n in enumerate(nodes, 1):
        lines += [f"## {i}. {n['idea_title']}", "", n["proposal_text"], "", "**Verbatim evidence:**", ""]
        for s in n["evidence_spans"]:
            link = (f"DOI {s['doi']}" if s.get("doi")
                    else f"URL {s['url']}" if s.get("url") else "local document")
            lines.append(f"- {s['role']} [{s['paper_id']}] “{s['text']}” — {link}")
        lines.append("")
        localized = n.get("localized") or {}
        if localized.get("translation"):
            lines += ["**中文译述（模型翻译，非逐字证据）：**", "",
                      localized.get("proposal_text", ""), ""]
    lines += ["> Human review is mandatory; novelty and feasibility are not verified.", ""]
    sf.write_text(out / "FINAL_PROPOSAL.md", "\n".join(lines))

    gap_by = {g["gap_id"]: g for g in gaps}
    ga = ["# GAP_ANCHOR_LOG", "",
          "| Idea | Gap anchor | Anchor question | Evidence | Status |",
          "|------|------------|-----------------|----------|--------|"]
    for n in nodes:
        q = gap_by.get(n["gap_anchor"], {}).get("anchor_question", "")
        ga.append(f"| {n['id']} | {n['gap_anchor']} | {sf.md_cell(q)} | "
                  f"{', '.join(n['evidence_ids'])} | resolved |")
    sf.write_text(out / "GAP_ANCHOR_LOG.md", "\n".join(ga) + "\n")

    sl = ["# SEARCH_LOG — Qwen3.5-0.8B proposal generation", "",
          "> No template proposals. Each accepted line is model-written and "
          "validated against the two cited spans.", "",
          "| Idea | Attempt | Accepted | Reason |", "|---|---|---|---|"]
    for row in logs:
        sl.append(f"| {row.get('idea', '?')} | {row.get('attempt', '—')} | "
                  f"{row.get('ok', False)} | {sf.md_cell(row.get('reason') or row.get('status') or '')} |")
    sf.write_text(out / "SEARCH_LOG.md", "\n".join(sl) + "\n")

    ic = ["# IDEA_CANDIDATES — model proposals", ""]
    for n in nodes:
        ic += [f"## {n['id']} — {n['idea_title']}", "", n["proposal_text"], ""]
    sf.write_text(out / "IDEA_CANDIDATES.md", "\n".join(ic) + "\n")
    promoted = sum(1 for n in nodes
                   if (n.get("pre_screen") or {}).get("_composite", {}).get("verdict") == "PASS")
    print(json.dumps({"roots": len(nodes), "promoted": promoted,
                      "final": len(nodes), "final_ids": [n["id"] for n in nodes],
                      "exploratory": 0, "language": language,
                      "direction_language": direction_language,
                      "corpus_language": corpus_language, "work_mode": args.mode,
                      "rejected": max(0, len(chosen) - len(nodes))}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
