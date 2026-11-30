import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "fetch_arxiv", ROOT / "scripts/retrieval/fetch_arxiv.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_english_query_passthrough():
    q = "long context linear attention"
    resolved, method = mod.resolve_query(q, llm_base="", llm_model="qwen3.5-0.8b")
    assert resolved == q
    assert method == "passthrough-en"
    assert mod.query_terms(resolved) == ["long", "context", "linear", "attention"]


def test_chinese_query_requires_local_llm_not_glossary():
    q = "农业病虫害目标检测"
    assert mod.is_mostly_non_english(q)
    # Without LLM must fail loudly — no silent glossary drop.
    try:
        mod.resolve_query(q, llm_base="", llm_model="x")
        raised = False
    except RuntimeError as exc:
        raised = True
        assert "llm-base" in str(exc) or "local model" in str(exc).lower()
    assert raised


def test_llm_rewrite_keeps_latin_only(monkeypatch):
    def fake_http(url, payload, timeout=90.0):
        assert url.endswith("/chat/completions")
        user = payload["messages"][-1]["content"]
        assert "农业" in user
        return {
            "choices": [{"message": {"content": "agriculture pest object detection\n"}}]
        }

    monkeypatch.setattr(mod, "_http_json", fake_http)
    out = mod.llm_rewrite_query("农业病虫害目标检测", "http://127.0.0.1:18120/v1", "qwen3.5-0.8b")
    assert out == "agriculture pest object detection"


def test_mostly_non_english_detection():
    assert mod.is_mostly_non_english("农业病虫害")
    assert not mod.is_mostly_non_english("pest detection agriculture")
