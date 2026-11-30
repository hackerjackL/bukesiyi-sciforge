import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_local_markdown_ingest_strips_front_matter(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "a.md").write_text(
        "# Parallelizing Linear Transformers with the Delta Rule\n\n"
        "DOI: 10.48550/arXiv.2406.06484\n\n"
        "Transformers with linear attention are efficient alternatives, but they still "
        "underperform on in-context retrieval tasks. We propose a chunkwise algorithm.\n",
        encoding="utf-8",
    )
    (raw / "b.md").write_text(
        "# Mamba: Linear-Time Sequence Modeling\n\n"
        "DOI: 10.48550/arXiv.2312.00752\n\n"
        "Selective state space models scale linearly in sequence length and avoid the "
        "KV-cache bottleneck of attention.\n",
        encoding="utf-8",
    )
    out = tmp_path / "out"
    subprocess.run(
        [sys.executable, "-I", str(ROOT / "scripts/kb/ingest.py"),
         "--out", str(out), "--files", str(raw / "a.md"), str(raw / "b.md")],
        check=True, capture_output=True, text=True,
    )
    doc = json.loads((out / "papers.json").read_text(encoding="utf-8"))
    assert doc["source"] == "local-kb"
    assert len(doc["papers"]) == 2
    assert doc["papers"][0]["title"].startswith("Parallelizing Linear Transformers")
    assert doc["papers"][0]["doi"] == "10.48550/arXiv.2406.06484"
    assert not doc["papers"][0]["abstract"].startswith("#")
    assert "DOI:" not in doc["papers"][0]["abstract"][:40]
    manifest = json.loads((out / "KB_MANIFEST.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 2
