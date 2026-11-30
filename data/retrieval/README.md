# arXiv retrieval — live only

The product path does **not** ship a prebuilt DOI corpus. `frontend/bukesiyi-sciforge`
requires a live `POST /api/retrieve` call before a run:

```text
query -> scripts/retrieval/fetch_arxiv.py -> arXiv API
      -> .runs/retrieval/RET-<timestamp>.json
      -> {source, query, resolved_query, retrieved_at, papers[]}
```

Each paper record carries arXiv id, title, authors, year, categories, abstract,
URL and `doi: 10.48550/arXiv.<id>`. The DOI is whatever the arXiv API returns;
no DOI is hardcoded in the application.

The per-run cache exists only so a recorded run can be audited offline. The
JSON contains the query, resolved query and retrieval timestamp, so a reviewer
can re-run the same query against arXiv.

`tests/fixtures/retrieval_demo.json` is a **test fixture**, not an application
default; it is not loaded by the UI.

Reproduce a live retrieval:

```bash
python3 scripts/retrieval/fetch_arxiv.py \
  --query "long context linear attention" --limit 8 \
  --out /tmp/retrieval.json --metadata
```
