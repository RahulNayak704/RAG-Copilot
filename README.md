# RAG Support Copilot (Fast, Credible MVP)

This project is a **RAG (Retrieval-Augmented Generation) support copilot** with:

- Document ingestion + chunking
- Local vector search (no model downloads required)
- Answers with **citations**
- Basic guardrails (prompt-injection + PII masking)
- Lightweight evaluation harness

## Run locally

```bash
cd "projects/rag-copilot"
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m app.api
```

Open `http://127.0.0.1:8000/docs`.

## Ingest sample docs

In another terminal:

```bash
cd "projects/rag-copilot"
source .venv/bin/activate

curl -X POST "http://127.0.0.1:8000/ingest" \
  -H "Content-Type: application/json" \
  -d '{"path":"./sample_docs"}'
```

## Ask questions

```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is the refund policy?"}'
```

## Evaluate

```bash
python -m app.eval --dataset ./eval/sample_eval.jsonl
```

## Notes

- By default, this runs in a **local / deterministic** mode (no API keys).
- If you want to hook up an LLM later, we can add an OpenAI-compatible client behind the same interface without changing the API.

