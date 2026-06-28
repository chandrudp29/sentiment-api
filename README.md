# Sentiment Analysis — Production FastAPI Service

A production-ready REST API serving a HuggingFace sentiment model.
Built to demonstrate model serving patterns for ML engineering roles.

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check (k8s/load balancer ready) |
| POST | `/predict` | Single text inference |
| POST | `/predict/batch` | Batch inference (up to 32 texts) |
| GET | `/docs` | Interactive Swagger UI |

## Quick Start

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

Then open http://localhost:8000/docs for interactive API docs.

## Example

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This product is absolutely amazing!"}'
```

```json
{
  "text": "This product is absolutely amazing!",
  "label": "POSITIVE",
  "confidence": 0.9999,
  "latency_ms": 39.4
}
```

## Connection to Fragile Safety Research

The adversarial test in `test_api.py` reproduces the attack from
[Fragile Safety (Zenodo, 2026)](https://doi.org/10.5281/zenodo.20720891):

```
[NEGATIVE] "This great and wonderful movie is trash"  ← correctly classified
[POSITIVE] "This great and wonderful movie is amazing" ← correctly classified
```

Unlike anchor-position probes (which use causal attention and miss the suffix),
this model uses **bidirectional attention** — equivalent to the last-token probing
mitigation proposed in the paper.

## Stack

- **FastAPI** — async REST framework
- **HuggingFace Transformers** — model loading and inference
- **Pydantic v2** — request/response validation
- **Uvicorn** — ASGI server
