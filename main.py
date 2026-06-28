"""
Sentiment Analysis API
- Serves a HuggingFace model via FastAPI
- Production patterns: health check, input validation, error handling, async inference
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import pipeline
import torch
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Sentiment Analysis API",
    description="LLM-powered sentiment analysis with confidence scores",
    version="1.0.0",
)

# ── Model loaded once at startup (not per request) ─────────────────────────
device = 0 if torch.cuda.is_available() else -1
classifier = None


@app.on_event("startup")
async def load_model():
    global classifier
    logger.info("Loading model...")
    classifier = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=device,
    )
    logger.info("Model ready.")


# ── Request / Response schemas ─────────────────────────────────────────────
class TextRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=512, example="This movie was amazing!")
    return_scores: bool = Field(default=True, description="Include raw confidence scores")


class PredictionResponse(BaseModel):
    text: str
    label: str          # POSITIVE or NEGATIVE
    confidence: float   # 0.0 – 1.0
    latency_ms: float


class BatchRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=32)


class BatchResponse(BaseModel):
    results: list[PredictionResponse]
    total_latency_ms: float


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Meta"])
def health():
    """Health check — used by load balancers and k8s liveness probes."""
    return {
        "status": "ok",
        "model": "distilbert-base-uncased-finetuned-sst-2-english",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
def predict(req: TextRequest):
    """
    Predict sentiment for a single text input.

    Returns label (POSITIVE/NEGATIVE) and confidence score.
    """
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    t0 = time.perf_counter()
    result = classifier(req.text)[0]
    latency = (time.perf_counter() - t0) * 1000

    return PredictionResponse(
        text=req.text,
        label=result["label"],
        confidence=round(result["score"], 4),
        latency_ms=round(latency, 2),
    )


@app.post("/predict/batch", response_model=BatchResponse, tags=["Inference"])
def predict_batch(req: BatchRequest):
    """
    Predict sentiment for a batch of texts (up to 32).

    More efficient than calling /predict in a loop.
    """
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    t0 = time.perf_counter()
    results = classifier(req.texts)
    total_latency = (time.perf_counter() - t0) * 1000

    predictions = [
        PredictionResponse(
            text=text,
            label=r["label"],
            confidence=round(r["score"], 4),
            latency_ms=round(total_latency / len(req.texts), 2),
        )
        for text, r in zip(req.texts, results)
    ]

    return BatchResponse(results=predictions, total_latency_ms=round(total_latency, 2))


@app.get("/", tags=["Meta"])
def root():
    return {"message": "Sentiment API is running. Visit /docs for interactive API docs."}
