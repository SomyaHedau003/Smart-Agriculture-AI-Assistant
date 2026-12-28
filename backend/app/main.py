import io
import json
import os
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

from .labels import DISPLAY_NAMES, LABELS, PREVENTION, TREATMENT

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = Path(os.getenv("DISEASE_MODEL_PATH", ROOT / "models" / "disease_model.onnx"))
LABELS_PATH = Path(os.getenv("LABELS_PATH", ROOT / "models" / "labels.json"))
CHAT_INDEX_PATH = Path(os.getenv("CHAT_INDEX_PATH", ROOT / "data" / "chatbot.faiss"))
CHAT_ANSWERS_PATH = Path(os.getenv("CHAT_ANSWERS_PATH", ROOT / "data" / "chatbot_answers.json"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.65"))
CHAT_SIMILARITY_THRESHOLD = float(os.getenv("CHAT_SIMILARITY_THRESHOLD", "0.45"))
IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", "224"))
FRONTEND_DIST = ROOT / "frontend" / "dist"

app = FastAPI(title="Smart Agriculture AI Assistant V2", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000", "http://127.0.0.1:8000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

state = {
    "labels": LABELS,
    "onnx_session": None,
    "chat_index": None,
    "chat_records": [],
    "embedding_model": None,
    "startup_errors": [],
}


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    language: str = "en"


def load_labels() -> list[str]:
    if LABELS_PATH.exists():
        data = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        labels = data.get("labels", data) if isinstance(data, dict) else data
        if isinstance(labels, list) and labels:
            return [str(label) for label in labels]
    return LABELS


def load_disease_model() -> None:
    if not MODEL_PATH.exists():
        return
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    state["onnx_session"] = ort.InferenceSession(
        str(MODEL_PATH),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def load_chatbot() -> None:
    if not (CHAT_INDEX_PATH.exists() and CHAT_ANSWERS_PATH.exists()):
        return
    import faiss
    from sentence_transformers import SentenceTransformer

    state["chat_index"] = faiss.read_index(str(CHAT_INDEX_PATH))
    state["chat_records"] = json.loads(CHAT_ANSWERS_PATH.read_text(encoding="utf-8"))
    state["embedding_model"] = SentenceTransformer(EMBEDDING_MODEL)


@app.on_event("startup")
def startup() -> None:
    state["labels"] = load_labels()
    for loader in (load_disease_model, load_chatbot):
        try:
            loader()
        except Exception as exc:  # keep health endpoint available for diagnosis
            state["startup_errors"].append(f"{loader.__name__}: {exc}")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "disease_model_ready": state["onnx_session"] is not None,
        "chatbot_ready": state["chat_index"] is not None and state["embedding_model"] is not None,
        "labels": state["labels"],
        "startup_errors": state["startup_errors"],
    }


@app.get("/api/labels")
def labels() -> dict:
    return {
        "labels": [
            {"label": label, "display_name": DISPLAY_NAMES.get(label, label.replace("_", " ").title())}
            for label in state["labels"]
        ]
    }


def preprocess_image(raw: bytes) -> np.ndarray:
    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Please upload a valid JPG or PNG leaf image.") from exc

    image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
    array = np.asarray(image).astype("float32") / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype="float32")
    std = np.array([0.229, 0.224, 0.225], dtype="float32")
    array = (array - mean) / std
    array = np.transpose(array, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(array, dtype=np.float32)


def to_probabilities(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype="float64").reshape(-1)
    if np.all(values >= 0) and np.all(values <= 1) and abs(values.sum() - 1.0) < 1e-3:
        return values
    shifted = values - values.max()
    exp = np.exp(shifted)
    return exp / exp.sum()


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    session = state["onnx_session"]
    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Disease model is not trained yet. Add models/disease_model.onnx after training.",
        )
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file only.")

    raw = await file.read()
    if len(raw) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image is too large. Please upload an image under 10 MB.")

    started = time.perf_counter()
    tensor = preprocess_image(raw)
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: tensor})
    probabilities = to_probabilities(outputs[0])
    latency_ms = round((time.perf_counter() - started) * 1000)

    labels_list = state["labels"]
    if len(probabilities) != len(labels_list):
        raise HTTPException(status_code=500, detail="Model output size does not match labels.json.")

    order = np.argsort(probabilities)[::-1]
    best_index = int(order[0])
    label = labels_list[best_index]
    confidence = float(probabilities[best_index])

    return {
        "label": label,
        "display_name": DISPLAY_NAMES.get(label, label.replace("_", " ").title()),
        "confidence": confidence,
        "low_confidence": confidence < CONFIDENCE_THRESHOLD,
        "treatment": TREATMENT.get(label, ["Consult a local agriculture expert for confirmation."]),
        "prevention": PREVENTION.get(label, ["Monitor the crop regularly and maintain field sanitation."]),
        "top_predictions": [
            {
                "label": labels_list[int(index)],
                "display_name": DISPLAY_NAMES.get(labels_list[int(index)], labels_list[int(index)]),
                "confidence": float(probabilities[int(index)]),
            }
            for index in order[:3]
        ],
        "latency_ms": latency_ms,
    }


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    if state["chat_index"] is None or state["embedding_model"] is None:
        raise HTTPException(
            status_code=503,
            detail="Chatbot index is not built yet. Build data/chatbot.faiss and data/chatbot_answers.json first.",
        )

    question = request.question.strip()
    if len(question) < 3:
        raise HTTPException(status_code=400, detail="Please ask a proper farming question.")

    vector = state["embedding_model"].encode(
        [question],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")
    similarities, indices = state["chat_index"].search(vector, 10)
    best_similarity = float(similarities[0][0])

    # Some older dataset answers mention highly hazardous chemicals. Skip those
    # records and use the next safe match instead of presenting them as advice.
    hazardous_terms = (
        "mercuric chloride",
        "mercury chloride",
        "monocrotophos",
        "ddt",
        "endrin",
        "aldrin",
        "dieldrin",
        "chlordane",
        "parathion",
    )
    record = None
    record_similarity = best_similarity
    for similarity, index in zip(similarities[0], indices[0]):
        similarity = float(similarity)
        index = int(index)
        if index < 0 or similarity < CHAT_SIMILARITY_THRESHOLD:
            break
        candidate = state["chat_records"][index]
        candidate_text = f"{candidate.get('question', '')} {candidate.get('answer', '')}".lower()
        if any(term in candidate_text for term in hazardous_terms):
            continue
        record = candidate
        record_similarity = similarity
        break

    if record is None:
        return {
            "answer": "I could not find a safe and reliable answer for this question. Please contact a local agriculture expert or Kisan Call Centre at 1800-180-1551 before using any chemical treatment.",
            "matched_question": None,
            "similarity": best_similarity,
            "language": request.language,
        }

    return {
        "answer": record.get("answer", ""),
        "matched_question": record.get("question"),
        "similarity": record_similarity,
        "language": request.language,
    }


# Serve the prebuilt React app from the same FastAPI server when available.
# This lets the app run with only Python; Node/npm are only needed for frontend development.
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIST, html=True), name="frontend")
