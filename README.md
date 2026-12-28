# Smart Agriculture AI Assistant

A fast, farmer-first web application that combines crop leaf disease detection with a retrieval-based farming Q&A assistant.

![Scan Leaf result](docs/screenshots/scan-leaf-result.png)

## Highlights

- **Leaf disease detection** for four classes: Leaf Spot, Blight, Healthy, and Virus.
- **MobileNetV3-Large transfer learning** exported to a 16 MB ONNX model for fast CPU inference.
- **99.29% test accuracy** and **99.32% test macro-F1** on 3,793 held-out test images.
- **Farming Assistant** using Sentence Transformers embeddings and a precomputed FAISS index over 2,224 deduplicated Q&A records.
- Similarity thresholding so unrelated questions return a clear “no reliable answer” response instead of guessing.
- Safety filtering that skips dataset answers mentioning highly hazardous chemicals.
- React frontend served directly by FastAPI, so only Python is required to run the complete app locally.

> The reported accuracy is measured on a controlled leaf-image dataset. Real farm photographs with different backgrounds, lighting, and leaf conditions may perform lower. Chemical treatment decisions should be confirmed with a local agriculture expert and product label.

## Results

| Metric | Result |
| --- | ---: |
| Training images after duplicate removal | 13,253 |
| Validation images | 1,903 |
| Test images | 3,793 |
| Best validation accuracy | 99.16% |
| Best validation macro-F1 | 99.19% |
| Test accuracy | **99.29%** |
| Test macro-F1 | **99.32%** |
| ONNX model size | 16.0 MB |

Per-class test F1:

| Class | F1 |
| --- | ---: |
| Leaf Spot | 99.13% |
| Blight | 99.34% |
| Healthy | 99.23% |
| Virus | 99.58% |

![Test confusion matrix](docs/screenshots/test-confusion-matrix.png)

![Validation history](docs/screenshots/validation-history.png)

## Architecture

```text
React + Vite frontend
        |
        v
FastAPI backend
   |              |
   v              v
ONNX Runtime   Sentence Transformers + FAISS
Leaf model     Farming Q&A retrieval
```

The first version used Streamlit. It was replaced because Streamlit reran the Python script during interactions and the chatbot embeddings/index were rebuilt repeatedly. In V2, FastAPI loads the disease model, embedding model, and FAISS index once at startup, while React provides instant navigation.

## Tech stack

- Python
- FastAPI
- React + Vite
- PyTorch / torchvision
- MobileNetV3-Large
- ONNX Runtime
- Sentence Transformers (`all-MiniLM-L6-v2`)
- FAISS

## Run locally on Windows

Requirements: Python 3.11 or newer.

Double-click:

```text
start_windows.bat
```

The first run creates a virtual environment and installs backend packages. Then open:

```text
http://127.0.0.1:8000
```

Manual PowerShell setup:

```powershell
cd backend
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --port 8000
```

Node.js is not required to run the included prebuilt frontend. It is only needed for frontend development.

## Run locally on Linux/macOS

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --port 8000
```

Then open `http://127.0.0.1:8000`.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Check disease-model and chatbot readiness |
| `GET /api/labels` | List disease classes |
| `POST /api/predict` | Upload a leaf image and receive prediction, confidence, treatment, prevention, and top predictions |
| `POST /api/chat` | Ask a farming question and receive the matched dataset answer and similarity |

Example chat request:

```json
{
  "question": "How to control leaf spot in tomato?",
  "language": "en"
}
```

## Dataset preparation and training

The image dataset is not included in this repository because of its size. The training notebooks accept one editable dataset path:

```python
DATASET_PATH = "smart_agriculture_v2_dataset.zip"
```

The path may point to either the dataset ZIP or the extracted dataset folder. No Google Drive mounting is required.

Expected structure:

```text
dataset/
  train/
    blight/
    healthy/
    leaf_spot/
    virus/
  validation/
    blight/
    healthy/
    leaf_spot/
    virus/
  test/
    blight/
    healthy/
    leaf_spot/
    virus/
```

Training uses augmentation, class balancing, label smoothing, freeze-then-fine-tune transfer learning, best-checkpoint selection by validation macro-F1, and final evaluation on the separate test split. Exact duplicate image contents were removed across splits before final evaluation.

## Chatbot details

- Source rows read: 22,618
- Deduplicated Q&A records indexed: 2,224
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Embedding dimension: 384
- Index: FAISS `IndexFlatIP` with normalized embeddings (cosine similarity)
- Similarity threshold: 0.45
- Retrieval type: semantic search over existing Q&A records, not generative LLM fine-tuning

![Farming Assistant result](docs/screenshots/farming-assistant-result.png)

## Project structure

```text
backend/       FastAPI application
frontend/      React + Vite frontend and prebuilt dist
ml/            Dataset, training, and chatbot-index scripts
models/        ONNX disease model and labels
data/          Precomputed chatbot FAISS index and answers
outputs/       Metrics and evaluation graphs
docs/          Screenshots
*.ipynb        Shareable training notebooks
```

## Author

**Somya Hedau**  
B.Tech CSE (Data Science)  
[LinkedIn](https://www.linkedin.com/in/somya-hedau-43488730a/)
