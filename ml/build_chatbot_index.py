"""Deduplicate agriculture Q&A CSV and build a FAISS cosine index."""

import argparse
import json
import re
from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).strip().lower())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    args = parser.parse_args()

    frame = pd.read_csv(args.csv, on_bad_lines="skip")
    question_col = "question"
    answer_col = next(col for col in ("answers", "answer", "response") if col in frame.columns)
    frame = frame[[question_col, answer_col]].dropna()
    frame.columns = ["question", "answer"]
    frame["question"] = frame["question"].astype(str).str.strip()
    frame["answer"] = frame["answer"].astype(str).str.strip()
    frame["normalised"] = frame["question"].map(normalise)
    frame = frame[(frame["question"] != "") & (frame["answer"] != "")]
    frame = frame.drop_duplicates(subset=["normalised"], keep="first").reset_index(drop=True)

    model = SentenceTransformer(args.model)
    embeddings = model.encode(
        frame["question"].tolist(),
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.output_dir / "chatbot.faiss"))
    records = frame[["question", "answer"]].to_dict(orient="records")
    (args.output_dir / "chatbot_answers.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(records)} unique Q&A records")


if __name__ == "__main__":
    main()
