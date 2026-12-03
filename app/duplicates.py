"""
Duplicate detection using multilingual sentence embeddings.

Each complaint is turned into a vector (a list of numbers capturing its meaning).
Two complaints about the same problem, even in different languages, get
vectors that point in nearly the same direction (high cosine similarity).
"""
import json
import os

import numpy as np

# 0.75 is a starting point. Run test_similarity.py and tune it for your data.
THRESHOLD = float(os.getenv("DUPLICATE_THRESHOLD", "0.75"))
# Only match complaints from the same block/tower (taken from the flat number, e.g. "B-204" -> "B").
# Stops "lift broken in tower A" from being merged with "lift broken in tower B".
SAME_BLOCK_ONLY = os.getenv("DUPLICATE_SAME_BLOCK", "true").lower() == "true"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"  # handles Hindi + English

_model = None


def _get_model():
    """Loads the model once (the first call downloads it, which takes a while)."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(text: str) -> list:
    """Turns text into a normalized vector (so a dot product equals cosine similarity)."""
    vector = _get_model().encode(text, normalize_embeddings=True)
    return vector.tolist()


def similarity(a: list, b: list) -> float:
    return float(np.dot(np.array(a), np.array(b)))


def block_of(flat_no: str) -> str:
    """'B-204' -> 'B'. Flat numbers without a dash use the whole text."""
    return flat_no.split("-")[0].strip().upper()


def find_duplicate(db, vector: list, category: str, flat_no: str, threshold: float = THRESHOLD):
    """
    Compares the new vector with unresolved main complaints that have the same
    category (and the same block, if SAME_BLOCK_ONLY is on).
    Returns (best_matching_complaint, score), or (None, 0.0) if nothing is similar enough.
    """
    from . import models

    candidates = (
        db.query(models.Complaint)
        .filter(
            models.Complaint.duplicate_of.is_(None),
            models.Complaint.status.in_(["open", "assigned", "in_progress"]),
            models.Complaint.embedding.isnot(None),
        )
        .all()
    )

    best, best_score = None, 0.0
    for c in candidates:
        if c.category != category:
            continue
        if SAME_BLOCK_ONLY and block_of(c.flat_no) != block_of(flat_no):
            continue
        score = similarity(vector, json.loads(c.embedding))
        if score > best_score:
            best, best_score = c, score

    if best is not None and best_score >= threshold:
        return best, best_score
    return None, 0.0
