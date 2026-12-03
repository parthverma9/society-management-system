"""
RAG chatbot: answers residents' questions using the society's own documents.

How it works:
1. Every .txt file in the docs/ folder is split into paragraphs ("chunks").
2. Each chunk is turned into a vector (embedding).
3. For a question, we find the 3 most similar chunks.
4. We give only those chunks to the LLM and tell it to answer from them alone.
5. If nothing is similar enough, we say "I don't know" without calling the LLM.
"""
import glob
import os
import re

import numpy as np
from fastapi import APIRouter
from pydantic import BaseModel, Field

from .complaint_triage import MODEL, client
from .duplicates import embed

router = APIRouter(prefix="/chat", tags=["chat"])

DOCS_FOLDER = "docs"
TOP_K = 3
# If the best matching paragraph scores below this, we don't try to answer.
# Raise it if the bot answers things it shouldn't; lower it if it refuses too often.
MIN_SCORE = float(os.getenv("CHAT_MIN_SCORE", "0.35"))

NO_ANSWER = "I don't have that information. Please contact the society secretary."

ANSWER_PROMPT = """You are the helpful assistant of an apartment society.
Answer the resident's question using ONLY the CONTEXT provided.
- If the context does not contain the answer, reply exactly: I don't have that information. Please contact the society secretary.
- Never invent rules, amounts, or timings.
- Reply in the same language as the question (English, Hindi, or Hinglish).
- Keep the answer short and clear, and mention the document name in brackets at the end."""

_index = []  # each item: {"source": file name, "text": paragraph, "vector": [...]}


def load_chunks():
    """Reads every .txt file in docs/ and splits it into paragraphs."""
    chunks = []
    for path in sorted(glob.glob(os.path.join(DOCS_FOLDER, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            content = f.read()
        for paragraph in re.split(r"\n\s*\n", content):
            paragraph = paragraph.strip()
            if len(paragraph) > 20:
                chunks.append({"source": os.path.basename(path), "text": paragraph})
    return chunks


def build_index() -> int:
    global _index
    chunks = load_chunks()
    for chunk in chunks:
        chunk["vector"] = embed(chunk["text"])
    _index = chunks
    return len(_index)


def search(query_vector, k: int = TOP_K):
    scored = [(float(np.dot(query_vector, c["vector"])), c) for c in _index]
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return scored[:k]


def _ask(system: str, user: str) -> str:
    extra = {"reasoning_effort": "low"} if "gpt-oss" in MODEL else {}
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        max_tokens=1000,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        **extra,
    )
    return response.choices[0].message.content.strip()


def rewrite_query(question: str) -> str:
    """Turns Hindi/Hinglish questions into clear English so the search works well."""
    try:
        rewritten = _ask(
            "Rewrite the user's question as one clear English question for searching "
            "an apartment society's rulebook. Output only the question.",
            question,
        )
        return rewritten or question
    except Exception as e:
        print("Query rewrite failed:", repr(e))
        return question


class ChatIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@router.post("")
def chat(body: ChatIn):
    if not _index:
        build_index()
    if not _index:
        return {
            "answer": "No documents found. Add .txt files to the docs folder, then call /chat/reload.",
            "answered_from_documents": False,
            "sources": [],
        }

    search_text = rewrite_query(body.question)
    top = search(embed(search_text))
    sources = [
        {"source": c["source"], "score": round(score, 2), "text": c["text"][:200]}
        for score, c in top
    ]

    # Not similar enough to anything we know: refuse instead of guessing
    if top[0][0] < MIN_SCORE:
        return {
            "answer": NO_ANSWER,
            "answered_from_documents": False,
            "searched_as": search_text,
            "sources": sources,
        }

    context = "\n\n".join(f"[{c['source']}]\n{c['text']}" for _, c in top)
    try:
        answer = _ask(ANSWER_PROMPT, f"CONTEXT:\n{context}\n\nQUESTION: {body.question}")
    except Exception as e:
        print("Chat LLM failed:", repr(e))
        answer = "(AI unavailable) Closest rule found: " + top[0][1]["text"]

    return {
        "answer": answer,
        "answered_from_documents": answer != NO_ANSWER,
        "searched_as": search_text,
        "sources": sources,
    }


@router.post("/reload")
def reload_documents():
    """Call this after adding or editing files in docs/."""
    return {"chunks_indexed": build_index()}