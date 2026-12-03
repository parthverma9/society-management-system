"""
Shows how similar pairs of complaints are, so you can pick a good threshold.

It works like the real app: each complaint is first summarized in English by
the LLM, and the English summaries are compared.

Run from the main project folder (venv active):
    python test_similarity.py
"""
from dotenv import load_dotenv

load_dotenv()

import time

from app.complaint_triage import fallback_triage, triage_with_llm
from app.duplicates import embed, similarity

SHOULD_MATCH = [
    ("lift is not working in tower B", "lift kharab hai tower B me"),
    ("water is leaking from the ceiling", "chat se paani tapak raha hai"),
    ("garbage has not been collected for 3 days", "kachra 3 din se nahi uthaya gaya"),
    ("loud music at midnight", "raat ko tez music baj raha hai"),
    ("no water supply since morning", "paani nahi aa raha subah se"),
]

SHOULD_NOT_MATCH = [
    ("lift is not working", "garbage has not been collected"),
    ("water is leaking from the ceiling", "loud music at midnight"),
    ("car parked in my slot", "sparks from the switch board"),
    ("lift is not working in tower A", "lift is not working in tower B"),  # handled by the same-block rule
]

_cache = {}


def summary_of(text):
    """English summary from the LLM (falls back to the raw text if the LLM fails)."""
    if text not in _cache:
        try:
            _cache[text] = triage_with_llm(text).summary_en
            time.sleep(1)  # stay within the free-tier rate limit
        except Exception as e:
            print("  (LLM failed, using raw text:", repr(e)[:60], ")")
            _cache[text] = fallback_triage(text).summary_en
    return _cache[text]


def show(title, pairs):
    print(f"\n{title}")
    print("-" * 70)
    for a, b in pairs:
        sa, sb = summary_of(a), summary_of(b)
        print(f"{similarity(embed(sa), embed(sb)):.2f}   {a}   <->   {b}")
        print(f"        summaries: \"{sa}\"  |  \"{sb}\"")


show("SAME PROBLEM (scores should be HIGH)", SHOULD_MATCH)
show("DIFFERENT PROBLEM (scores should be LOW)", SHOULD_NOT_MATCH)
print("\nPick a threshold above the highest 'different' score and below the lowest 'same' score.")
print("Note: the tower A vs tower B pair will score high; the app separates them with the same-block rule.")